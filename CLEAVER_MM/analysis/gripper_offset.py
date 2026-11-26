"""How far is the reconstructed gripper from the real one, and is the error in the latent or the decoder?

1. Image: integer shift (+-SEARCH px) that best aligns the edge maps of original and reconstruction in
   an 80x80 crop around the projected real TCP (hand + gripper) -> pixels, converted to mm on a plane
   at the TCP depth (pinhole camera; ~7.5 mm per pixel in this workspace). Phase correlation was tried
   first and rejected: the blurred reconstruction makes it lock on wrong peaks.
2. Latent: ridge probe z_dynamic(t) -> TCP xyz, fitted on train, error on the evaluated split (mm).
Default split = validation, so AE variants can be compared without looking at test.
Phases: approach (before first contact), contact (first contact .. +10), hold (afterwards).

    python -m CLEAVER_MM.analysis.gripper_offset [--split validation|test] [--run v6_mm3]
"""
import argparse

import cv2
import h5py
import numpy as np
import torch

from CLEAVER_MM import config as cfg
from CLEAVER_MM import data
from CLEAVER_MM.autoencoder.model import load_checkpoint
from CLEAVER_MM.cesn.model import csv_write
from CLEAVER_MM.perception_three import EYE, FOV, TARGET, project

OUT = cfg.MM_OUT / "dataset" / "ae_reconstruction"
CROP, SEARCH = 80, 10


def mm_per_px(p):
    depth = (np.asarray(p) - EYE) @ ((TARGET - EYE) / np.linalg.norm(TARGET - EYE))
    return 1000 * depth / ((cfg.IMAGE_SIZE / 2) / np.tan(FOV / 2))


def phase(t, contact):
    return "approach" if t < contact else "contact" if t < contact + 10 else "hold"


def edges(im):
    g = cv2.GaussianBlur(im, (0, 0), 1.5)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def best_shift(a, b, u0, v0):
    ea = edges(a)[v0:v0 + CROP, u0:u0 + CROP]
    eb_full = edges(b)
    best = None
    for dy in range(-SEARCH, SEARCH + 1):
        for dx in range(-SEARCH, SEARCH + 1):
            eb = eb_full[v0 + dy:v0 + dy + CROP, u0 + dx:u0 + dx + CROP]
            s = float(np.sum(ea * eb) / np.sqrt(np.sum(eb * eb) + 1e-9))
            if best is None or s > best[0]:
                best = (s, dx, dy)
    return best[1], best[2]


@torch.no_grad()
def image_offsets(model, keys, stride=3):
    rows = []
    with h5py.File(cfg.RGB, "r") as f:
        for key in keys:
            g = f[key]
            rgb, tcp = g["rgb"], g["tcp_xyz"][:]
            c = np.asarray(g["contact_impulses"])[:, :3].sum(1)
            contact = int(np.flatnonzero(c > 1e-4)[0])
            ref = data.to_tensor(rgb[cfg.REFERENCE_FRAME:cfg.REFERENCE_FRAME + 1], "cuda")
            ts = np.arange(cfg.REFERENCE_FRAME + 1, cfg.NUM_FRAMES, stride)
            a_all, b_all = [], []
            for i in range(0, len(ts), 32):
                y = data.to_tensor(rgb[ts[i:i + 32]], "cuda")
                rec = model(ref.expand(len(y), -1, -1, -1), y)["frame_recon"].float().clamp(0, 1)
                a_all.append(y.mean(1).cpu().numpy())
                b_all.append(rec.mean(1).cpu().numpy())
            a_all, b_all = np.concatenate(a_all), np.concatenate(b_all)
            lo, hi = SEARCH, cfg.IMAGE_SIZE - CROP - SEARCH
            for j, t in enumerate(ts):
                u, v = np.round(project(tcp[t][None])[0]).astype(int)
                u0, v0 = int(np.clip(u - CROP // 2, lo, hi)), int(np.clip(v - CROP + 25, lo, hi))  # hand above TCP
                dx, dy = best_shift(a_all[j], b_all[j], u0, v0)
                px = float(np.hypot(dx, dy))
                rows.append(dict(trajectory=key, item=cfg.ITEMS[int(g.attrs["item_id"])],
                                 speed=cfg.SPEEDS[int(g.attrs["speed_id"])], frame=int(t), phase=phase(t, contact),
                                 dx_px=dx, dy_px=dy, shift_px=px, shift_mm=px * mm_per_px(tcp[t])))
    return rows


def latent_probe(run):
    lat = cfg.OUT / "autoencoder" / run / "latents.h5"
    sets = {}
    with h5py.File(lat, "r") as f:
        for name, ids in (("train", cfg.TRAIN), ("eval", EVAL_IDS)):
            Z, P, PH = [], [], []
            for k in f:
                g = f[k]
                if int(g.attrs["pair_id"]) not in ids:
                    continue
                c = np.asarray(g["contact_impulses"])[:, :3].sum(1)
                contact = int(np.flatnonzero(c > 1e-4)[0])
                Z.append(g["z_dynamic"][:])
                P.append(g["tcp_xyz"][:])
                PH += [phase(t, contact) for t in range(len(c))]
            sets[name] = (np.concatenate(Z), np.concatenate(P), np.array(PH))
    Z, P, _ = sets["train"]
    zm, zs = Z.mean(0), Z.std(0) + 1e-6
    A = np.c_[(Z - zm) / zs, np.ones(len(Z))]
    rows = []
    for lam in (1.0, 10.0, 100.0):
        W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ P)
        Zt, Pt, PHt = sets["eval"]
        e = np.linalg.norm(np.c_[(Zt - zm) / zs, np.ones(len(Zt))] @ W - Pt, axis=1) * 1000
        for ph in ("approach", "contact", "hold", "all"):
            m = np.ones(len(e), bool) if ph == "all" else PHt == ph
            rows.append(dict(ridge=lam, phase=ph, median_mm=float(np.median(e[m])), p90_mm=float(np.percentile(e[m], 90))))
    return rows


EVAL_IDS = cfg.VALIDATION


def main():
    global EVAL_IDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--run", default=cfg.AE_RUN)
    a = ap.parse_args()
    EVAL_IDS = cfg.VALIDATION if a.split == "validation" else cfg.TEST
    model, _ = load_checkpoint(cfg.OUT / "autoencoder" / a.run / "autoencoder.pt", "cuda")
    model.eval()
    rows = image_offsets(model, data.split_keys()[a.split])
    out = OUT / a.run
    out.mkdir(parents=True, exist_ok=True)
    csv_write(out / f"gripper_offset_{a.split}.csv", rows)
    print(f"[{a.run} | {a.split}] IMAGE: shift of the reconstructed gripper vs the real one ({len(rows)} frames)")
    for ph in ("approach", "contact", "hold"):
        r = [x for x in rows if x["phase"] == ph]
        mm_ = np.array([x["shift_mm"] for x in r])
        print(f"  {ph:8s} median {np.median([x['shift_px'] for x in r]):4.1f} px = {np.median(mm_):5.1f} mm | p90 "
              f"{np.percentile(mm_, 90):5.1f} mm | mean (dx, dy) = ({np.mean([x['dx_px'] for x in r]):+.1f}, "
              f"{np.mean([x['dy_px'] for x in r]):+.1f}) px")
    probe = latent_probe(a.run)
    csv_write(out / f"tcp_probe_{a.split}.csv", probe)
    print("  LATENT: ridge probe z_dynamic -> TCP xyz (fit train)")
    for p in probe:
        if p["ridge"] == 10.0:
            print(f"    {p['phase']:8s} median {p['median_mm']:5.1f} mm  p90 {p['p90_mm']:5.1f} mm")


if __name__ == "__main__":
    main()
