"""AE stability GIFs: does the reconstruction keep the static scene (table, the three objects) stable?

One GIF per episode: [original | reconstruction | |error| x5 | predicted motion mask], with the
frame number and the mean error on the STATIC region (pixels whose change w.r.t. the reference
frame is < STATIC_TOL) written on top. Also a CSV with the per-frame errors of every GIF.

Output (ordered): <MM_OUT>/dataset/ae_reconstruction/
    <split>_layout<L>_R<start>/<NN>_<object>_<speed>.gif
    summary.csv

    python -m CLEAVER_MM.analysis.reconstruction_gifs                       # test, start R5
    python -m CLEAVER_MM.analysis.reconstruction_gifs --split validation --starts 1 4 7
"""
import argparse

import h5py
import numpy as np
import torch
from PIL import Image, ImageDraw

from CLEAVER_MM import config as cfg
from CLEAVER_MM import data
from CLEAVER_MM.analysis.reconstruction import STATIC_TOL
from CLEAVER_MM.autoencoder.model import load_checkpoint
from CLEAVER_MM.cesn.model import csv_write

OUT = cfg.MM_OUT / "dataset" / "ae_reconstruction"
HEADER = 34
TITLES = ("original", "reconstruction", "|error| x5", "predicted motion mask")


def heat(e):
    """[H, W] in [0, 1] -> RGB uint8 (black -> red -> yellow)."""
    e = np.clip(e, 0, 1)
    return (np.stack([np.clip(2 * e, 0, 1), np.clip(2 * e - 1, 0, 1), np.zeros_like(e)], -1) * 255).astype(np.uint8)


@torch.no_grad()
def episode_gif(model, rgb, title, path, stride, fps, batch=32):
    ref = data.to_tensor(rgb[cfg.REFERENCE_FRAME:cfg.REFERENCE_FRAME + 1], "cuda")
    ts = np.arange(cfg.REFERENCE_FRAME, cfg.NUM_FRAMES, stride)
    frames, rows = [], []
    for i in range(0, len(ts), batch):
        t = ts[i:i + batch]
        y = data.to_tensor(rgb[t], "cuda")
        out = model(ref.expand(len(t), -1, -1, -1), y)
        rec = out["frame_recon"].float().clamp(0, 1)
        err = (rec - y).abs().mean(1)
        static = (y - ref).abs().mean(1) < STATIC_TOL
        mask = out["motion_mask"].float()[:, 0].clamp(0, 1)
        for j, tt in enumerate(t):
            s = static[j]
            st = float(err[j][s].mean()) if s.any() else float("nan")
            false_pct = float(100 * (err[j][s] > 0.05).float().mean()) if s.any() else float("nan")
            rows.append(dict(gif=path.relative_to(OUT).as_posix(), frame=int(tt), mae=float(err[j].mean()),
                             static_mae=st, static_false_change_pct=false_pct))
            to8 = lambda a: (a.cpu().numpy() * 255).astype(np.uint8)  # noqa: E731
            tiles = [to8(y[j].permute(1, 2, 0)), to8(rec[j].permute(1, 2, 0)), heat(5 * err[j].cpu().numpy()),
                     np.repeat(to8(mask[j])[..., None], 3, -1)]
            body = np.concatenate(tiles, 1)
            canvas = Image.new("RGB", (body.shape[1], body.shape[0] + HEADER), (20, 20, 20))
            canvas.paste(Image.fromarray(body), (0, HEADER))
            d = ImageDraw.Draw(canvas)
            for k, name in enumerate(TITLES):
                d.text((k * 256 + 6, 2), name, fill=(230, 230, 230))
            d.text((6, 18), f"{title} | frame {tt:3d} | static-region MAE {st:.4f} | static px changed >0.05: "
                            f"{false_pct:.2f}% | full MAE {rows[-1]['mae']:.4f}", fill=(255, 210, 120))
            frames.append(canvas)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, optimize=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--starts", nargs="+", type=int, default=[4], help="robot start ids (1=R2, 4=R5, 7=R8)")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--fps", type=int, default=12)
    a = ap.parse_args()
    model, _ = load_checkpoint(cfg.OUT / "autoencoder" / cfg.AE_RUN / "autoencoder.pt", "cuda")
    model.eval()
    keys = data.split_keys()[a.split]
    all_rows, summary = [], []
    with h5py.File(cfg.RGB, "r") as f:
        for key in keys:
            g = f[key]
            at = g.attrs
            if int(at["start_id"]) not in a.starts:
                continue
            item, speed = cfg.ITEMS[int(at["item_id"])], cfg.SPEEDS[int(at["speed_id"])]
            n = 2 * int(at["item_id"]) + int(at["speed_id"]) + 1
            folder = OUT / f"{a.split}_layout{int(at['layout_id'])}_R{int(at['start_id']) + 1}"
            path = folder / f"{n:02d}_{item}_{speed}.gif"
            title = f"{key} {item} {speed} pain={int(at['label'])}"
            rows = episode_gif(model, g["rgb"], title, path, a.stride, a.fps)
            all_rows += rows
            st = np.array([r["static_mae"] for r in rows])
            summary.append(dict(gif=path.relative_to(OUT).as_posix(), trajectory=key, item=item, speed=speed,
                                static_mae_mean=float(np.nanmean(st)), static_mae_max=float(np.nanmax(st)),
                                static_mae_first10=float(np.nanmean(st[:5])), static_mae_last10=float(np.nanmean(st[-5:])),
                                static_false_change_pct_mean=float(np.nanmean([r["static_false_change_pct"] for r in rows]))))
            s = summary[-1]
            print(f"{s['gif']:45s} static MAE mean {s['static_mae_mean']:.4f} max {s['static_mae_max']:.4f} "
                  f"start {s['static_mae_first10']:.4f} end {s['static_mae_last10']:.4f} "
                  f"changed {s['static_false_change_pct_mean']:.2f}%", flush=True)
    csv_write(OUT / f"summary_{a.split}.csv", summary)
    csv_write(OUT / f"frames_{a.split}.csv", all_rows)
    print("DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
