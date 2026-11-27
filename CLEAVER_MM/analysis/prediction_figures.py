"""What the CESN predicts, as joint angles and as images: one-step-ahead vs free-running generation.

Teacher forcing trains the CESN with the true observations fed back; when it runs on its own predictions
(after the observed prefix, or for an unobserved modality) its errors accumulate. These figures show it.
For test episodes (moved layout, one per object x speed), runs of the deployed CESN:
  one-step    both modalities observed (vision every 5 steps): the inference regime
  free, true  observed for the first N_OBS steps, then generating from its own predictions, true hypothesis
  free, wrong the same under the wrong hypothesis (same object, other speed)
  no obs      context only, never observed
Outputs, in <MM_OUT>/experiments/predictions/:
  joints_<object>_<speed>.png   3x3 grid: the 7 joint angles (deg) vs truth, joint RMS error, visual NRMSE
  frames_<object>_<speed>.gif   [real | one-step | free, true | free, wrong], decoded by the autoencoder

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.analysis.prediction_figures
"""
import json

import h5py
import matplotlib
import numpy as np
import torch
from PIL import Image, ImageDraw

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from CLEAVER_MM import config as cfg  # noqa: E402
from CLEAVER_MM import data  # noqa: E402
from CLEAVER_MM.autoencoder.model import load_checkpoint  # noqa: E402
from CLEAVER_MM.cesn import multimodal as mm  # noqa: E402
from CLEAVER_MM.experiments.single_reservoir_test import run_masked, schedule  # noqa: E402
from CLEAVER_MM.experiments.three_selection import perceived  # noqa: E402
from CLEAVER_MM.perception_three import ScenePerception  # noqa: E402

OUT = cfg.MM_OUT / "experiments" / "predictions"
N_OBS = 20
GIF_STRIDE, GIF_FPS, GIF_PX = 3, 8, 128
NV = mm.NV
RUNS = {"one-step": "#1f77b4", "free, true": "#2a9d8f", "free, wrong": "#e4572e", "no obs": "#9aa5b1"}


def main():
    assert not cfg.CONTINUOUS_SPEED, "two-speed tasks only"
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    sel = json.loads((cfg.MM_RESULTS / "selection.json").read_text())["selected"]
    rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5")
    tr = mm.split(rows, ["train", "validation"])
    te = mm.stack(mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents_interp.h5")) if cfg.TEST_RGB else mm.split(rows, ["test"])
    info = mm.normalize(tr, [tr, te], device)
    m = mm.MMCESN(device, leak=sel["leak"], gain_p=sel["gain_p"], gain_v=sel["gain_v"])
    m.fit(tr)
    perc = ScenePerception.fit(cfg.TRAIN + cfg.VALIDATION)
    _, xyn = perceived(te, perc, info, device, cfg.TEST_RGB or cfg.RGB)
    ae = load_checkpoint(cfg.OUT / "autoencoder" / cfg.AE_RUN / "autoencoder.pt", "cuda")[0]
    qm, qs = info["q_mean"], info["q_scale"]
    zm, zs = info["z_mean"], info["z_scale"]

    # one episode per (object, speed): the first with a moved target, else the first
    picks = []
    for i in range(len(cfg.ITEMS)):
        for s in range(len(cfg.SPEEDS)):
            idx = np.flatnonzero((te["item"] == i) & (te["speed"] == s))
            moved = [j for j in idx if te["moved"][j] == 1]
            picks.append(int((moved or list(idx))[0]))
    sel_idx = torch.as_tensor(picks, device=device)
    B, T = len(picks), te["zn"].shape[1]
    item = torch.as_tensor(te["item"][picks], device=device)
    speed = torch.as_tensor(te["speed"][picks], device=device)
    xy_obj = xyn[sel_idx, item]
    z, q = te["zn"][sel_idx], te["qn"][sel_idx]
    static_n = te["static_n"][sel_idx]

    t = torch.arange(T, device=device)
    prefix = (t < N_OBS)[None].expand(B, T)
    one_v, one_p = schedule(B, T, True, True, device)
    runs = {}
    with torch.no_grad():
        c_true = m.context(item, speed, static_n, xy_obj)
        c_wrong = m.context(item, 1 - speed, static_n, xy_obj)
        runs["one-step"] = run_masked(m, c_true, T, z, q, one_v, one_p)[0]
        runs["free, true"] = run_masked(m, c_true, T, z, q, one_v & prefix, one_p & prefix)[0]
        runs["free, wrong"] = run_masked(m, c_wrong, T, z, q, one_v & prefix, one_p & prefix)[0]
        none = torch.zeros(B, T, dtype=torch.bool, device=device)
        runs["no obs"] = run_masked(m, c_true, T, z, q, none, none)[0]

    deg = lambda qn_: np.degrees(qn_[..., :7] * qs[:7] + qm[:7])  # noqa: E731
    q_true = deg(q.cpu().numpy())
    q_pred = {k: deg(v[..., NV:].cpu().numpy()) for k, v in runs.items()}
    names = {i: n.replace("rubiks_cube", "cube") for i, n in enumerate(cfg.ITEMS)}
    with h5py.File(cfg.TEST_RGB or cfg.RGB, "r") as f:
        for b, j in enumerate(picks):
            tag = f"{names[int(te['item'][j])]}_{cfg.SPEEDS[int(te['speed'][j])]}"
            pain = cfg.pain_rule(int(te["item"][j]), int(te["speed"][j]))
            contact = int(te["contact"][j])
            fig, axes = plt.subplots(3, 3, figsize=(13, 9.5), sharex=True)
            steps = np.arange(T)
            for k in range(7):
                ax = axes.flat[k]
                ax.plot(steps, q_true[b, :, k], color="black", lw=2.2, label="truth")
                for name, col in RUNS.items():
                    ax.plot(steps, q_pred[name][b, :, k], color=col, lw=1.4, ls="--" if name == "free, wrong" else "-", label=name)
                ax.set_title(f"joint {k + 1} [deg]", fontsize=11)
            ax = axes.flat[7]
            for name, col in RUNS.items():
                err = np.sqrt(((q_pred[name][b] - q_true[b]) ** 2).mean(1))
                ax.plot(steps, err, color=col, lw=1.4, ls="--" if name == "free, wrong" else "-")
            ax.set_title("joint RMS error [deg]", fontsize=11)
            ax = axes.flat[8]
            for name, col in RUNS.items():
                e = (runs[name][b, :, :NV] - z[b]).square().mean(1).sqrt().cpu().numpy()
                ax.plot(steps, e, color=col, lw=1.4, ls="--" if name == "free, wrong" else "-")
            ax.set_title("visual latent error (NRMSE)", fontsize=11)
            for ax in axes.flat:
                ax.axvline(N_OBS, color="#555555", lw=0.8, ls=":")
                if contact < T:
                    ax.axvline(contact, color="#e4572e", lw=0.8, ls=":")
                ax.grid(alpha=0.25)
                ax.spines[["top", "right"]].set_visible(False)
            for ax in axes[2]:
                ax.set_xlabel("step")
            axes.flat[0].legend(fontsize=8, frameon=False, loc="best")
            fig.suptitle(f"{tag} ({'PAIN' if pain else 'SAFE'}), test, moved layout: observed until step {N_OBS} (dotted), "
                         f"contact at {contact} (red dotted)", fontsize=12)
            fig.tight_layout()
            fig.savefig(OUT / f"joints_{tag}.png", dpi=150)
            plt.close(fig)

            # GIF of decoded predictions
            rgb = f[te["keys"][j]]["rgb"]
            ref = data.to_tensor(rgb[cfg.REFERENCE_FRAME:cfg.REFERENCE_FRAME + 1], "cuda")
            zstat = torch.as_tensor(te["static"][j], device="cuda")[None]
            frames = []
            for tt in range(0, T, GIF_STRIDE):
                small = lambda a: np.asarray(Image.fromarray(a).resize((GIF_PX, GIF_PX), Image.BILINEAR))  # noqa: E731
                real = rgb[cfg.REFERENCE_FRAME + tt]
                tiles = [small(real)]
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    for name in ("one-step", "free, true", "free, wrong"):
                        zd = runs[name][b, tt, :NV].float() * float(zs) + torch.as_tensor(zm, device="cuda", dtype=torch.float32)
                        img, _ = ae.decode(ref, zd[None], zstat)
                        tiles.append(small((img[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)))
                body = np.concatenate(tiles, 1)
                canvas = Image.new("RGB", (body.shape[1], body.shape[0] + 36), "white")
                canvas.paste(Image.fromarray(body), (0, 36))
                d = ImageDraw.Draw(canvas)
                w = GIF_PX
                for k, title in enumerate(("real", "one-step", "free, true", "free, wrong")):
                    d.text((k * w + 6, 4), title, fill=(30, 42, 54))
                status = "observed" if tt < N_OBS else "generating"
                d.text((6, 20), f"{tag} | step {tt} | {status} | contact {contact}", fill=(228, 87, 46) if tt >= contact else (74, 88, 104))
                frames.append(canvas.convert("P", palette=Image.ADAPTIVE, colors=128))
            frames[0].save(OUT / f"frames_{tag}.gif", save_all=True, append_images=frames[1:], duration=int(1000 / GIF_FPS), loop=0,
                           optimize=True)
            print("saved", tag, flush=True)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
