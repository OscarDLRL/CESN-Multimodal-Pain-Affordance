"""Figures for the two-modality experiment -> outputs/final/multimodal/{dataset,experiments}/.

dataset/01_objects.png             the 3 objects (same position and robot start) + pain rule
dataset/02_object_positions.png    the 9 positions (cleaver, robot start R5)
experiments/01_modalities.png      speed and cube-pain accuracy vs history, per observed modality
experiments/02_crossmodal.png      DMBN-like: joints predicted from vision; frames imagined from joints
experiments/03_online_stop.png     online stop before contact per modality

    python -m CLEAVER_MM.analysis.mm_figures
"""
import csv

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from CLEAVER_MM import config as cfg  # noqa: E402
from CLEAVER_MM.analysis.final_figures import GRID, NEUTRAL, SERIES, TEXT, TEXT2, grid_figure, style  # noqa: E402

ROOT = cfg.OUT / "final" / "multimodal"
RES = ROOT / "results"
MODES = {"vision": f"vision only (every {cfg.OBS_EVERY} frames)", "proprio": "proprioception only (every frame)",
         "vision+proprio": "vision + proprioception"}
FIX_POS, FIX_START = 4, 4


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def episodes(**match):
    with h5py.File(cfg.RGB, "r") as f:
        for k in sorted(x for x in f if x.startswith("trajectory_")):
            a = f[k].attrs
            if all(int(a[key]) == v for key, v in match.items()):
                yield k, a, f[k]["rgb"][cfg.REFERENCE_FRAME], f[k]["target_world"][:2]


def dataset_figures(out):
    rows = {int(a["item_id"]): (rgb, xy) for k, a, rgb, xy in episodes(object_id=FIX_POS, start_id=FIX_START, speed_id=0)}
    rule = {0: "pain at any speed", 1: "pain only if fast", 2: "never pain"}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
    for i, ax in enumerate(axes):
        ax.imshow(rows[i][0][90:220, 60:200])
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{cfg.ITEMS[i].replace('_', ' ')}\n{rule[i]}", fontsize=9)
    fig.suptitle(f"Objects (position K{FIX_POS + 1}, robot start R{FIX_START + 1}, zoomed)", x=0.02, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "01_objects.png")
    plt.close(fig)
    pos = {int(a["object_id"]): (rgb, xy) for k, a, rgb, xy in episodes(start_id=FIX_START, item_id=0, speed_id=0)}
    split = lambda p: "train" if 9 * p + FIX_START in cfg.TRAIN else "validation" if 9 * p + FIX_START in cfg.VALIDATION else "test"  # noqa: E731
    roles = {p: split(p) for p in pos}
    grid_figure({p: (v[0], v[1], roles[p]) for p, v in pos.items()}, "K",
                f"Object positions K1–K9 (cleaver shown, robot start R{FIX_START + 1}); role in brackets",
                out / "02_object_positions.png", lambda r: r[2])


def modalities(out):
    rows = read(RES / "history.csv")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for i, (m, label) in enumerate(MODES.items()):
        rr = [r for r in rows if r["mode"] == m]
        x = [int(r["frames"]) for r in rr]
        a1.plot(x, [float(r["speed_acc"]) for r in rr], "-o", color=SERIES[i], label=label)
        a2.plot(x, [float(r["pain_acc_cube"]) for r in rr], "-o", color=SERIES[i], label=label)
    for key, ls, lab in (("nn_vision", "--", "nearest neighbour, vision"), ("nn_proprio", ":", "nearest neighbour, proprioception")):
        rr = [r for r in rows if r["mode"] == key]
        x = [int(r["frames"]) for r in rr]
        a1.plot(x, [float(r["speed_acc"]) for r in rr], ls, color=NEUTRAL, lw=1.5, label=lab)
        a2.plot(x, [float(r["pain_acc_cube"]) for r in rr], ls, color=NEUTRAL, lw=1.5, label=lab)
    for ax, title in ((a1, "Approach speed (slow / fast), all objects"), (a2, "Pain on the cube (decided by speed)")):
        ax.set_xscale("log")
        ax.set_xlabel("observed history (frames, log scale)")
        ax.set_ylabel("accuracy (%)")
        ax.set_ylim(40, 103)
        ax.axhline(50, color=NEUTRAL, lw=0.8)
        ax.set_title(title, loc="left")
        ax.axvline(58, color=NEUTRAL, ls="--", lw=1)
        ax.text(58, 0.02, " contact (fast)", transform=ax.get_xaxis_transform(), fontsize=7, color=TEXT2)
    h, l = a1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Test positions K5, K6 (36 episodes). Object + XY from static vision (frame 1, 100% object accuracy); "
                 "speed from the CESN", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "01_modalities.png")
    plt.close(fig)


def crossmodal(out):
    ex = np.load(RES / "examples.npz")
    frames, n0 = ex["frames"], int(ex["pred_from"])
    fig = plt.figure(figsize=(10, 5.6))
    gs = fig.add_gridspec(3, len(frames), height_ratios=[1.25, 1, 1])
    ax = fig.add_subplot(gs[0, :])
    t = np.arange(len(ex["q_true"]))
    for j, c in zip((1, 3, 5), SERIES[:3]):
        ax.plot(t, ex["q_true"][:, j], color=c, lw=2, label=f"joint {j + 1} real")
        ax.plot(t, ex["q_pred_from_vision"][:, j], color=c, lw=1.5, ls="--")
    ax.axvspan(0, n0, color=GRID, zorder=0)
    ax.text(n0 / 2, 0.97, f"observed\n(vision only)", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7, color=TEXT2)
    ax.axvline(int(ex["contact"]), color=NEUTRAL, ls="--", lw=1)
    ax.text(int(ex["contact"]), 0.03, " contact", transform=ax.get_xaxis_transform(), fontsize=7, color=TEXT2)
    ax.set_xlabel("frame")
    ax.set_ylabel("joint angle (rad)")
    ax.set_title("Vision → proprioception: joints predicted from 30 frames of vision (dashed) vs real (solid)", loc="left", fontsize=9)
    ax.legend(ncol=3, fontsize=7, loc="upper right")
    for c, f in enumerate(frames):
        for r, (img, name) in enumerate(((ex["real"][c], "real"), (ex["imagined"][c], "imagined from joints"))):
            a = fig.add_subplot(gs[1 + r, c])
            a.imshow(img)
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
            if r == 0:
                a.set_title(f"frame {f}", fontsize=8)
            if c == 0:
                a.set_ylabel(name, fontsize=8)
    fig.suptitle(f"Cross-modal prediction (DMBN-like), test episode {ex['key']} (cube, fast). Bottom: proprioception → "
                 f"vision: the CESN observes only joints (first {n0} frames, no camera), then runs on its own predictions; "
                 f"frames decoded by the AE", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "02_crossmodal.png")
    plt.close(fig)


def online(out):
    rows = read(RES / "online.csv")
    groups = [("cleaver (pain)", lambda r: r["item"] == "0"), ("cube fast (pain)", lambda r: r["item"] == "1" and r["speed"] == "1")]
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    y, labels = 0, []
    for i, (m, label) in enumerate(MODES.items()):
        for g, (gname, sel) in enumerate(groups):
            rr = [r for r in rows if r["mode"] == m and sel(r)]
            lead = [float(r["lead"]) for r in rr if r["lead"] not in ("", None)]
            ok = 100 * np.mean([int(r["stopped_before_contact"]) for r in rr])
            ax.barh(y, np.median(lead) if lead else 0, color=SERIES[i], height=0.7)
            ax.text((np.median(lead) if lead else 0) + 1, y, f"{ok:.0f}% stopped, median lead {np.median(lead):.0f} frames"
                    if lead else f"{ok:.0f}% stopped", va="center", fontsize=7, color=TEXT)
            labels.append(f"{gname}\n{label}")
            y += 1
        y += 0.6
    ticks = [i + (i // 2) * 0.6 for i in range(len(labels))]
    ax.set_yticks(ticks, labels, fontsize=7)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("frames between the stop and the nominal contact (median)")
    fa = {m: 100 * np.mean([r["alarm"] not in ("", None) for r in rows if r["mode"] == m and r["pain"] == "0"]) for m in MODES}
    ax.set_title("Online stop before contact (test). False stops on safe episodes: " +
                 ", ".join(f"{k} {v:.0f}%" for k, v in fa.items()), loc="left", fontsize=8)
    ax.set_xlim(0, 175)
    fig.tight_layout()
    fig.savefig(out / "03_online_stop.png")
    plt.close(fig)


def main():
    style()
    ds, ex = ROOT / "dataset", ROOT / "experiments"
    ds.mkdir(parents=True, exist_ok=True)
    ex.mkdir(parents=True, exist_ok=True)
    dataset_figures(ds)
    modalities(ex)
    crossmodal(ex)
    online(ex)
    print("DONE", ROOT, flush=True)


if __name__ == "__main__":
    main()
