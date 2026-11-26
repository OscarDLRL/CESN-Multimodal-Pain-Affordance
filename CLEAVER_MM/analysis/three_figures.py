"""Figures + results summary for the three-object tasks (CLEAVER_MM_TASK = three | dense).

Reads only files written by the experiment scripts, so anyone with the outputs can regenerate them.

<MM_OUT>/dataset/
    01_scenes.png               reference frames (frame 1) of example layouts, all three objects visible
    02_object_positions.png     table XY of every object position: train / validation / test (interpolation)
    03_contact_physics.png      contact speed and impact impulse per object and approach speed
<MM_OUT>/experiments/
    01_accuracy_vs_frames.png   target+speed (joint) accuracy and pain accuracy vs observed frames, per
                                observed modality, nearest-neighbour references dashed
    02_interpolation.png        (dense) joint accuracy when the target is the moved (novel) object vs anchor
    03_early_decision_cv.png    layout-CV accuracy: plain vs whitened inversion (vision + proprioception)
    04_online_stop.png          online stop on test: stopped in time, false alarms, alarm step
    05_ae_gripper_offset.png    shift of the reconstructed gripper vs the real one (validation), per AE run
    06_cesn_vs_mlp.png          CESN vs MLP baseline (same inputs, same selection protocol): accuracy vs
                                frames, pain episodes stopped in time, false alarms (test)
    07_training_cost.png        training cost CESN vs MLP: operations, CPU-seconds, GPU energy, whole selection
    08_inversion_optimizers.png (speed task) inverting the context: enumeration vs optimisers vs simple methods
<MM_OUT>/RESULTS.md             the key numbers as tables

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.analysis.three_figures
"""
import csv
import json

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from CLEAVER_MM import config as cfg  # noqa: E402
from CLEAVER_MM.analysis.final_figures import NEUTRAL, SERIES, TEXT2, style  # noqa: E402

RES = cfg.MM_RESULTS
MODES = {"vision": f"vision (every {cfg.OBS_EVERY} frames)", "proprio": "proprioception", "vision+proprio": "vision + proprioception"}
NN = {"nn_vision": ("nearest neighbour, vision", "--"), "nn_proprio": ("nearest neighbour, proprio", ":")}
OBJ = {name: SERIES[i] for i, name in enumerate(cfg.ITEMS)}  # categorical slots 1-3 (all-pairs safe)
RULE = {"cleaver": "pain at any speed", "brick": "pain only if fast", "rubiks_cube": "never pain"}
FAST_CONTACT = 58  # first contact of the fast approach (60-step reach)


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fnum(x):
    return float(x) if x not in ("", None) else np.nan


def label(name):
    return name.replace("_", " ").replace("rubiks", "Rubik's")


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print("saved", path.relative_to(cfg.BASE), flush=True)


def split_name(pair):
    return "train" if pair in cfg.TRAIN else "validation" if pair in cfg.VALIDATION else "test"


# ------------------------------------------------------------------ dataset
def layouts(path):
    """{layout_id: (split, objects_xy [3,2], reference rgb, moved item or None)} (one episode per layout)."""
    out = {}
    with h5py.File(path, "r") as f:
        for k in sorted(f):
            a = f[k].attrs
            lid = int(a["layout_id"])
            if lid in out:
                continue
            split = "test" if path == cfg.TEST_RGB else split_name(int(a["pair_id"]))
            out[lid] = (split, f[k]["objects_xy"][:], f[k]["rgb"][cfg.REFERENCE_FRAME],
                        a["moved_item"] if "moved_item" in a else None)
    return out


def all_layouts():
    lays = {("main", k): v for k, v in layouts(cfg.RGB).items()}
    if cfg.TEST_RGB:
        lays.update({("interp", k): v for k, v in layouts(cfg.TEST_RGB).items()})
    return lays


def fig_scenes(lays, out):
    pick = []
    for split in ("train", "validation", "test"):
        cand = [v for v in lays.values() if v[0] == split]
        if split == "test" and cfg.TEST_RGB:  # different moved objects
            seen, cand2 = set(), []
            for v in cand:
                if v[3] not in seen:
                    seen.add(v[3])
                    cand2.append(v)
            cand = cand2
        pick += cand[:2]
    fig, axes = plt.subplots(1, len(pick), figsize=(2.1 * len(pick), 2.4))
    for ax, (split, xy, rgb, moved) in zip(np.atleast_1d(axes), pick):
        ax.imshow(rgb[70:230, 20:236])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(split + (f"\nmoved: {label(moved)}" if moved else "\n"), fontsize=8)
    fig.suptitle("All three objects are on the table in every episode (frame 1)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, out / "01_scenes.png")


def fig_positions(lays, out):
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), sharex=True, sharey=True)
    marker = {"train": ("o", 22, 0.55), "validation": ("s", 30, 0.9), "test": ("*", 90, 1.0)}
    for i, (ax, name) in enumerate(zip(axes, cfg.ITEMS)):
        for split, (m, size, alpha) in marker.items():
            pts = np.array([v[1][i] for v in lays.values() if v[0] == split])
            if len(pts) == 0:
                continue
            face = OBJ[name] if split != "validation" else "white"
            ax.scatter(pts[:, 1], pts[:, 0], marker=m, s=size, c=face, edgecolors=OBJ[name], linewidths=1.2,
                       alpha=alpha, label=("test (interpolation)" if cfg.TEST_RGB and split == "test" else split), zorder=3)
        moved = np.array([v[1][i] for v in lays.values() if v[3] == name])
        if len(moved):
            ax.scatter(moved[:, 1], moved[:, 0], marker="o", s=260, facecolors="none", edgecolors=TEXT2, linewidths=1,
                       label="moved (novel) position", zorder=2)
        ax.set_title(f"{label(name)} - {RULE[name]}", fontsize=9)
        ax.set_xlabel("table y [m]")
        ax.invert_yaxis()
        ax.set_aspect("equal")
    axes[0].set_ylabel("table x [m] (towards the camera: down)")
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=7)
    fig.suptitle("Where each object was placed (touch point)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, out / "02_object_positions.png")


def contact_rows():
    rows = []
    for path in [cfg.RGB] + ([cfg.TEST_RGB] if cfg.TEST_RGB else []):
        with h5py.File(path, "r") as f:
            for k in f:
                g = f[k]
                c = g["contact_impulses"][:, :3].sum(1)
                first = int(np.flatnonzero(c > 1e-4)[0])
                tcp = g["tcp_xyz"][:]
                rows.append(dict(item=g.attrs["item"], speed=g.attrs["speed"],
                                 v=float(np.linalg.norm(tcp[first] - tcp[first - 1]) * 20 * 100),
                                 impact=float(c[first:first + 3].mean())))
    return rows


def fig_contact(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.9))
    x = np.arange(len(cfg.ITEMS))
    for ax, key, title in ((axes[0], "v", "speed at first contact [cm/s]"), (axes[1], "impact", "impact impulse (first 3 contact frames)")):
        for j, sp in enumerate(cfg.SPEEDS):
            med = [np.median([r[key] for r in rows if r["item"] == it and r["speed"] == sp]) for it in cfg.ITEMS]
            q = [np.percentile([r[key] for r in rows if r["item"] == it and r["speed"] == sp], [25, 75]) for it in cfg.ITEMS]
            bars = ax.bar(x + (j - 0.5) * 0.36, med, 0.34, color=SERIES[j], label=sp, edgecolor="white", linewidth=1)
            ax.errorbar(x + (j - 0.5) * 0.36, med, yerr=np.abs(np.array(q).T - med), fmt="none", ecolor=TEXT2, lw=1, capsize=2)
            for b, v, qq in zip(bars, med, q):
                ax.text(b.get_x() + b.get_width() / 2, qq[1], f"{v:.2f}" if key == "impact" else f"{v:.1f}",
                        ha="center", va="bottom", fontsize=7, color=TEXT2)
        ax.set_xticks(x, [label(i) for i in cfg.ITEMS])
        ax.set_title(title, fontsize=9)
        ax.grid(axis="x", visible=False)
    axes[0].legend()
    fig.suptitle("Contact physics: fast approaches hit harder (median, bars = interquartile range)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, out / "03_contact_physics.png")


# ------------------------------------------------------------------ experiments
def fig_accuracy(hist, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    for ax, key, title in ((axes[0], "joint_acc", "target AND speed correct"), (axes[1], "pain_acc", "pain correct")):
        for i, (mode, lab) in enumerate(MODES.items()):
            rr = [r for r in hist if r["mode"] == mode]
            ax.plot([int(r["frames"]) for r in rr], [fnum(r[key]) for r in rr], "-o", color=SERIES[i], label=lab, markersize=3)
        for mode, (lab, ls) in NN.items():
            rr = [r for r in hist if r["mode"] == mode]
            ax.plot([int(r["frames"]) for r in rr], [fnum(r[key]) for r in rr], ls, color=NEUTRAL, lw=1.5, label=lab)
        ax.axvline(FAST_CONTACT, color=NEUTRAL, ls="--", lw=1)
        ax.text(FAST_CONTACT, 0.03, " contact (fast)", transform=ax.get_xaxis_transform(), fontsize=7, color=TEXT2)
        ax.set_xscale("log")
        ax.set_xlabel("observed frames")
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, 103)
    axes[0].axhline(100 / 6, color=NEUTRAL, lw=0.8)
    axes[0].text(1, 100 / 6 + 4, "chance (1/6)", fontsize=7, color=TEXT2)
    axes[0].set_ylabel("test accuracy [%]")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("CESN context inversion over 6 hypotheses (target object x speed), test set", x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, out / "01_accuracy_vs_frames.png")


def fig_interpolation(hist, out):
    if "joint_acc_target_moved" not in hist[0]:
        return
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for i, (mode, lab) in enumerate(MODES.items()):
        rr = [r for r in hist if r["mode"] == mode]
        x = [int(r["frames"]) for r in rr]
        ax.plot(x, [fnum(r["joint_acc_target_moved"]) for r in rr], "-", color=SERIES[i], label=f"{lab}: target moved")
        ax.plot(x, [fnum(r["joint_acc_target_anchor"]) for r in rr], ":", color=SERIES[i], lw=1.5, label=f"{lab}: target on a seen slot")
    ax.set_xscale("log")
    ax.set_xlabel("observed frames")
    ax.set_ylabel("target AND speed correct [%]")
    ax.set_ylim(0, 103)
    ax.legend(fontsize=6.5, loc="lower right")
    ax.set_title("Interpolation: unseen object positions inside the training range", fontsize=9)
    fig.tight_layout()
    save(fig, out / "02_interpolation.png")


def fig_early_cv(acc, out):
    if not acc:
        return
    ns = [int(k[1:]) for k in acc[0] if k.startswith("n")]
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    for j, (sig, lab) in enumerate((("gen", "plain prefix loss"), ("white", "whitened by per-step residual variance"))):
        r = next((r for r in acc if r["signal"] == sig and r["mode"] == "vision+proprio"), None)
        if r:
            ax.plot(ns, [fnum(r[f"n{n}"]) for n in ns], "-o", color=SERIES[j], label=lab, markersize=3)
    ax.set_xscale("log")
    ax.set_xlabel("observed frames")
    ax.set_ylabel("target AND speed correct [%]")
    ax.set_ylim(0, 103)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Early decision, layout cross-validation (vision + proprioception)", fontsize=9)
    fig.tight_layout()
    save(fig, out / "03_early_decision_cv.png")


def online_summary(on):
    rows = []
    for mode in MODES:
        rr = [r for r in on if r["split"] == "test" and r["mode"] == mode]
        p = [r for r in rr if int(r["pain"])]
        s = [r for r in rr if not int(r["pain"])]
        fast = [fnum(r["alarm"]) for r in p if int(r["speed"]) == 1 and r["alarm"] != ""]
        row = dict(mode=mode, stopped=100 * np.mean([int(r["stopped_before_contact"]) for r in p]),
                   false_alarms=100 * np.mean([r["alarm"] != "" for r in s]),
                   alarm_fast=float(np.median(fast)) if fast else np.nan)
        if any(int(r["moved"]) >= 0 for r in rr):
            for nm, flag in (("moved", 1), ("anchor", 0)):
                row[f"stopped_{nm}"] = 100 * np.mean([int(r["stopped_before_contact"]) for r in p if int(r["moved"]) == flag])
        rows.append(row)
    return rows


def fig_online(summ, out):
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.6), sharey=True)
    y = np.arange(len(summ))
    for ax, key, title, fmt in ((axes[0], "stopped", "pain episodes stopped in time [%]", "{:.0f}%"),
                                (axes[1], "false_alarms", "no-pain episodes stopped [%]", "{:.1f}%"),
                                (axes[2], "alarm_fast", f"alarm step, fast pain (contact ~{FAST_CONTACT})", "{:.0f}")):
        vals = [r[key] for r in summ]
        ax.barh(y, vals, color=[SERIES[i] for i in range(len(summ))], height=0.6)
        for yy, v in zip(y, vals):
            ax.text(v, yy, " " + fmt.format(v), va="center", fontsize=7, color=TEXT2)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", visible=False)
        if key == "alarm_fast":
            ax.axvline(FAST_CONTACT, color=NEUTRAL, ls="--", lw=1)
            ax.set_xlim(0, FAST_CONTACT + 8)
        else:
            ax.set_xlim(0, 112)
    axes[0].set_yticks(y, [MODES[r["mode"]] for r in summ])
    axes[0].invert_yaxis()
    fig.suptitle("Online stop on the test set (detector frozen by layout cross-validation)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, out / "04_online_stop.png")


def gripper_rows():
    out = {}
    for d in sorted((cfg.MM_OUT / "dataset" / "ae_reconstruction").glob("*/gripper_offset_validation.csv")):
        if d.parent.name.endswith("_trajv1"):  # runs on the superseded trajectory are not comparable
            continue
        rr = read(d)
        out[d.parent.name] = {ph: (np.median([fnum(r["shift_mm"]) for r in rr if r["phase"] == ph]),
                                   np.percentile([fnum(r["shift_mm"]) for r in rr if r["phase"] == ph], 90))
                              for ph in ("approach", "contact", "hold")}
    return out


def fig_gripper(g, out):
    if not g:
        return
    runs = list(g)
    fig, ax = plt.subplots(figsize=(max(4.5, 1.6 * len(runs) + 2), 2.9))
    x = np.arange(len(runs))
    for j, ph in enumerate(("approach", "contact")):
        med = [g[r][ph][0] for r in runs]
        p90 = [g[r][ph][1] for r in runs]
        ax.bar(x + (j - 0.5) * 0.36, med, 0.34, color=SERIES[j], label=f"{ph} (median)", edgecolor="white")
        ax.scatter(x + (j - 0.5) * 0.36, p90, marker="_", s=120, color=TEXT2, label="90th percentile" if j == 0 else None, zorder=3)
    ax.set_xticks(x, runs, fontsize=8)
    ax.set_ylabel("gripper shift [mm]")
    ax.legend(fontsize=7)
    ax.grid(axis="x", visible=False)
    ax.set_title("AE reconstruction: reconstructed vs real gripper (validation, ~4 mm per pixel)", fontsize=9)
    fig.tight_layout()
    save(fig, out / "05_ae_gripper_offset.png")


def mlp_online_summary(on):
    rows = []
    for mode in MODES:
        rr = [r for r in on if r["mode"] == mode]
        p, s_ = [r for r in rr if int(r["pain"])], [r for r in rr if not int(r["pain"])]
        rows.append(dict(mode=mode, stopped=100 * np.mean([int(r["stopped"]) for r in p]),
                         false_alarms=100 * np.mean([r["alarm"] != "" for r in s_])))
    return rows


def fig_cesn_vs_mlp(hist, summ, mlp_hist, mlp_summ, out):
    method = {"CESN": SERIES[0], "MLP": SERIES[1]}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    ax = axes[0]
    for mode, ls in (("vision+proprio", "-"), ("proprio", ":")):
        for name, rows, color in (("CESN", hist, method["CESN"]), ("MLP", mlp_hist, method["MLP"])):
            rr = [r for r in rows if r["mode"] == mode]
            ax.plot([int(r["frames"]) for r in rr], [fnum(r["joint_acc"]) for r in rr], ls, color=color, marker="o", markersize=3,
                    lw=2 if ls == "-" else 1.5, label=f"{name}, {MODES[mode]}")
    ax.axvline(FAST_CONTACT, color=NEUTRAL, ls="--", lw=1)
    ax.set_xscale("log")
    ax.set_ylim(0, 103)
    ax.set_xlabel("observed frames")
    ax.set_ylabel("target AND speed correct [%]")
    ax.set_title("accuracy on test", fontsize=9)
    ax.legend(fontsize=6.5, loc="upper left")
    y = np.arange(len(MODES))
    for ax, key, title in ((axes[1], "stopped", "pain episodes stopped in time [%]"), (axes[2], "false_alarms", "no-pain episodes stopped [%]")):
        for j, (name, rows) in enumerate((("CESN", summ), ("MLP", mlp_summ))):
            vals = [next(r[key] for r in rows if r["mode"] == m) for m in MODES]
            bars = ax.barh(y + (j - 0.5) * 0.38, vals, 0.36, color=method[name], label=name)
            for b, v in zip(bars, vals):
                ax.text(v, b.get_y() + b.get_height() / 2, f" {v:.0f}%", va="center", fontsize=7, color=TEXT2)
        ax.set_xlim(0, 115)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[1].set_yticks(y, [MODES[m] for m in MODES])
    axes[1].invert_yaxis()
    axes[2].set_yticks(y, [])
    axes[2].invert_yaxis()
    axes[2].legend(fontsize=7, loc="lower right")
    fig.suptitle("CESN vs a fully connected network (MLP) on the same inputs, same selection protocol, test set",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, out / "06_cesn_vs_mlp.png")


def fig_training_cost(c, out):
    by = {(r["method"], r["device"]): r for r in c["resources"]}
    b = c["selection_budget"]
    panels = [("operations per training [GMAC]", c["macs"]["cesn_total"] / 1e9, c["macs"]["mlp_total"] / 1e9, "{:.0f}"),
              ("CPU-seconds per training (on CPU)", by[("cesn", "cpu")]["cpu_seconds"], by[("mlp", "cpu")]["cpu_seconds"], "{:.0f}"),
              ("GPU energy per training [J]", by[("cesn", "cuda")]["gpu_energy_j"], by[("mlp", "cuda")]["gpu_energy_j"], "{:.0f}"),
              (f"GPU energy, whole selection [kJ]\n({b['cesn_fits']} vs {b['mlp_fits']} trainings)",
               b["cesn_fits"] * by[("cesn", "cuda")]["gpu_energy_j"] / 1000, b["mlp_fits"] * by[("mlp", "cuda")]["gpu_energy_j"] / 1000, "{:.1f}")]
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.8))
    for ax, (title, a, m, fmt) in zip(axes, panels):
        bars = ax.bar([0, 1], [a, m], 0.6, color=[SERIES[0], SERIES[1]])
        for bar, v in zip(bars, (a, m)):
            ax.text(bar.get_x() + bar.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=7, color=TEXT2)
        ax.set_xticks([0, 1], ["CESN", "MLP"])
        ax.set_title(title, fontsize=8.5)
        ax.grid(axis="x", visible=False)
        ax.text(0.5, 0.92, f"MLP / CESN = {m / a:.1f}x", transform=ax.transAxes, ha="center", fontsize=7, color=TEXT2)
        ax.set_ylim(0, max(a, m) * 1.25)
    fig.suptitle(f"Training cost on the same {c['training_set_episodes']} episodes (lower is better)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, out / "07_training_cost.png")


# categorical palette (reference instance, fixed order; validated adjacent pairs)
PALETTE8 = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def fig_inversion(rows, perc_err, out):
    rows = [r for r in rows if r["split"] == "test"]
    a = [r for r in rows if r["experiment"] == "A speed"]
    methods = list(dict.fromkeys(r["method"] for r in a))
    simple = [r for r in rows if r["experiment"] == "simple" and r["method"].startswith("ridge")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    ax = axes[0]
    for i, mth in enumerate(methods):
        rr = [r for r in a if r["method"] == mth]
        ax.plot([int(r["n"]) for r in rr], [fnum(r["speed_mae_cms"]) for r in rr], "-o", color=PALETTE8[i], markersize=3,
                lw=2 if mth == "grid25" else 1.5, label=mth + (" (deployed)" if mth == "grid25" else ""))
    ax.plot([int(r["n"]) for r in simple], [fnum(r["speed_mae_cms"]) for r in simple], "--", color=NEUTRAL, lw=1.5,
            label="ridge on proprioception (no inversion)")
    ax.set_xscale("log")
    ns = sorted({int(r["n"]) for r in a})
    ax.set_xticks(ns, [str(n) for n in ns])
    ax.minorticks_off()
    ax.set_xlabel("observed steps")
    ax.set_ylabel("speed error [cm/s]")
    ax.set_title("A: speed only, estimation error", fontsize=9)
    ax.legend(fontsize=6.5)
    ax = axes[1]
    at = [r for r in a if int(r["n"]) == 20]
    y = np.arange(len(at))
    vals = [1000 * fnum(r["seconds_per_episode"]) for r in at]
    ax.barh(y, vals, color=[PALETTE8[methods.index(r["method"])] for r in at], height=0.6)
    for yy, v, r in zip(y, vals, at):
        ax.text(v, yy, f" {v:.1f} ms, {fnum(r['cesn_evals_per_episode']):.0f} evals", va="center", fontsize=7, color=TEXT2)
    ax.set_yticks(y, [r["method"] for r in at])
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.9)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("time per episode [ms]")
    ax.set_title("A: cost of one decision (20 steps)", fontsize=9)
    ax = axes[2]
    b = [r for r in rows if r["experiment"] == "B speed+XY" and int(r["n"]) == 45]
    y = np.arange(len(b))
    vals = [fnum(r["xy_err_mm"]) for r in b]
    ax.barh(y, vals, color=PALETTE8[1], height=0.6)
    for yy, v in zip(y, vals):
        ax.text(v, yy, f" {v:.1f}", va="center", fontsize=7, color=TEXT2)
    ax.axvline(perc_err, color=TEXT2, ls="--", lw=1)
    ax.text(perc_err, -0.75, f" perception alone {perc_err:.1f} mm", fontsize=7, color=TEXT2)
    ax.set_yticks(y, [r["method"] for r in b])
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.35)
    ax.set_ylim(len(b) - 0.5, -1.0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("target XY error after inversion [mm]")
    ax.set_title("B: refining the XY too (45 steps)", fontsize=9)
    fig.suptitle("Inverting the CESN context: enumeration vs gradient optimisers vs a simple regression (test)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    save(fig, out / "08_inversion_optimizers.png")


# ------------------------------------------------------------------ summary
def results_md(hist, summ, cross, g, sel, det, contact, mlp=None, cost=None):
    def tbl(header, rows):
        return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows])
    frames = [3, 5, 10, 20, 45, 90]
    lines = [f"# Results - task `{cfg.TASK}` (generated by CLEAVER_MM.analysis.three_figures)", "",
             f"AE run `{cfg.AE_RUN}`; CESN leak {sel['leak']}, proprioceptive gain {sel['gain_p']} (validation); "
             f"detector {det['signal']} with per-mode tau/K from layout CV.", "",
             "## Contact physics (median)",
             tbl(["object", "speed", "contact speed [cm/s]", "impact impulse"],
                 [[label(it), sp, f"{np.median([r['v'] for r in contact if r['item'] == it and r['speed'] == sp]):.1f}",
                   f"{np.median([r['impact'] for r in contact if r['item'] == it and r['speed'] == sp]):.3f}"]
                  for it in cfg.ITEMS for sp in cfg.SPEEDS]), "",
             "## Target AND speed accuracy on test [%] vs observed frames",
             tbl(["observed"] + [str(n) for n in frames],
                 [[m] + [f"{fnum(next(r for r in hist if r['mode'] == m and int(r['frames']) == n)['joint_acc']):.0f}" for n in frames]
                  for m in list(MODES) + list(NN)]), ""]
    if "joint_acc_target_moved" in hist[0]:
        lines += ["## Interpolation: target moved (novel position) / target on a seen slot [%]",
                  tbl(["observed"] + [str(n) for n in frames],
                      [[m] + [f"{fnum(r['joint_acc_target_moved']):.0f} / {fnum(r['joint_acc_target_anchor']):.0f}"
                              for n in frames for r in hist if r["mode"] == m and int(r["frames"]) == n] for m in MODES]), ""]
    head = ["observed", "pain stopped in time", "false alarms", "median alarm step (fast pain)"]
    if "stopped_moved" in summ[0]:
        head += ["stopped, target moved", "stopped, target anchor"]
    lines += ["## Online stop on test", tbl(head, [[r["mode"], f"{r['stopped']:.1f}%", f"{r['false_alarms']:.1f}%", f"{r['alarm_fast']:.0f}"]
                                                   + ([f"{r['stopped_moved']:.1f}%", f"{r['stopped_anchor']:.1f}%"] if "stopped_moved" in r else [])
                                                   for r in summ]), "",
              "## Cross-modal prediction (NRMSE; lower is better)",
              tbl(["observed -> predicted", "window", "CESN", "context-free mean"],
                  [[f"{c['observed']} -> {c['predicted']}", c["window"], f"{fnum(c['nrmse']):.3f}", f"{fnum(c['context_free_mean_nrmse']):.3f}"]
                   for c in cross]), ""]
    if g:
        lines += ["## AE gripper shift on validation [mm] (median / p90)",
                  tbl(["AE run", "approach", "contact", "hold"], [[r] + [f"{v[ph][0]:.1f} / {v[ph][1]:.1f}" for ph in ("approach", "contact", "hold")]
                                                                  for r, v in g.items()]), ""]
    if mlp:
        mh, ms = mlp
        lines += ["## Baseline: MLP on the same inputs, same selection protocol (test)",
                  tbl(["observed", "method", "stopped in time", "false alarms"] + [f"acc @{n}" for n in (5, 20, 45)],
                      [[m, name, f"{next(r['stopped'] for r in s_ if r['mode'] == m):.1f}%",
                        f"{next(r['false_alarms'] for r in s_ if r['mode'] == m):.1f}%"]
                       + [f"{fnum(next(r for r in h_ if r['mode'] == m and int(r['frames']) == n)['joint_acc']):.0f}%" for n in (5, 20, 45)]
                       for m in MODES for name, s_, h_ in (("CESN", summ, hist), ("MLP", ms, mh))]), ""]
    if cost:
        by = {(r["method"], r["device"]): r for r in cost["resources"]}
        b = cost["selection_budget"]
        lines += ["## Training cost (same training set)",
                  tbl(["", "CESN", "MLP"],
                      [["trainable parameters", f"{cost['cesn_trainable']:,}", f"{cost['mlp_trainable']:,}"],
                       ["operations per training [GMAC]", f"{cost['macs']['cesn_total'] / 1e9:.0f}", f"{cost['macs']['mlp_total'] / 1e9:.0f}"],
                       ["CPU-seconds per training", f"{by[('cesn', 'cpu')]['cpu_seconds']:.1f}", f"{by[('mlp', 'cpu')]['cpu_seconds']:.1f}"],
                       ["GPU energy per training [J]", f"{by[('cesn', 'cuda')]['gpu_energy_j']:.0f}", f"{by[('mlp', 'cuda')]['gpu_energy_j']:.0f}"],
                       ["GPU memory of training [MiB]", f"{by[('cesn', 'cuda')]['gpu_mem_above_data_mib']:.0f}", f"{by[('mlp', 'cuda')]['gpu_mem_above_data_mib']:.0f}"],
                       ["trainings for the whole selection", str(b["cesn_fits"]), str(b["mlp_fits"])],
                       ["GPU energy, whole selection [kJ]", f"{b['cesn_fits'] * by[('cesn', 'cuda')]['gpu_energy_j'] / 1000:.1f}",
                        f"{b['mlp_fits'] * by[('mlp', 'cuda')]['gpu_energy_j'] / 1000:.1f}"]]),
                  "One CESN fit (a single ridge solve) serves all three observation modes, and the detector settings are "
                  "chosen without refitting; the MLP is retrained per mode and per configuration. Whole-selection cost "
                  "uses the chosen configuration's cost per training. CPU energy needs root (RAPL), so CPU cost is CPU-seconds.", ""]
    (cfg.MM_OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")
    print("saved", (cfg.MM_OUT / "RESULTS.md").relative_to(cfg.BASE), flush=True)


def main():
    assert cfg.TASK in ("three", "dense", "speed"), "use CLEAVER_MM.analysis.mm_figures for the single-object task"
    style()
    ds, ex = cfg.MM_OUT / "dataset", cfg.MM_OUT / "experiments"
    lays = all_layouts()
    fig_scenes(lays, ds)
    fig_positions(lays, ds)
    contact = contact_rows()
    fig_contact(contact, ds)
    hist, on = read(RES / "history.csv"), read(RES / "online.csv")
    acc_cv = read(RES / "early_decision" / "accuracy_cv.csv") if (RES / "early_decision" / "accuracy_cv.csv").exists() else []
    fig_accuracy(hist, ex)
    fig_interpolation(hist, ex)
    fig_early_cv(acc_cv, ex)
    summ = online_summary(on)
    fig_online(summ, ex)
    g = gripper_rows()
    fig_gripper(g, ex)
    mlp = cost = None
    if (RES / "baseline_mlp" / "online.csv").exists():
        mlp = (read(RES / "baseline_mlp" / "history.csv"), mlp_online_summary(read(RES / "baseline_mlp" / "online.csv")))
        fig_cesn_vs_mlp(hist, summ, *mlp, ex)
    inv = RES / "inversion_optimizers" / "results.csv"
    if inv.exists():
        fig_inversion(read(inv), json.loads((inv.parent / "perception_error_mm.json").read_text())["test"], ex)
    if (RES / "training_cost.json").exists():
        cost = json.loads((RES / "training_cost.json").read_text())
        fig_training_cost(cost, ex)
    results_md(hist, summ, read(RES / "crossmodal.csv"), g, json.loads((RES / "selection.json").read_text())["selected"],
               json.loads((RES / "early_decision" / "detector_selected.json").read_text()), contact, mlp, cost)


if __name__ == "__main__":
    main()
