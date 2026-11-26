"""Variability across reservoir seeds and bootstrap confidence intervals (test set).

Seeds: 42 (reported configuration, results/) and the extra seeds in results/seeds/seed<N>/ (detector
re-selected by layout CV for each seed; leak and gain kept). Per seed and observation mode: painful
episodes stopped in time, false alarms, median alarm step of fast painful reaches, target+speed accuracy
after 10 / 20 / 45 steps (and the speed error in the continuous-speed task). Across seeds: mean, standard
deviation, min and max. Bootstrap 95% confidence intervals of "stopped" and "false alarms" resample the
18 (layout, robot start) groups of the test set, not single episodes, since episodes of one group share
the scene; given for seed 42 and for the mean over seeds.
Writes <MM_OUT>/SEEDS.md and <MM_RESULTS>/seeds_summary.json.

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.experiments.seed_summary
"""
import csv
import json

import h5py
import numpy as np

from CLEAVER_MM import config as cfg

MODES = ("vision", "proprio", "vision+proprio")
BOOT, RNG = 5000, np.random.default_rng(0)


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def seed_dirs():
    out = {42: cfg.MM_RESULTS}
    for d in sorted((cfg.MM_RESULTS / "seeds").glob("seed*")):
        if (d / "online.csv").exists():
            out[int(d.name[4:])] = d
    return out


def groups():
    path = cfg.TEST_RGB or cfg.RGB
    with h5py.File(path, "r") as f:
        return {k: int(f[k].attrs["pair_id"]) for k in f}


def per_seed(d, grp):
    on = [r for r in read(d / "online.csv") if r["split"] == "test"]
    hist = read(d / "history.csv")
    out = {}
    for mode in MODES:
        rr = [r for r in on if r["mode"] == mode]
        ep = dict(key=np.array([r["trajectory"] for r in rr]), pain=np.array([int(r["pain"]) for r in rr]),
                  stopped=np.array([int(r["stopped_before_contact"]) for r in rr]),
                  alarm=np.array([r["alarm"] != "" for r in rr]))
        ep["group"] = np.array([grp[k] for k in ep["key"]])
        fast = [float(r["alarm"]) for r in rr if int(r["pain"]) and int(r["speed"]) == 1 and r["alarm"] != ""]
        h = {int(r["frames"]): r for r in hist if r["mode"] == mode}
        row = dict(stopped=100 * ep["stopped"][ep["pain"] == 1].mean(), false_alarms=100 * ep["alarm"][ep["pain"] == 0].mean(),
                   alarm_fast=float(np.median(fast)) if fast else np.nan,
                   **{f"acc{n}": float(h[n]["joint_acc"]) for n in (10, 20, 45) if n in h})
        if "speed_mae_cms" in h.get(20, {}):
            row["speed_mae20"] = float(h[20]["speed_mae_cms"])
        out[mode] = (row, ep)
    return out


def boot_ci(eps):
    """eps: list (one per seed) of episode dicts with the same groups -> CI of mean stopped / false alarms."""
    gs = np.unique(eps[0]["group"])
    st, fa = [], []
    for _ in range(BOOT):
        pick = RNG.choice(gs, len(gs), replace=True)
        s_vals, f_vals = [], []
        for ep in eps:
            idx = np.concatenate([np.flatnonzero(ep["group"] == g) for g in pick])
            p = ep["pain"][idx] == 1
            s_vals.append(ep["stopped"][idx][p].mean())
            f_vals.append(ep["alarm"][idx][~p].mean())
        st.append(100 * np.mean(s_vals))
        fa.append(100 * np.mean(f_vals))
    return tuple(np.percentile(st, [2.5, 97.5])), tuple(np.percentile(fa, [2.5, 97.5]))


def main():
    grp = groups()
    dirs = seed_dirs()
    res = {s: per_seed(d, grp) for s, d in dirs.items()}
    seeds = sorted(res)
    summary, lines = {}, [f"# Seeds and confidence intervals - task `{cfg.TASK}` (test set)", "",
                          f"Reservoir seeds {seeds}; the detector is re-selected by layout CV for each seed (leak/gain fixed). "
                          f"Bootstrap: {BOOT} resamples of the {len(np.unique(list(grp.values())))} (layout, robot start) "
                          "groups of the test set.", ""]
    for mode in MODES:
        keys = [k for k in res[seeds[0]][mode][0]]
        stats = {}
        for k in keys:
            v = np.array([res[s][mode][0][k] for s in seeds], float)
            stats[k] = dict(mean=float(np.nanmean(v)), sd=float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0,
                            min=float(np.nanmin(v)), max=float(np.nanmax(v)), per_seed=dict(zip(map(str, seeds), v.tolist())))
        ci42 = boot_ci([res[42][mode][1]])
        ci_all = boot_ci([res[s][mode][1] for s in seeds])
        summary[mode] = dict(stats=stats, ci95_seed42=dict(stopped=ci42[0], false_alarms=ci42[1]),
                             ci95_mean_over_seeds=dict(stopped=ci_all[0], false_alarms=ci_all[1]))
        lines += [f"## {mode}", "| metric | seed 42 | mean ± sd over seeds | min - max |", "|---|---|---|---|"]
        for k, st in stats.items():
            lines.append(f"| {k} | {st['per_seed']['42']:.1f} | {st['mean']:.1f} ± {st['sd']:.1f} | {st['min']:.1f} - {st['max']:.1f} |")
        lines += ["", f"95% CI, seed 42: stopped {ci42[0][0]:.1f}-{ci42[0][1]:.1f}%, false alarms {ci42[1][0]:.1f}-{ci42[1][1]:.1f}%",
                  f"95% CI, mean over seeds: stopped {ci_all[0][0]:.1f}-{ci_all[0][1]:.1f}%, "
                  f"false alarms {ci_all[1][0]:.1f}-{ci_all[1][1]:.1f}%", ""]
        print(f"{mode:15s} " + " | ".join(f"{k} {st['mean']:.1f}±{st['sd']:.1f}" for k, st in stats.items())
              + f" | CI42 stopped {ci42[0][0]:.0f}-{ci42[0][1]:.0f} FA {ci42[1][0]:.1f}-{ci42[1][1]:.1f}"
              + f" | CI all stopped {ci_all[0][0]:.0f}-{ci_all[0][1]:.0f} FA {ci_all[1][0]:.1f}-{ci_all[1][1]:.1f}", flush=True)
    (cfg.MM_RESULTS / "seeds_summary.json").write_text(json.dumps(dict(seeds=seeds, modes=summary), indent=2))
    (cfg.MM_OUT / "SEEDS.md").write_text("\n".join(lines) + "\n")
    print("saved", cfg.MM_OUT / "SEEDS.md", flush=True)


if __name__ == "__main__":
    main()
