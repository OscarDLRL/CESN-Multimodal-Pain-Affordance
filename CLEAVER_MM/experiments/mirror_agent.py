"""Mirror experiment (DMBN-style): the robot WATCHES another Panda, placed on the opposite side of the table,
perform the touches, and must (1) infer target x speed -> pain from vision alone (the other robot's joints are
never available) and (2) generate its OWN joint trajectory for the same effect (mirror), through the shared
reservoir state.

Data: Data_makers/build_mirror_agent.py re-renders every recorded episode (dense train/validation and the
interpolation test set) with the other Panda executing the same TCP path; the observer stays still, folded.
Labels, contact frame, objects and timing are those of the source episode; the source joints (qpos) are the
mirror ground truth. The AE (v6_dense) is frozen: it never saw the other robot unless stated.

Regimes (CESN hyperparameters and the vision detector tau/K are the ones selected on the own robot, frozen):
  zero_shot    readout fitted on the OWN episodes only (the deployed model)
  adapt_other  readout refitted on the MIRROR train+validation episodes, paired with the own joints of the
               same episode (an upper bound: it is told the correspondence)
  adapt_joint  readout refitted on own + mirror train+validation episodes; tested on the mirror AND on the own
               test set (does learning the other agent hurt the own performance?)
Only the readout changes; AE and reservoir are fixed.

Metrics (test = interpolation set, 108 episodes):
  accuracy   target x speed and pain accuracy vs observed frames (vision only on the mirror)
  online     pain stopped before contact / false alarms with the frozen vision detector
  mirror     NRMSE of the generated OWN joints (angles + differences, normalised) after observing the other
             robot for PRED_FROM steps, under the inferred hypothesis and under the true one; reference: the
             same quantity when the robot watches ITSELF (own vision), and the context-free mean
  shift      NRMSE between mirror and own z_dynamic of the same episode; relative change of z_static

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.experiments.mirror_agent
-> <MM_RESULTS>/mirror_agent/
"""
import json
import os

import h5py
import numpy as np
import torch

from CLEAVER_MM import config as cfg
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.cesn.model import csv_write
from CLEAVER_MM.experiments import early_decision_cv as E
from CLEAVER_MM.perception_three import ScenePerception

# CLEAVER_MM_MIRROR selects the observed agent: "" = side camera, other Panda opposite (datasets/mirror_panda);
# "opposite" / "left" = DMBN cases 1 / 2 under the egocentric camera (datasets/ego/<tag>, task dense_ego).
TAG = os.environ.get("CLEAVER_MM_MIRROR", "")
SFX = f"_{TAG}" if TAG else ""
OUT = cfg.MM_RESULTS / f"mirror_agent{SFX}"
AE = cfg.OUT / "autoencoder" / cfg.AE_RUN
MIRROR = cfg.ROOT / "datasets" / ("ego/" + TAG if TAG else "mirror_panda")
FRAMES = [3, 5, 10, 15, 20, 30, 45, 60, 90, 120, 150]
PRED_FROM = 30
NV = mm.NV


def cat(a, b):
    return {k: (a[k] + b[k]) if isinstance(a[k], list) else np.concatenate([a[k], b[k]]) for k in a}


def copy(d):
    return {k: (list(v) if isinstance(v, list) else v.copy()) for k, v in d.items() if isinstance(v, (list, np.ndarray))}


def perceive_raw(d, perc, path):
    if cfg.TRUE_XY:  # simulator object positions (see config.TRUE_XY)
        return np.asarray(d["objects_xy"], np.float64)
    with h5py.File(path, "r") as f:
        return np.stack([perc(f[k]["rgb"][cfg.REFERENCE_FRAME])[0] for k in d["keys"]])


def norm_xy(xy, info, device):
    return torch.as_tensor(2 * (xy - info["lo"]) / (info["hi"] - info["lo"]) - 1, dtype=torch.float32, device=device)


@torch.no_grad()
def decisions(m, fit, fit_xyn, d, xyn, mode, pm):
    var = E.residual_var(m, fit, fit_xyn[torch.arange(len(fit["keys"])), torch.as_tensor(fit["item"], device=m.device)], mode)
    L = E.gen_losses(m, d, xyn, mode, var=var, w_v=pm.get("w_v", 0.5))
    return E.gen_score(L, pm.get("temp"))


def accuracy(cls, d, frames=FRAMES):
    out = {}
    for n in frames:
        it, sp = cls[:, n - 1] // 2, cls[:, n - 1] % 2
        pain = np.array([cfg.pain_rule(i, s) for i, s in zip(it, sp)])
        out[f"joint_acc@{n}"] = 100 * float(((it == d["item"]) & (sp == d["speed"])).mean())
        out[f"pain_acc@{n}"] = 100 * float((pain == d["label"]).mean())
    return out


def online(score, d, tau, k, step):
    alarms = []
    for i in range(len(d["keys"])):
        run, alarm = 0, None
        for n in range(step, E.T_MAX + 1, step):
            run = run + 1 if score[i, n - 1] > tau else 0
            if run >= k:
                alarm = n
                break
        alarms.append(alarm)
    pain, safe = d["label"] == 1, d["label"] == 0
    stopped = np.array([a is not None and a < c for a, c in zip(alarms, d["contact"])])
    fired = np.array([a is not None for a in alarms])
    fast = [a for a, p, s in zip(alarms, pain, d["speed"]) if p and s == 1 and a is not None]
    return dict(stopped_in_time_pct=100 * float(stopped[pain].mean()), false_alarm_pct=100 * float(fired[safe].mean()),
                median_alarm_fast_pain=float(np.median(fast)) if fast else float("nan"))


@torch.no_grad()
def mirror_generation(m, d, xyn, true_xyn):
    """Own-joint generation from PRED_FROM steps of vision (inferred and true hypothesis)."""
    T = cfg.SEQ_LEN
    L = mm.hypothesis_losses(m, d, xyn, PRED_FROM, "vision")
    it, _, _, _ = mm.decide(L)
    sp = mm.best_speed_context(L)
    it_t = torch.as_tensor(it, device=m.device)
    out = {}
    for name, item, speed, xy in (("inferred", it_t, sp, xyn[torch.arange(len(it)), it_t]),
                                  ("true", torch.as_tensor(d["item"], device=m.device), mm.true_speed(d, m.device), true_xyn)):
        c = m.context(item, speed, d["static_n"], xy)
        y = m.run(c, T, d["zn"][:, :PRED_FROM], None, cfg.OBS_EVERY, 1)
        pred, true = y[:, :, NV:], d["qn"]
        angles = slice(0, 7)  # joint angles only (the differences are a derived signal)
        for w, s, e in (("observed", 0, PRED_FROM), ("future", PRED_FROM, T), ("all", 0, T)):
            out[f"mirror_{name}_{w}"] = float((pred[:, s:e] - true[:, s:e]).square().mean().sqrt())
            out[f"mirror_{name}_{w}_angles"] = float((pred[:, s:e, angles] - true[:, s:e, angles]).square().mean().sqrt())
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(cfg.SEED)
    torch.set_float32_matmul_precision("high")
    sel = json.loads((cfg.MM_RESULTS / "selection.json").read_text())["selected"]
    det = json.loads((cfg.MM_RESULTS / "early_decision" / "detector_selected.json").read_text())["per_mode"]

    own_rows = mm.load(AE / "latents.h5")
    mir_rows = mm.load(AE / f"latents_mirror{SFX}_dense.h5")
    sets = {
        "own_fit": mm.split(own_rows, ["train", "validation"]),
        "mir_fit": mm.split(mir_rows, ["train", "validation"]),
        "own_test": mm.stack(mm.load(AE / "latents_interp.h5")),
        "mir_test": mm.stack(mm.load(AE / f"latents_mirror{SFX}_interp.h5")),
    }
    paths = {"own_fit": cfg.RGB, "mir_fit": MIRROR / "dense.h5", "own_test": cfg.TEST_RGB, "mir_test": MIRROR / "interp.h5"}
    assert sets["own_test"]["keys"] == sets["mir_test"]["keys"] and sets["own_fit"]["keys"] == sets["mir_fit"]["keys"]
    perc = ScenePerception.fit(cfg.TRAIN + cfg.VALIDATION)
    xy_raw = {k: perceive_raw(d, perc, paths[k]) for k, d in sets.items()}
    perception = {k: dict(zip(cfg.ITEMS, (np.linalg.norm(xy_raw[k] - d["objects_xy"], axis=2).mean(0) * 1000).round(1).tolist()))
                  for k, d in sets.items()}
    print("perception XY error mm:", perception, flush=True)

    regimes = {"zero_shot": ["own_fit"], "adapt_other": ["mir_fit"], "adapt_joint": ["own_fit", "mir_fit"]}
    tests = {"zero_shot": [("mir_test", "vision"), ("own_test", "vision"), ("own_test", "vision+proprio")],
             "adapt_other": [("mir_test", "vision")],
             "adapt_joint": [("mir_test", "vision"), ("own_test", "vision"), ("own_test", "vision+proprio")]}
    rows, gen = [], []
    for regime, parts in regimes.items():
        fit = copy(sets[parts[0]])
        fit_xy = xy_raw[parts[0]]
        for p in parts[1:]:
            fit, fit_xy = cat(fit, copy(sets[p])), np.concatenate([fit_xy, xy_raw[p]])
        test = {k: copy(sets[k]) for k in ("own_test", "mir_test")}
        info = mm.normalize(fit, [fit, *test.values()], device)
        m = mm.MMCESN(device, leak=sel["leak"], gain_p=sel["gain_p"], gain_v=sel["gain_v"])
        m.fit(fit)
        fit_xyn = norm_xy(fit_xy, info, device)
        for tname, mode in tests[regime]:
            d = test[tname]
            xyn = norm_xy(xy_raw[tname], info, device)
            pm = det[mode]
            cls, score = decisions(m, fit, fit_xyn, d, xyn, mode, pm)
            step = cfg.OBS_EVERY if mode == "vision" else 1
            row = dict(regime=regime, observed=("other robot" if tname == "mir_test" else "own robot"), mode=mode,
                       fitted_on="+".join(parts), tau=pm["tau"], k=pm["k"],
                       **online(score, d, pm["tau"], pm["k"], step), **accuracy(cls, d))
            rows.append(row)
            print(f"{regime:12s} {row['observed']:12s} {mode:15s} stopped {row['stopped_in_time_pct']:5.1f}% "
                  f"false alarms {row['false_alarm_pct']:5.1f}% | joint acc @10/20/45/90 "
                  + "/".join(f"{row[f'joint_acc@{n}']:.0f}" for n in (10, 20, 45, 90)), flush=True)
            if mode == "vision":
                true_xyn = norm_xy(d["xy"], info, device)
                g = dict(regime=regime, observed=row["observed"], **mirror_generation(m, d, xyn, true_xyn))
                mean_q = fit["qn"].mean(0)
                g["context_free_mean_all"] = float((mean_q[None] - d["qn"]).square().mean().sqrt())
                g["context_free_mean_all_angles"] = float((mean_q[None, :, :7] - d["qn"][:, :, :7]).square().mean().sqrt())
                gen.append(g)
                print(f"{'':12s} own-joint generation NRMSE (inferred / true hypothesis, all steps, angles): "
                      f"{g['mirror_inferred_all_angles']:.3f} / {g['mirror_true_all_angles']:.3f} "
                      f"(context-free mean {g['context_free_mean_all_angles']:.3f})", flush=True)
        if regime == "zero_shot":
            zo, zm_ = test["own_test"]["zn"], test["mir_test"]["zn"]
            so, sm_ = test["own_test"]["static_n"], test["mir_test"]["static_n"]
            shift = dict(dynamic_nrmse=float((zm_ - zo).square().mean().sqrt()),
                         dynamic_own_spread=float(zo.std()),
                         static_relative_change=float(((sm_ - so).norm(dim=1) / so.norm(dim=1).clamp(min=1e-6)).mean()))
            print("latent shift mirror vs own (normalised):", {k: round(v, 3) for k, v in shift.items()}, flush=True)
        del m
        torch.cuda.empty_cache()
    csv_write(OUT / "results.csv", rows)
    csv_write(OUT / "mirror_generation.csv", gen)
    (OUT / "summary.json").write_text(json.dumps(dict(perception_mm=perception, latent_shift=shift, selection=sel,
                                                      detector={k: dict(tau=v["tau"], k=v["k"]) for k, v in det.items()},
                                                      pred_from=PRED_FROM), indent=2) + "\n")
    print("DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
