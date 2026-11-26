"""Three-object tasks: evaluation on the TEST set.
task three: test layouts 7, 8 of the same dataset (36 episodes).
task dense: the separate interpolation dataset (cfg.TEST_RGB, 108 episodes; unseen positions inside the
            training range); results are also split by whether the TARGET is the moved (novel) object.

Fit on train+validation with the validation-selected leak/gain. Static vision on frame 1 gives the
XY of the three objects (all present in every scene); the CESN inverts 6 hypotheses
(target object x approach speed) from the dynamic modalities; pain = rule(target, speed).

1. history.csv    target / speed / joint / pain accuracy vs observed frames, per observed modality,
                  plus nearest-neighbour references and the static-only chance level
2. crossmodal.csv prediction of the unobserved modality from the observed one
3. online.csv     online stop before contact (frozen tau and 2 consecutive decisions, as before)
                  also run on VALIDATION (fit on train) as a diagnostic, never used to pick anything

    python -m CLEAVER_MM.experiments.three_evaluation
"""
import json

import numpy as np
import torch

from CLEAVER_MM import config as cfg
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.cesn.model import csv_write
from CLEAVER_MM.experiments import early_decision_cv as E
from CLEAVER_MM.experiments.three_selection import nn_decide, perceived
from CLEAVER_MM.perception_three import ScenePerception

OUT = cfg.MM_RESULTS
FRAMES = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 30, 45, 60, 90, 120, 150, 180, 210, 222, 240]
PRED_FROM = 30


def accuracy_row(mode, n, it, sp, d, v_est=None):
    pain = np.array([cfg.pain_rule(i, s) for i, s in zip(it, sp)])
    ok_t, ok_s = it == d["item"], sp == d["speed"]
    brick = d["item"] == 1
    row = dict(mode=mode, frames=n, target_acc=100 * ok_t.mean(), speed_acc=100 * ok_s.mean(),
               joint_acc=100 * (ok_t & ok_s).mean(), pain_acc=100 * (pain == d["label"]).mean(),
               pain_acc_brick=100 * (pain[brick] == d["label"][brick]).mean())
    if (d["moved"] >= 0).all():
        for name, m in (("moved", d["moved"] == 1), ("anchor", d["moved"] == 0)):
            row[f"joint_acc_target_{name}"] = 100 * (ok_t & ok_s)[m].mean()
    if v_est is not None:  # continuous speed: error of the estimated cruise speed
        err = np.abs(np.asarray(v_est) - d["speed_v"])
        row.update(speed_mae_cms=float(err.mean()), speed_median_err_cms=float(np.median(err)))
        for v in np.unique(d["speed_v"]):
            row[f"speed_est_mean_at_{v:g}"] = float(np.asarray(v_est)[d["speed_v"] == v].mean())
    return row


def whitened(m, fit_set, fit_xyn, d, xyn, mode, w_v=0.5, temp=None):
    """[B, T_MAX] joint class and pain score of the whitened generative inversion (frozen detector)."""
    true_xy = fit_xyn[torch.arange(len(fit_set["keys"])), torch.as_tensor(fit_set["item"], device=m.device)]
    L = E.gen_losses(m, d, xyn, mode, var=E.residual_var(m, fit_set, true_xy, mode), w_v=w_v)
    cls, score = E.gen_score(L, temp)
    return cls, score, (E.gen_speed(L) if cfg.CONTINUOUS_SPEED else None)


def online(m, fit_set, fit_xyn, d, xyn, tag, det):
    rows = []
    for mode in mm.MODES:
        step = cfg.OBS_EVERY if mode == "vision" else 1
        tau, k = det["per_mode"][mode]["tau"], det["per_mode"][mode]["k"]
        pm = det["per_mode"][mode]
        _, score, _ = whitened(m, fit_set, fit_xyn, d, xyn, mode, pm.get("w_v", 0.5), pm.get("temp"))
        for i in range(len(d["keys"])):
            run, alarm = 0, None
            for n in range(step, E.T_MAX + 1, step):
                run = run + 1 if score[i, n - 1] > tau else 0
                if run >= k:
                    alarm = n
                    break
            rows.append(dict(split=tag, mode=mode, trajectory=d["keys"][i], item=int(d["item"][i]), moved=int(d["moved"][i]),
                             speed=int(d["speed"][i]), pain=int(d["label"][i]), contact=int(d["contact"][i]), alarm=alarm,
                             tau=tau, k=k, stopped_before_contact=int(alarm is not None and alarm < d["contact"][i]),
                             lead=(int(d["contact"][i]) - alarm) if alarm is not None else None))
    for mode in mm.MODES:
        rr = [r for r in rows if r["mode"] == mode]
        p = [r for r in rr if r["pain"]]
        s = [r for r in rr if not r["pain"]]
        by = {name: [r for r in p if r["item"] == i] for i, name in enumerate(cfg.ITEMS)}
        txt = " ".join(f"{k_} {100 * np.mean([r['stopped_before_contact'] for r in v]):5.1f}%" for k_, v in by.items() if v)
        fa = {name: round(100 * np.mean([r["alarm"] is not None for r in s if r["item"] == i]), 1)
              for i, name in enumerate(cfg.ITEMS) if any(r["item"] == i for r in s)}
        fast = [r["alarm"] for r in p if r["speed"] == 1 and r["alarm"] is not None]
        print(f"ONLINE[{tag}] {mode:15s} pain stopped in time {100 * np.mean([r['stopped_before_contact'] for r in p]):5.1f}% "
              f"({txt}) | false alarms {100 * np.mean([r['alarm'] is not None for r in s]):5.1f}% {fa} | "
              f"median alarm step fast pain {np.median(fast) if fast else None}", flush=True)
        if (d["moved"] >= 0).all():
            for nm, flag in (("target moved", 1), ("target anchor", 0)):
                pp = [r for r in p if r["moved"] == flag]
                ss = [r for r in s if r["moved"] == flag]
                print(f"      {nm:14s} stopped {100 * np.mean([r['stopped_before_contact'] for r in pp]):5.1f}% | "
                      f"false alarms {100 * np.mean([r['alarm'] is not None for r in ss]):5.1f}%", flush=True)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(cfg.SEED)
    torch.set_float32_matmul_precision("high")
    sel = json.loads((OUT / "selection.json").read_text())["selected"]
    det = json.loads((OUT / "early_decision" / "detector_selected.json").read_text())  # chosen by layout CV
    rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5")

    # diagnostic on validation: fit on train only, same frozen detector
    tr0, va = mm.split(rows, ["train"]), mm.split(rows, ["validation"])
    info0 = mm.normalize(tr0, [tr0, va], device)
    m0 = mm.MMCESN(device, leak=sel["leak"], gain_p=sel["gain_p"], gain_v=sel["gain_v"])
    m0.fit(tr0)
    perc0 = ScenePerception.fit(cfg.TRAIN)
    on = online(m0, tr0, perceived(tr0, perc0, info0, device)[1], va, perceived(va, perc0, info0, device)[1], "validation", det)
    del m0

    tr = mm.split(rows, ["train", "validation"])
    if cfg.TEST_RGB:
        te = mm.stack(mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents_interp.h5"))
    else:
        te = mm.split(rows, ["test"])
    info = mm.normalize(tr, [tr, te], device)
    m = mm.MMCESN(device, leak=sel["leak"], gain_p=sel["gain_p"], gain_v=sel["gain_v"])
    m.fit(tr)
    perc = ScenePerception.fit(cfg.TRAIN + cfg.VALIDATION)
    xy_p, xyn_p = perceived(te, perc, info, device, cfg.TEST_RGB or cfg.RGB)
    _, xyn_fit = perceived(tr, perc, info, device)
    err = np.linalg.norm(xy_p - te["objects_xy"], axis=2) * 1000
    print("config (validation-selected):", sel, "| test perception XY error mm",
          dict(zip(cfg.ITEMS, err.mean(0).round(1))), flush=True)

    hist = []
    for mode in mm.MODES:
        cls, _, vest = whitened(m, tr, xyn_fit, te, xyn_p, mode, det["per_mode"][mode].get("w_v", 0.5))
        for n in [f for f in FRAMES if f <= E.T_MAX]:
            hist.append(accuracy_row(mode, n, cls[:, n - 1] // 2, cls[:, n - 1] % 2, te, None if vest is None else vest[:, n - 1]))
    for mode, key in (("nn_vision", "zn"), ("nn_proprio", "qn")):
        for n in FRAMES:
            hist.append(accuracy_row(mode, n, *nn_decide(tr, te, key, n, xy_p), te))
    csv_write(OUT / "history.csv", hist)
    for mode in list(mm.MODES) + ["nn_vision", "nn_proprio"]:
        print(f"{mode:15s} frames: target/speed/joint/pain  " + "  ".join(
            f"{h['frames']}:{h['target_acc']:.0f}/{h['speed_acc']:.0f}/{h['joint_acc']:.0f}/{h['pain_acc']:.0f}"
            for h in hist if h["mode"] == mode and h["frames"] in (1, 3, 5, 10, 20, 45, 90, 150)), flush=True)
        if "speed_mae_cms" in hist[0] and mode in mm.MODES:
            print(f"{'':15s} speed estimate MAE [cm/s]  " + "  ".join(
                f"{h['frames']}:{h['speed_mae_cms']:.2f}" for h in hist if h["mode"] == mode and h["frames"] in (3, 5, 10, 20, 45, 90, 150, 240)), flush=True)
        if "joint_acc_target_moved" in hist[0]:
            print(f"{'':15s} joint acc, target = moved (novel) / anchor object  " + "  ".join(
                f"{h['frames']}:{h['joint_acc_target_moved']:.0f}/{h['joint_acc_target_anchor']:.0f}"
                for h in hist if h["mode"] == mode and h["frames"] in (3, 5, 10, 20, 45, 90, 150)), flush=True)
    print("static only (frame 1): target chance 33%, pain accuracy of the best constant guess "
          f"{100 * max(te['label'].mean(), 1 - te['label'].mean()):.0f}%", flush=True)

    T = cfg.SEQ_LEN
    cross = []
    mean_z, mean_q = tr["zn"].mean(0), tr["qn"].mean(0)
    with torch.no_grad():
        for mode, target in (("vision", "proprio"), ("proprio", "vision")):
            L = mm.hypothesis_losses(m, te, xyn_p, PRED_FROM, mode)
            it, _, _, _ = mm.decide(L)
            sp = mm.best_speed_context(L)
            it_t = torch.as_tensor(it, device=device)
            c = m.context(it_t, sp, te["static_n"], xyn_p[torch.arange(len(it)), it_t])
            y = m.run(c, T, te["zn"][:, :PRED_FROM] if mode == "vision" else None,
                      te["qn"][:, :PRED_FROM] if mode == "proprio" else None, cfg.OBS_EVERY, 1)
            pred, true, ref = ((y[:, :, mm.NV:], te["qn"], mean_q) if target == "proprio" else (y[:, :, :mm.NV], te["zn"], mean_z))
            for name, s, e in (("observed window", 0, PRED_FROM), ("future", PRED_FROM, T), ("all", 0, T)):
                cross.append(dict(observed=mode, predicted=target, window=name,
                                  nrmse=float((pred[:, s:e] - true[:, s:e]).square().mean().sqrt()),
                                  context_free_mean_nrmse=float((ref[None, s:e] - true[:, s:e]).square().mean().sqrt())))
    csv_write(OUT / "crossmodal.csv", cross)
    for c_ in cross:
        print(f"CROSS {c_['observed']:8s}->{c_['predicted']:8s} {c_['window']:16s} NRMSE {c_['nrmse']:.3f} "
              f"(context-free mean {c_['context_free_mean_nrmse']:.3f})", flush=True)

    on += online(m, tr, xyn_fit, te, xyn_p, "test", det)
    csv_write(OUT / "online.csv", on)
    print("DONE", OUT, flush=True)


if __name__ == "__main__":
    main()
