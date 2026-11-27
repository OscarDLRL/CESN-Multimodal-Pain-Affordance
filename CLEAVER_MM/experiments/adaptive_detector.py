"""False alarms of the noise-trained CESN: stricter CV and a noise-adaptive threshold.

The CESN trained over a range of encoder noise (real_sensors.py, model C) had 0 false alarms in its
layout CV (each held-out episode at ONE random noise level) but 5.6-7.4% on clean test input. Here:
  1. strict CV: every held-out episode is evaluated at every level of CV_LEVELS; a detector must raise
     no false alarm at any level, then maximise detection pooled over levels.
  2. adaptive threshold: a causal estimate of the joint noise from the second differences of the angles
     read so far, s_hat(n) = sqrt(mean_{t<=n, joints} (q_t - 2 q_{t-1} + q_{t-2})^2 / 6) (smooth motion
     leaves almost nothing in the second difference). The threshold is tau_lo when s_hat <= s_cut and
     tau_hi otherwise; (s_cut, tau_lo, tau_hi, K) chosen by the strict CV. Only for the modes that read
     the joints; vision only keeps a fixed threshold (reading the joints there would be leakage).
Detectors compared on the same noise-trained CESN: "mixed" (as in real_sensors.py), "strict fixed",
"strict adaptive". Test levels as in real_sensors.py. Nothing is chosen on test.

Writes <MM_RESULTS>/real_sensors/adaptive_{results.csv, detector_selected.json}.

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.experiments.adaptive_detector
"""
import json

import numpy as np
import torch

from CLEAVER_MM import config as cfg
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.cesn.model import csv_write
from CLEAVER_MM.experiments import early_decision_cv as E
from CLEAVER_MM.experiments.noise_robustness import KS, TAUS, fit_copies, perceive, reference_frames
from CLEAVER_MM.experiments.real_sensors import (COPIES, EPS_VISION, OUT, SIGMA_DESIGN, TEST_SIGMA, COMBINED,
                                                 stack_norm, vision_noise, with_joints)
from CLEAVER_MM.perception_three import ScenePerception

CV_LEVELS = [0.0, 1e-4, 3e-4, 1e-3]          # rad; visual noise scales with it up to EPS_VISION
S_CUT = [5e-5, 1e-4, 2e-4, 4e-4]
EARLY = (2, 3, 5, 10, 15, 20)


def eps_for(sq):
    return EPS_VISION * min(sq / SIGMA_DESIGN, 1.0)


def noise_estimate(q):
    """q [B, T, 7] (noisy) angles -> causal noise estimate [B, T] (rad)."""
    d2 = np.zeros(q.shape[:2])
    d2[:, 2:] = ((q[:, 2:] - 2 * q[:, 1:-1] + q[:, :-2]) ** 2).mean(2)
    cnt = np.maximum(np.arange(q.shape[1]) - 1, 1)
    return np.sqrt(np.cumsum(d2, 1) / cnt / 6)


def first_alarm(above, K, idx):
    """above [B, T] bool; decisions at steps idx (1-based) -> alarm step per episode (nan if none)."""
    run = np.zeros(len(above), int)
    alarm = np.full(len(above), np.nan)
    for n in idx:
        run = np.where(above[:, n - 1], run + 1, 0)
        hit = np.isnan(alarm) & (run >= K)
        alarm[hit] = n
    return alarm


def metrics(alarm, contact, pain):
    ok = ~np.isnan(alarm) & (alarm < contact)
    fa = ~np.isnan(alarm)
    lead = (contact - alarm)[ok & (pain == 1)]
    return 100 * ok[pain == 1].mean(), 100 * fa[pain == 0].mean(), float(np.median(lead)) if len(lead) else 0.0


def candidates(score, shat, contact, pain, step, adaptive):
    idx = np.arange(step, E.T_MAX + 1, step)
    shat = shat[:, :score.shape[1]]
    out = []
    for k in KS:
        for tau in TAUS:
            out.append(dict(kind="fixed", tau=tau, k=k, s_cut=None, tau_hi=None,
                            m=metrics(first_alarm(score > tau, k, idx), contact, pain)))
        if adaptive:
            for s_cut in S_CUT:
                for tlo in TAUS:
                    for thi in TAUS:
                        if thi == tlo:
                            continue
                        thr = np.where(shat > s_cut, thi, tlo)
                        out.append(dict(kind="adaptive", tau=tlo, k=k, s_cut=s_cut, tau_hi=thi,
                                        m=metrics(first_alarm(score > thr, k, idx), contact, pain)))
    return out


def apply(c, score, shat, step):
    idx = np.arange(step, E.T_MAX + 1, step)
    shat = shat[:, :score.shape[1]]
    thr = c["tau"] if c["s_cut"] is None else np.where(shat > c["s_cut"], c["tau_hi"], c["tau"])
    return first_alarm(score > thr, c["k"], idx)


def main():
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    sel = json.loads((cfg.MM_RESULTS / "selection.json").read_text())["selected"]
    rs = json.loads((OUT / "detector_selected.json").read_text())
    kind = rs["velocity"]
    mixed = rs["per_model"]["C"]
    rows = [r for r in mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5") if r["pair"] in set(cfg.TRAIN + cfg.VALIDATION)]
    test_rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents_interp.h5")
    for r in rows + test_rows:
        r["angles"] = r["q"][:, :7].copy()
    refs_tr, refs_te = reference_frames(rows, cfg.RGB), reference_frames(test_rows, cfg.TEST_RGB)
    lays = E.layouts_of(cfg.TRAIN + cfg.VALIDATION)

    def fit_model(pairs, seed):  # model C of real_sensors.py
        rng = np.random.default_rng(seed)
        g = torch.Generator(device=device).manual_seed(seed)
        tr, info = stack_norm(with_joints(rows, kind, 0.0, rng), pairs, None, device)
        copies = [tr]
        for _ in range(COPIES):
            c, _ = stack_norm(with_joints(rows, kind, SIGMA_DESIGN, rng, random_level=True), pairs, info, device)
            copies.append(vision_noise(c, EPS_VISION, g, random_level=True))
        m = mm.MMCESN(device, leak=sel["leak"], gain_p=sel["gain_p"], gain_v=sel["gain_v"])
        fit_copies(m, tr, copies)
        p = ScenePerception.fit(pairs)
        tv = copies[-1]
        xyn = perceive(tv, refs_tr, p, info, device)
        return m, tv, xyn[torch.arange(len(tv["keys"])), torch.as_tensor(tv["item"], device=device)], info, p

    def scored(m, var, src_rows, pairs, sq, info, p, refs, seed):
        d, _ = stack_norm(with_joints(src_rows, kind, sq, np.random.default_rng(seed)), pairs, info, device)
        d = vision_noise(d, eps_for(sq), torch.Generator(device=device).manual_seed(seed))
        xyn = perceive(d, refs, p, info, device)
        shat = noise_estimate(d["q"][..., :7])
        return d, xyn, shat

    # strict CV: every held-out episode at every level
    pool = {}
    for fi, held in enumerate(E.folds(lays)):
        rest = E.pairs_of([l for l in lays if l not in held])
        m, tv, xt, info, p = fit_model(rest, 20 + fi)
        var = {mode: E.residual_var(m, tv, xt, mode) for mode in mm.MODES}
        for li, sq in enumerate(CV_LEVELS):
            va, xyn, shat = scored(m, var, rows, E.pairs_of(held), sq, info, p, refs_tr, 40 + 10 * fi + li)
            for mode in mm.MODES:
                parts = E.gen_parts(m, va, xyn, mode, var=var[mode])
                for w in (E.W_VISION if mode == "vision+proprio" else [0.5]):
                    cls, sc = E.gen_score(E.combine(parts, w))
                    c = pool.setdefault((mode, w), dict(cls=[], sc=[], shat=[], true=[], contact=[], pain=[]))
                    for k_, v in (("cls", cls), ("sc", sc), ("shat", shat), ("true", va["item"] * 2 + va["speed"]),
                                  ("contact", va["contact"]), ("pain", va["label"])):
                        c[k_].append(v)
        print(f"fold {held} done", flush=True)
        del m
    chosen = {"mixed": mixed, "strict_fixed": {}, "strict_adaptive": {}}
    for mode in mm.MODES:
        step = cfg.OBS_EVERY if mode == "vision" else 1
        for name, adaptive in (("strict_fixed", False), ("strict_adaptive", mode != "vision")):
            cand = []
            for (md, w), c in pool.items():
                if md != mode:
                    continue
                cls, true = np.concatenate(c["cls"]), np.concatenate(c["true"])
                early = 100 * np.mean([(cls[:, n - 1] == true).mean() for n in EARLY])
                for r in candidates(np.concatenate(c["sc"]), np.concatenate(c["shat"]), np.concatenate(c["contact"]),
                                    np.concatenate(c["pain"]), step, adaptive):
                    cand.append(dict(r, w_v=w, early=early))
            ok = [r for r in cand if r["m"][1] == 0] or cand
            b = max(ok, key=lambda r: (-r["m"][1], r["m"][0], r["m"][2], r["early"]))
            chosen[name][mode] = dict(tau=b["tau"], k=b["k"], s_cut=b["s_cut"], tau_hi=b["tau_hi"], w_v=b["w_v"],
                                      cv_detect=b["m"][0], cv_false_alarm=b["m"][1], cv_lead=b["m"][2])
            print(f"{name:16s} {mode:15s} {chosen[name][mode]}", flush=True)

    # test
    m, tv, xt, info, p = fit_model(cfg.TRAIN + cfg.VALIDATION, 99)
    var = {mode: E.residual_var(m, tv, xt, mode) for mode in mm.MODES}
    results = []
    pairs_te = sorted({r["pair"] for r in test_rows})
    for sq, ev in [(s, None) for s in TEST_SIGMA] + [COMBINED]:
        d, _ = stack_norm(with_joints(test_rows, kind, sq, np.random.default_rng(7)), pairs_te, info, device)
        d = vision_noise(d, eps_for(sq) if ev is None else ev, torch.Generator(device=device).manual_seed(7))
        xyn = perceive(d, refs_te, p, info, device)
        shat = noise_estimate(d["q"][..., :7])
        for mode in mm.MODES:
            parts = E.gen_parts(m, d, xyn, mode, var=var[mode])
            step = cfg.OBS_EVERY if mode == "vision" else 1
            for name, ch in chosen.items():
                c = dict(ch[mode])
                c.setdefault("s_cut", None)
                _, sc = E.gen_score(E.combine(parts, c["w_v"]))
                alarm = apply(c, sc, shat, step)
                st, fa, lead = metrics(alarm, d["contact"], d["label"])
                results.append(dict(detector=name, sigma_q=sq, eps_vision=eps_for(sq) if ev is None else ev, mode=mode,
                                    stopped=st, false_alarms=fa, median_lead=lead,
                                    shat_median_at_20=float(np.median(shat[:, 19]))))
                print(f"test sigma_q {sq:<7} {mode:15s} {name:16s} stopped {st:5.1f}% FA {fa:5.1f}% lead {lead}", flush=True)
    csv_write(OUT / "adaptive_results.csv", results)
    (OUT / "adaptive_detector_selected.json").write_text(json.dumps(dict(cv_levels=CV_LEVELS, s_cut_grid=S_CUT,
                                                                       per_detector=chosen), indent=2))
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
