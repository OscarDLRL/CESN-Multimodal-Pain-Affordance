"""Towards real sensors: a noise-robust velocity estimate and training over a range of noise levels.

Joint encoder noise (Gaussian, s.d. sigma_q rad on the angles) breaks the deployed CESN at ~3e-4 rad,
because its velocity channel is the one-step difference q_t - q_{t-1}, which amplifies the noise.

1. Velocity estimate (causal, from the angles only), chosen on VALIDATION (fit on train, clean training,
   leak/gain and detector settings of the deployed CESN): candidates
       diff1      q_t - q_{t-1}                         (deployed)
       diffK      (q_t - q_{t-K}) / K,  K in 3, 5, 10    (q_t = q_0 for t < 0)
       emaA       v_t = A v_{t-1} + (1 - A)(q_t - q_{t-1}),  A in 0.5, 0.8, 0.9
   criterion: early joint accuracy (steps 2-20, proprioception and vision + proprioception), averaged
   over clean input and the design noise SIGMA_DESIGN, fixed before any result.
2. Models, each with its detector chosen by layout CV on train+validation:
       A   diff1,  clean training, CV on clean held-out layouts                (deployed)
       B   chosen, clean training, CV on clean held-out layouts
       B'  chosen, clean training, CV on held-out layouts with mixed noise
       C   chosen, trained on the clean episodes + COPIES noisy copies, each copy at a random level
           sigma_q ~ U(0, SIGMA_DESIGN) on the angles (velocity recomputed) and uniform noise of random
           level eps ~ U(0, EPS_VISION) on the normalised visual latents; CV with mixed noise
   "Mixed noise": every held-out episode gets its own random level from the same ranges.
3. Test: joint noise sigma_q in TEST_SIGMA (clean vision), plus one combined condition.
Every cell is reported; nothing is chosen on test.

Writes <MM_RESULTS>/real_sensors/{velocity_selection.csv, results.csv, detector_selected.json}.

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.experiments.real_sensors
"""
import json

import numpy as np
import torch

from CLEAVER_MM import config as cfg
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.cesn.model import csv_write
from CLEAVER_MM.experiments import early_decision_cv as E
from CLEAVER_MM.experiments.noise_robustness import KS, TAUS, _norm, fit_copies, perceive, reference_frames, stop_metrics
from CLEAVER_MM.perception_three import ScenePerception

OUT = cfg.MM_RESULTS / "real_sensors"
SIGMA_DESIGN = 1e-3          # rad, upper end of joint encoder noise considered
EPS_VISION = 0.10            # normalised units
COPIES = 4
ESTIMATORS = ["diff1", "diff3", "diff5", "diff10", "ema0.5", "ema0.8", "ema0.9"]
TEST_SIGMA = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
COMBINED = (1e-3, 0.10)      # (sigma_q, eps_vision)
EARLY = (2, 3, 5, 10, 15, 20)


def velocity(q, kind):
    """q [T, 7] angles -> [T, 7] causal velocity estimate (per control step)."""
    if kind.startswith("diff"):
        k = int(kind[4:])
        past = np.concatenate([np.repeat(q[:1], k, 0), q[:-k]], 0)
        return (q - past) / k
    a = float(kind[3:])
    d = np.diff(q, axis=0, prepend=q[:1])
    v = np.zeros_like(q)
    for t in range(1, len(q)):
        v[t] = a * v[t - 1] + (1 - a) * d[t]
    return v


def with_joints(rows, kind, sigma, rng, random_level=False):
    """Rows with (noisy) angles and the chosen velocity estimate; sigma is the level or, if random_level,
    the upper bound of a per-episode uniform level."""
    out = []
    for r in rows:
        r = dict(r)
        q = r["angles"]
        s = rng.uniform(0, sigma) if random_level else sigma
        if s > 0:
            q = (q + s * rng.standard_normal(q.shape)).astype(np.float32)
        r["q"] = np.concatenate([q, velocity(q, kind)], 1).astype(np.float32)
        out.append(r)
    return out


def vision_noise(d, eps, gen, random_level=False):
    if eps == 0:
        return d
    d = dict(d)
    B = d["zn"].shape[0]
    lvl = eps * torch.rand(B, 1, 1, generator=gen, device=d["zn"].device) if random_level else eps
    d["zn"] = d["zn"] + lvl * (2 * torch.rand(d["zn"].shape, generator=gen, device=d["zn"].device) - 1)
    return d


def stack_norm(rows, pairs, info, device):
    d = mm.split_pairs(rows, pairs)
    info = info or mm.normalize(d, [], device)
    _norm(d, info, device)
    return d, info


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    assert cfg.TEST_RGB and cfg.PROPRIO_VEL
    sel = json.loads((cfg.MM_RESULTS / "selection.json").read_text())["selected"]
    det0 = json.loads((cfg.MM_RESULTS / "early_decision" / "detector_selected.json").read_text())["per_mode"]
    rows = [r for r in mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5") if r["pair"] in set(cfg.TRAIN + cfg.VALIDATION)]
    test_rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents_interp.h5")
    for r in rows + test_rows:
        r["angles"] = r["q"][:, :7].copy()
    refs_tr, refs_te = reference_frames(rows, cfg.RGB), reference_frames(test_rows, cfg.TEST_RGB)
    new = lambda: mm.MMCESN(device, leak=sel["leak"], gain_p=sel["gain_p"], gain_v=sel["gain_v"])  # noqa: E731
    lays = E.layouts_of(cfg.TRAIN + cfg.VALIDATION)

    def early_acc(m, tr, xyn_tr_true, va, xyn_va, mode, w_v):
        cls, _ = E.gen_score(E.combine(E.gen_parts(m, va, xyn_va, mode, var=E.residual_var(m, tr, xyn_tr_true, mode)), w_v))
        true = va["item"] * 2 + va["speed"]
        return 100 * np.mean([(cls[:, n - 1] == true).mean() for n in EARLY])

    # 1. velocity estimate on validation
    vsel = []
    perc = ScenePerception.fit(cfg.TRAIN)
    for kind in ESTIMATORS:
        rng = np.random.default_rng(0)
        tr, info = stack_norm(with_joints(rows, kind, 0.0, rng), cfg.TRAIN, None, device)
        m = new()
        m.fit(tr)
        xyn_tr = perceive(tr, refs_tr, perc, info, device)
        xt = xyn_tr[torch.arange(len(tr["keys"])), torch.as_tensor(tr["item"], device=device)]
        row = dict(estimator=kind)
        for s in (0.0, SIGMA_DESIGN):
            va, _ = stack_norm(with_joints(rows, kind, s, np.random.default_rng(1)), cfg.VALIDATION, info, device)
            xyn_va = perceive(va, refs_tr, perc, info, device)
            for mode in ("proprio", "vision+proprio"):
                row[f"{mode}_sigma{s}"] = early_acc(m, tr, xt, va, xyn_va, mode, det0[mode].get("w_v", 0.5))
        row["score"] = float(np.mean([v for k, v in row.items() if k != "estimator"]))
        vsel.append(row)
        print("VELOCITY", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        del m
    csv_write(OUT / "velocity_selection.csv", vsel)
    chosen_kind = max(vsel, key=lambda r: r["score"])["estimator"]
    print("CHOSEN velocity estimate:", chosen_kind, flush=True)

    # 2. models
    models = {"A": ("diff1", False, False), "B": (chosen_kind, False, False),
              "B_mixedCV": (chosen_kind, False, True), "C": (chosen_kind, True, True)}

    def fit_model(pairs, kind, noisy_train, seed):
        rng = np.random.default_rng(seed)
        g = torch.Generator(device=device).manual_seed(seed)
        tr, info = stack_norm(with_joints(rows, kind, 0.0, rng), pairs, None, device)
        copies = [tr]
        if noisy_train:
            for _ in range(COPIES):
                c, _ = stack_norm(with_joints(rows, kind, SIGMA_DESIGN, rng, random_level=True), pairs, info, device)
                copies.append(vision_noise(c, EPS_VISION, g, random_level=True))
        m = new()
        fit_copies(m, tr, copies)
        p = ScenePerception.fit(pairs)
        tv = copies[-1]
        xyn = perceive(tv, refs_tr, p, info, device)
        return m, tv, xyn[torch.arange(len(tv["keys"])), torch.as_tensor(tv["item"], device=device)], info, p

    chosen, results = {}, []
    for name, (kind, noisy_train, mixed_cv) in models.items():
        collected = {}
        for fi, held in enumerate(E.folds(lays)):
            rest = E.pairs_of([l for l in lays if l not in held])
            m, tv, xt, info, p = fit_model(rest, kind, noisy_train, 20 + fi)
            rng = np.random.default_rng(40 + fi)
            g = torch.Generator(device=device).manual_seed(40 + fi)
            va, _ = stack_norm(with_joints(rows, kind, SIGMA_DESIGN if mixed_cv else 0.0, rng, random_level=True),
                               E.pairs_of(held), info, device)
            va = vision_noise(va, EPS_VISION if mixed_cv else 0.0, g, random_level=True)
            xyn_va = perceive(va, refs_tr, p, info, device)
            for mode in mm.MODES:
                parts = E.gen_parts(m, va, xyn_va, mode, var=E.residual_var(m, tv, xt, mode))
                for w in (E.W_VISION if mode == "vision+proprio" else [0.5]):
                    cls, sc = E.gen_score(E.combine(parts, w))
                    c = collected.setdefault((mode, w), dict(cls=[], sc=[], true=[], contact=[], pain=[]))
                    for k_, v in (("cls", cls), ("sc", sc), ("true", va["item"] * 2 + va["speed"]),
                                  ("contact", va["contact"]), ("pain", va["label"])):
                        c[k_].append(v)
            del m
        chosen[name] = {}
        for mode in mm.MODES:
            step = cfg.OBS_EVERY if mode == "vision" else 1
            cand = []
            for (md, w), c in collected.items():
                if md != mode:
                    continue
                cls, true = np.concatenate(c["cls"]), np.concatenate(c["true"])
                early = 100 * np.mean([(cls[:, n - 1] == true).mean() for n in EARLY])
                for r in E.detector(np.concatenate(c["sc"]), np.concatenate(c["contact"]), np.concatenate(c["pain"]), TAUS, KS, step):
                    cand.append(dict(r, w_v=w, early=early))
            ok = [r for r in cand if r["false_alarm"] == 0] or cand
            b = max(ok, key=lambda r: (-r["false_alarm"], r["detect_in_time"], r["median_lead"] or 0, r["early"]))
            chosen[name][mode] = dict(tau=b["tau"], k=b["k"], w_v=b["w_v"], cv_detect=b["detect_in_time"],
                                      cv_false_alarm=b["false_alarm"], cv_early_acc=b["early"])
            print(f"[{name}] CV {mode:15s} detect {b['detect_in_time']:5.1f}% FA {b['false_alarm']:4.1f}% "
                  f"early {b['early']:5.1f} tau {b['tau']} K {b['k']} w_v {b['w_v']}", flush=True)

        m, tv, xt, info, p = fit_model(cfg.TRAIN + cfg.VALIDATION, kind, noisy_train, 99)
        var = {mode: E.residual_var(m, tv, xt, mode) for mode in mm.MODES}
        conds = [(s, 0.0) for s in TEST_SIGMA] + [COMBINED]
        for sq, ev in conds:
            te, _ = stack_norm(with_joints(test_rows, kind, sq, np.random.default_rng(7)),
                               sorted({r["pair"] for r in test_rows}), info, device)
            te = vision_noise(te, ev, torch.Generator(device=device).manual_seed(7))
            xyn_te = perceive(te, refs_te, p, info, device)
            for mode in mm.MODES:
                ch = chosen[name][mode]
                cls, sc = E.gen_score(E.combine(E.gen_parts(m, te, xyn_te, mode, var=var[mode]), ch["w_v"]))
                true = te["item"] * 2 + te["speed"]
                st, fa, alarm = stop_metrics(sc, te, ch["tau"], ch["k"], cfg.OBS_EVERY if mode == "vision" else 1)
                row = dict(model=name, velocity=kind, noisy_training=noisy_train, mixed_cv=mixed_cv, sigma_q=sq,
                           eps_vision=ev, mode=mode, stopped=st, false_alarms=fa, alarm_fast=alarm,
                           **{f"acc{n}": 100 * float((cls[:, n - 1] == true).mean()) for n in (5, 10, 20, 45)})
                results.append(row)
                print(f"[{name}] test sigma_q {sq:<7} eps_v {ev:<4} {mode:15s} stopped {st:5.1f}% FA {fa:5.1f}% "
                      f"alarm {alarm} acc10 {row['acc10']:5.1f} acc20 {row['acc20']:5.1f}", flush=True)
        del m
        csv_write(OUT / "results.csv", results)
        (OUT / "detector_selected.json").write_text(json.dumps(dict(
            velocity=chosen_kind, sigma_design=SIGMA_DESIGN, eps_vision=EPS_VISION, copies=COPIES,
            models={k: dict(velocity=v[0], noisy_training=v[1], mixed_cv=v[2]) for k, v in models.items()},
            per_model=chosen), indent=2))
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
