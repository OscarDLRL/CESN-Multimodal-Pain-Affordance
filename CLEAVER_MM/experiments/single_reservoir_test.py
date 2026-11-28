"""One reservoir that keeps working when a modality is missing: modality-dropout teacher forcing, visual gain,
and a sensor-failure test. A TEST experiment: the deployed CESN is not changed.

1. Training variants of the SAME single-reservoir CESN:
     TF  teacher forcing on both modalities (deployed)
     MD  modality-dropout teacher forcing: after the teacher-forced fit, every training episode is run again
         three times with the deployment observation schedules (both; vision only; proprio only), the
         missing modality fed back from the CESN's own prediction; the readout is refitted on the
         teacher-forced states plus these states, targets always the true observations (DMBN's idea of
         training with modalities withheld, at the cost of a few more ridge passes)
   Selection on VALIDATION (fit on train) by the deployed criterion (mean early joint accuracy over the
   three observation modes): leak x proprio gain x visual gain gamma_v x {TF, MD}. gamma_v was never
   selected before (fixed at 1).
2. For the deployed CESN and the selected MD CESN: detector by layout CV, then on TEST:
     accuracy and online stop per observation mode; shared state (as shared_state.py);
     joint encoder noise; sensor failures.
3. Sensor failures at step T_FAIL (test, vision + proprioception), the failed modality then:
     camera_frozen  last camera latent repeated        camera_noise   uniform noise +-1 (normalised)
     joints_frozen  angles held (differences 0)        joints_noise   Gaussian noise s.d. 1 (normalised)
   policies:
     naive     keep feeding the failed sensor as an observation
     oracle    from T_FAIL on, the failed modality is treated as unobserved: its feedback is the CESN's own
               prediction and it leaves the loss (as in the single-modality modes)
     detected  the same switch, triggered per episode when the whitened prediction error of that modality
               (best hypothesis, mean over a short window) exceeds a threshold set on clean VALIDATION
               episodes (1.5 x the largest value seen there)
   The same failures for the CNMP baseline (seed 42, selected configuration), naive and oracle.
Nothing is chosen on test.

Writes <MM_RESULTS>/single_reservoir/.

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.experiments.single_reservoir_test
"""
import itertools
import json

import numpy as np
import torch

from CLEAVER_MM import config as cfg
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.cesn.model import csv_write
from CLEAVER_MM.experiments import early_decision_cv as E
from CLEAVER_MM.experiments.noise_robustness import KS, TAUS, perceive, reference_frames, stop_metrics
from CLEAVER_MM.experiments.real_sensors import stack_norm, with_joints
from CLEAVER_MM.experiments.three_selection import EARLY, LATE
from CLEAVER_MM.perception_three import ScenePerception

OUT = cfg.MM_RESULTS / "single_reservoir"
NV, NP = mm.NV, mm.NP
GRID = dict(leak=[0.15, 0.3], gain_p=[1.0, 3.0], gain_v=[1.0, 3.0, 10.0], training=["TF", "MD"])
T_FAIL = 5
FAULTS = ["camera_frozen", "camera_noise", "joints_frozen", "joints_noise"]
POLICIES = ["naive", "oracle", "detected"]
WINDOW = {"v": 3, "p": 5}          # observations in the failure-detection window
SCHEDULES = {"both": (True, True), "vision": (True, False), "proprio": (False, True)}


# ------------------------------------------------------------------ CESN with per-step observation masks
@torch.no_grad()
def run_masked(m, c, T, z, q, mv, mp, collect=False):
    """As MMCESN.run, with masks mv, mp [B, T] (bool): the observation is fed back where True, the CESN's
    own prediction elsewhere. Returns predictions [B, T, NV+NP] (and features if collect)."""
    B = len(c)
    r = c.new_zeros(B, m.n)
    pv, pp = c.new_zeros(B, NV), c.new_zeros(B, NP)
    base = c @ m.Win + m.bias
    co = torch.cat([c.new_ones(B, 1), m._ctx_out(c)], -1)
    ys, fs = [], []
    for t in range(T):
        r = (1 - m.leak) * r + m.leak * torch.tanh(base + r @ m.W + pv @ m.Wv + pp @ m.Wp)
        f = torch.cat([co, r], -1)
        y = f @ m.readout
        ys.append(y)
        if collect:
            fs.append(f)
        pv = torch.where(mv[:, t, None], z[:, t], y[:, :NV])
        pp = torch.where(mp[:, t, None], q[:, t], y[:, NV:])
    return torch.stack(ys, 1), (torch.stack(fs, 1) if collect else None)


def schedule(B, T, use_v, use_p, device):
    t = torch.arange(T, device=device)
    mv = ((t % cfg.OBS_EVERY == 0) & use_v).expand(B, T).clone()
    mp = torch.full((B, T), bool(use_p), device=device)
    return mv, mp


@torch.no_grad()
def fit_md(m, d, ridge=cfg.RIDGE):
    """Modality-dropout teacher forcing (see module doc)."""
    m.fit(d)
    c = m.context(torch.as_tensor(d["item"], device=m.device), mm.true_speed(d, m.device), d["static_n"], d["xyn"])
    Y = torch.cat([d["zn"], d["qn"]], -1)
    B, T = Y.shape[:2]
    G = torch.zeros(m.D, m.D, device=m.device, dtype=torch.float64)
    H = torch.zeros(m.D, NV + NP, device=m.device, dtype=torch.float64)
    full = torch.ones(B, T, dtype=torch.bool, device=m.device)
    plans = [(full, full)] + [schedule(B, T, v, p, m.device) for v, p in SCHEDULES.values()]
    for mv, mp in plans:
        for i in range(0, B, 8):
            _, f = run_masked(m, c[i:i + 8], T, d["zn"][i:i + 8], d["qn"][i:i + 8], mv[i:i + 8], mp[i:i + 8], collect=True)
            f = f.reshape(-1, m.D).double()
            G += f.T @ f
            H += f.T @ Y[i:i + 8].reshape(-1, NV + NP).double()
    G.diagonal().add_(ridge)
    G[0, 0] -= ridge
    m.readout = torch.linalg.solve(G, H).float()


def build(hp, d, device):
    m = mm.MMCESN(device, leak=hp["leak"], gain_p=hp["gain_p"], gain_v=hp["gain_v"])
    fit_md(m, d) if hp["training"] == "MD" else m.fit(d)
    return m


# ------------------------------------------------------------------ losses with arbitrary masks
@torch.no_grad()
def masked_parts(m, d, xyn, var, mv, mp, z=None, q=None, T=E.T_MAX):
    """Like E.gen_parts with per-episode masks [B, T]: cumulative whitened loss of each modality over the
    steps where it is used. z, q: the (possibly faulty) observations, default the recorded ones."""
    B, I = len(d["keys"]), len(cfg.ITEMS)
    hyps = mm.speed_hyps(m.device)
    S = len(hyps)
    item = torch.arange(I, device=m.device).repeat_interleave(S * B)
    sp = hyps.repeat_interleave(B).repeat(I)
    xy = xyn.permute(1, 0, 2).repeat_interleave(S, 0).reshape(-1, 2)
    c = m.context(item, sp, d["static_n"].repeat(S * I, 1), xy)
    z = (d["zn"] if z is None else z)[:, :T].repeat(S * I, 1, 1)
    q = (d["qn"] if q is None else q)[:, :T].repeat(S * I, 1, 1)
    MV, MP = mv[:, :T].repeat(S * I, 1), mp[:, :T].repeat(S * I, 1)
    y = run_masked(m, c, T, z, q, MV, MP)[0]
    w = 1 / var
    ev_step = ((y[:, :, :NV] - z).square() * w[:, :NV]).mean(2)
    ep_step = ((y[:, :, NV:] - q).square() * w[:, NV:]).mean(2)
    fv, fp = MV.float(), MP.float()
    ev = (ev_step * fv).cumsum(1) / fv.cumsum(1).clamp(min=1)
    ep = (ep_step * fp).cumsum(1) / fp.cumsum(1).clamp(min=1)
    return ev, ep, (I, S, B, T), ev_step, ep_step


def window_stat(step_err, used, n_win, I, S, B):
    """Per episode and step: mean whitened error over the last n_win steps of the modality's own schedule
    (n_win observations: vision every OBS_EVERY steps), best hypothesis -> [B, T]."""
    L = n_win * (cfg.OBS_EVERY if n_win == WINDOW["v"] else 1)
    cs, cu = (step_err * used).cumsum(1), used.cumsum(1)
    shift = lambda x: torch.cat([x.new_zeros(x.shape[0], L), x[:, :-L]], 1)  # noqa: E731
    s = (cs - shift(cs)) / (cu - shift(cu)).clamp(min=1)
    return s.view(I * S, B, -1).min(0).values


def corrupt(d, fault, t_fail, info, device):
    """Faulty copies of the normalised observations from step t_fail on."""
    z, q = d["zn"].clone(), d["qn"].clone()
    g = torch.Generator(device=device).manual_seed(11)
    if fault == "camera_frozen":
        last = (t_fail - 1) // cfg.OBS_EVERY * cfg.OBS_EVERY
        z[:, t_fail:] = z[:, last:last + 1]
    elif fault == "camera_noise":
        z[:, t_fail:] = 2 * torch.rand(z[:, t_fail:].shape, generator=g, device=device) - 1
    elif fault == "joints_frozen":
        qm = torch.as_tensor(info["q_mean"], dtype=torch.float32, device=device)
        qs = torch.as_tensor(info["q_scale"], dtype=torch.float32, device=device)
        q[:, t_fail:, :7] = q[:, t_fail - 1:t_fail, :7]
        q[:, t_fail:, 7:] = (0 - qm[7:]) / qs[7:]
    elif fault == "joints_noise":
        q[:, t_fail:] = torch.randn(q[:, t_fail:].shape, generator=g, device=device)
    return z, q


# ------------------------------------------------------------------ main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    assert cfg.TEST_RGB
    sel0 = json.loads((cfg.MM_RESULTS / "selection.json").read_text())["selected"]
    rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5")
    test_rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents_interp.h5")
    for r in rows + test_rows:
        r["angles"] = r["q"][:, :7].copy()
    refs_tr, refs_te = reference_frames(rows, cfg.RGB), reference_frames(test_rows, cfg.TEST_RGB)

    # 1. models: the deployed CESN and the winner of architecture_search.py (validation-only criterion)
    from CLEAVER_MM.experiments import architecture_search as AS
    from CLEAVER_MM.experiments.real_sensors import vision_noise
    win = json.loads((cfg.MM_RESULTS / "architecture_search" / "selected.json").read_text())["selected"]
    win = {k: (float(v) if k in ("leak", "gain_p", "gain_v") else v) for k, v in win.items()}
    models = {"deployed": dict(leak=sel0["leak"], gain_p=sel0["gain_p"], gain_v=sel0["gain_v"], training="TF", noise="none",
                               inputs="full"),
              "selected": win}
    print("MODELS", models, flush=True)

    def fit_on(hp, pairs, seed=cfg.SEED):
        m, _, tv, info = AS.train_variant(hp, rows, pairs, device, seed)
        p = ScenePerception.fit(pairs)
        x = perceive(tv, refs_tr, p, info, device)
        return m, info, p, tv, x[torch.arange(len(tv["keys"])), torch.as_tensor(tv["item"], device=device)]

    def noisy_set(src, pairs, info, sq, seed):
        d, _ = stack_norm(with_joints(src, "diff1", sq, np.random.default_rng(seed)), pairs, info, device)
        return vision_noise(d, AS.EPS_VISION * min(sq / AS.SIGMA_DESIGN, 1.0), torch.Generator(device=device).manual_seed(seed))

    lays = E.layouts_of(cfg.TRAIN + cfg.VALIDATION)
    summary, fault_rows, noise_rows, mode_rows = dict(models=models), [], [], []
    for name, hp in models.items():
        # clean-validation thresholds for failure detection
        m, info, perc, tv, xt = fit_on(hp, cfg.TRAIN)
        va, _ = stack_norm(rows, cfg.VALIDATION, info, device)
        xyn_va = perceive(va, refs_tr, perc, info, device)
        var = E.residual_var(m, tv, xt, "vision+proprio")
        B, T = len(va["keys"]), E.T_MAX
        mv, mp = schedule(B, T, True, True, device)
        _, _, dims, evs, eps_ = masked_parts(m, va, xyn_va, var, mv, mp)
        I, S = dims[0], dims[1]
        thr = dict(v=1.5 * float(window_stat(evs, mv.repeat(I * S, 1).float(), WINDOW["v"], I, S, B).max()),
                   p=1.5 * float(window_stat(eps_, mp.repeat(I * S, 1).float(), WINDOW["p"], I, S, B).max()))
        print(f"[{name}] failure thresholds (clean validation x 1.5): {thr}", flush=True)
        del m

        # 2a. detector by layout CV (noise-trained models: every held-out episode at every design level)
        levels = [0.0, 1e-4, 3e-4, 1e-3] if hp["noise"] == "range" else [0.0]
        collected = {}
        for fi, held in enumerate(E.folds(lays)):
            rest = E.pairs_of([l for l in lays if l not in held])
            m, inf, pf, tvf, xft = fit_on(hp, rest, 20 + fi)
            vr = {mode: E.residual_var(m, tvf, xft, mode) for mode in mm.MODES}
            for li, sq in enumerate(levels):
                vaf = noisy_set(rows, E.pairs_of(held), inf, sq, 40 + 10 * fi + li)
                xv = perceive(vaf, refs_tr, pf, inf, device)
                for mode in mm.MODES:
                    parts = E.gen_parts(m, vaf, xv, mode, var=vr[mode])
                    for w in (E.W_VISION if mode == "vision+proprio" else [0.5]):
                        cls, sc = E.gen_score(E.combine(parts, w))
                        c = collected.setdefault((mode, w), dict(cls=[], sc=[], true=[], contact=[], pain=[]))
                        for k_, v in (("cls", cls), ("sc", sc), ("true", vaf["item"] * 2 + vaf["speed"]),
                                      ("contact", vaf["contact"]), ("pain", vaf["label"])):
                            c[k_].append(v)
            del m
        det = {}
        for mode in mm.MODES:
            step = cfg.OBS_EVERY if mode == "vision" else 1
            cand = []
            for (md, w), c in collected.items():
                if md != mode:
                    continue
                cls, true = np.concatenate(c["cls"]), np.concatenate(c["true"])
                early = 100 * np.mean([(cls[:, n - 1] == true).mean() for n in (2, 3, 5, 10, 15, 20)])
                for r in E.detector(np.concatenate(c["sc"]), np.concatenate(c["contact"]), np.concatenate(c["pain"]), TAUS, KS, step):
                    cand.append(dict(r, w_v=w, early=early))
            ok = [r for r in cand if r["false_alarm"] == 0] or cand
            b = max(ok, key=lambda r: (-r["false_alarm"], r["detect_in_time"], r["median_lead"] or 0, r["early"]))
            det[mode] = dict(tau=b["tau"], k=b["k"], w_v=b["w_v"], cv_detect=b["detect_in_time"], cv_false_alarm=b["false_alarm"],
                             cv_early_acc=b["early"])
            print(f"[{name}] CV {mode:15s} {det[mode]}", flush=True)

        # 2b. test
        pairs = cfg.TRAIN + cfg.VALIDATION
        m, infF, pF, tvF, xFt = fit_on(hp, pairs, 99)
        var = {mode: E.residual_var(m, tvF, xFt, mode) for mode in mm.MODES}
        pairs_te = sorted({r["pair"] for r in test_rows})
        te, _ = stack_norm(test_rows, pairs_te, infF, device)
        xte = perceive(te, refs_te, pF, infF, device)
        true = te["item"] * 2 + te["speed"]
        for mode in mm.MODES:
            cls, sc = E.gen_score(E.combine(E.gen_parts(m, te, xte, mode, var=var[mode]), det[mode]["w_v"]))
            st, fa, al = stop_metrics(sc, te, det[mode]["tau"], det[mode]["k"], cfg.OBS_EVERY if mode == "vision" else 1)
            mode_rows.append(dict(model=name, mode=mode, stopped=st, false_alarms=fa, alarm_fast=al,
                                  **{f"acc{n}": 100 * float((cls[:, n - 1] == true).mean()) for n in (5, 10, 20, 45)}))
            print(f"[{name}] TEST {mode:15s} stopped {st:5.1f}% FA {fa:5.1f}% alarm {al} acc5/10/20 "
                  f"{mode_rows[-1]['acc5']:.0f}/{mode_rows[-1]['acc10']:.0f}/{mode_rows[-1]['acc20']:.0f}", flush=True)

        # shared state, true hypothesis
        item = torch.as_tensor(te["item"], device=device)
        c = m.context(item, mm.true_speed(te, device), te["static_n"], xte[torch.arange(len(item)), item])
        B, TT = te["zn"].shape[:2]
        runs = {}
        for cond, (v, p) in dict(both=(True, True), vision=(True, False), proprio=(False, True), none=(False, False)).items():
            mv, mp = schedule(B, TT, v, p, device)
            y = run_masked(m, c, TT, te["zn"], te["qn"], mv, mp, collect=True)
            runs[cond] = y
        shared = {}
        for cond, (y, f) in runs.items():
            s, e = 0, 30
            shared[cond] = dict(vision=float((y[:, s:e, :NV] - te["zn"][:, s:e]).square().mean().sqrt()),
                                proprio=float((y[:, s:e, NV:] - te["qn"][:, s:e]).square().mean().sqrt()))
        rb, rn = runs["both"][1][:, :30], runs["none"][1][:, :30]
        gap = (rn - rb).square().sum()
        for cond in ("vision", "proprio"):
            shared[cond]["recovered_state"] = float(1 - (runs[cond][1][:, :30] - rb).square().sum() / gap)
        summary.setdefault("shared", {})[name] = shared
        summary.setdefault("detector", {})[name] = det
        print(f"[{name}] SHARED {shared}", flush=True)

        # joint encoder noise
        for sq in (1e-4, 3e-4, 1e-3):
            ten = noisy_set(test_rows, pairs_te, infF, sq, 7)
            cls, sc = E.gen_score(E.combine(E.gen_parts(m, ten, xte, "vision+proprio", var=var["vision+proprio"]),
                                            det["vision+proprio"]["w_v"]))
            st, fa, _ = stop_metrics(sc, ten, det["vision+proprio"]["tau"], det["vision+proprio"]["k"], 1)
            noise_rows.append(dict(model=name, sigma_q=sq, stopped=st, false_alarms=fa))
            print(f"[{name}] NOISE sigma_q {sq}: stopped {st:5.1f}% FA {fa:5.1f}%", flush=True)

        # 3. sensor failures (vision + proprioception detector)
        B = len(te["keys"])
        T = E.T_MAX
        dv = det["vision+proprio"]
        for fault in FAULTS:
            z, q = corrupt(te, fault, T_FAIL, infF, device)
            mod = "v" if fault.startswith("camera") else "p"
            mv0, mp0 = schedule(B, T, True, True, device)
            # naive run, also gives the detection statistic
            ev, ep, dims, evs, eps_ = masked_parts(m, te, xte, var["vision+proprio"], mv0, mp0, z, q)
            I, S = dims[0], dims[1]
            stat_ = window_stat(evs if mod == "v" else eps_, (mv0 if mod == "v" else mp0).repeat(I * S, 1).float(),
                                WINDOW[mod], I, S, B)
            trig = stat_ > thr[mod]
            t_det = torch.where(trig.any(1), trig.float().argmax(1), torch.full((B,), T, device=device))
            for policy in POLICIES:
                if policy == "naive":
                    parts = (ev, ep, dims)
                else:
                    t_sw = torch.full((B,), T_FAIL, device=device) if policy == "oracle" else t_det
                    off = torch.arange(T, device=device)[None] >= t_sw[:, None]
                    mv, mp = (mv0 & ~off, mp0) if mod == "v" else (mv0, mp0 & ~off)
                    parts = masked_parts(m, te, xte, var["vision+proprio"], mv, mp, z, q)[:3]
                cls, sc = E.gen_score(E.combine(parts, dv["w_v"]))
                st, fa, al = stop_metrics(sc, te, dv["tau"], dv["k"], 1)
                row = dict(model=name, fault=fault, t_fail=T_FAIL, policy=policy, stopped=st, false_alarms=fa, alarm_fast=al,
                           acc20=100 * float((cls[:, 19] == true).mean()))
                if policy == "detected":
                    row.update(detected_pct=100 * float((t_det < T).float().mean()),
                               detection_delay_median=float((t_det[t_det < T] - T_FAIL).float().median()) if (t_det < T).any() else None,
                               triggered_before_fault_pct=100 * float((t_det < T_FAIL).float().mean()))
                fault_rows.append(row)
                print(f"[{name}] FAULT {fault:14s} {policy:9s} stopped {st:5.1f}% FA {fa:5.1f}% acc20 {row['acc20']:5.1f}"
                      + (f" | detected {row['detected_pct']:.0f}% delay {row['detection_delay_median']}" if policy == "detected" else ""),
                      flush=True)
        del m
        csv_write(OUT / "modes.csv", mode_rows)
        csv_write(OUT / "noise.csv", noise_rows)
        csv_write(OUT / "faults.csv", fault_rows)
        (OUT / "summary.json").write_text(json.dumps(dict(summary, thresholds_note="1.5 x max on clean validation"), indent=2))

    # 4. CNMP under the same failures (seed 42, its selected configuration and detector)
    try:
        from CLEAVER_MM.experiments import baseline_cnp as BC
        cs = json.loads((cfg.MM_RESULTS / "baseline_cnp" / "summary.json").read_text())
        hp, dv = cs["selected"], cs["detector"]["vision+proprio"]
        pairs = cfg.TRAIN + cfg.VALIDATION
        trF, infF = stack_norm(rows, pairs, None, device)
        model = BC.train(trF, hp["width"], hp["iters"], device, cfg.SEED)
        pF = ScenePerception.fit(pairs)
        te, _ = stack_norm(test_rows, sorted({r["pair"] for r in test_rows}), infF, device)
        xte = perceive(te, refs_te, pF, infF, device)
        true = te["item"] * 2 + te["speed"]
        B, T = len(te["keys"]), E.T_MAX
        for fault in FAULTS:
            z, q = corrupt(te, fault, T_FAIL, infF, device)
            mod = "v" if fault.startswith("camera") else "p"
            for policy in ("naive", "oracle"):
                d2 = dict(te, zn=z, qn=q)
                orig = BC.masks

                def masks_fault(n, TT, mode_v, mode_p, cut, dev, _p=policy, _m=mod):
                    mv, mp = orig(n, TT, mode_v, mode_p, cut, dev)
                    if _p == "oracle":
                        off = (torch.arange(TT, device=dev)[None] >= T_FAIL).float()
                        if _m == "v":
                            mv = mv * (1 - off)
                        else:
                            mp = mp * (1 - off)
                    return mv, mp
                BC.masks = masks_fault
                try:
                    cls, sc = E.gen_score(E.combine(BC.cnp_parts(model, d2, xte, "vision+proprio"), dv["w_v"]))
                finally:
                    BC.masks = orig
                st, fa, al = stop_metrics(sc, te, dv["tau"], dv["k"], 1)
                fault_rows.append(dict(model="CNMP", fault=fault, t_fail=T_FAIL, policy=policy, stopped=st, false_alarms=fa,
                                       alarm_fast=al, acc20=100 * float((cls[:, 19] == true).mean())))
                print(f"[CNMP] FAULT {fault:14s} {policy:9s} stopped {st:5.1f}% FA {fa:5.1f}%", flush=True)
        csv_write(OUT / "faults.csv", fault_rows)
    except Exception as exc:  # the CESN results above are already saved
        print("CNMP part failed:", repr(exc), flush=True)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
