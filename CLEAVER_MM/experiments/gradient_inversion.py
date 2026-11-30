"""PRIVATE TEST (not in the paper unless it beats enumeration): online gradient inversion of the speed.

inversion_optimizers.py restarts every optimiser from scratch at each decision. On a robot the speed can
instead be TRACKED: one CESN run per object hypothesis whose speed context is updated at every step by a
recursive Gauss-Newton step (recursive prediction-error method, Ljung), the gradient coming from the
forward sensitivity psi_t = dr_t/ds propagated with the state (one extra product with W per step; with a
single parameter forward mode is cheap, no backpropagation through time).

    u_t   = c(s) Win + b + r_{t-1} W + p^v_{t-1} Wv + p^p_{t-1} Wp
    r_t   = (1-a) r_{t-1} + a tanh(u_t)
    psi_t = (1-a) psi_{t-1} + a (1 - tanh^2 u_t) (Win_s + psi_{t-1} W + dp^v Wv + dp^p Wp)
    y_t   = f_t Wout,  J_t = dy_t/ds = Wout_s + psi_t Wout_r
    fed-back predictions carry their sensitivity (dp = J), observations carry none.
    S_t = S_{t-1} + sum_k w_k J_k^2,   s_t = clip(s_{t-1} + sum_k w_k J_k e_k / S_t),   e = obs - y
    w_k = the whitened weights of the deployed prefix loss (vision fusion weight w_v, 1/residual variance).

Methods, all online on steps 1..N (vision + proprioception, loss of the deployed detector):
  grid25     deployed enumeration, 3 objects x 25 speeds, incremental (75 runs)
  grid101    finer grid (303 runs): does the grid resolution matter at all?
  rpem       recursive Gauss-Newton tracking, 3 runs (+ sensitivities); prior precision S0 chosen on
             validation
  gn_rerun   reference: at every step one exact Gauss-Newton step on the whole prefix from the previous
             estimate (re-runs the prefix: O(n) per step)
Object = argmin of the (accumulated) loss over the three objects. Metrics per n: target accuracy, speed MAE
(cm/s), pain accuracy, cost (reservoir state updates per step, ms per step for a batch of episodes).
Validation: CESN fitted on train; test: on train+validation. Nothing is selected on test.

    CLEAVER_MM_TASK=speed python -m CLEAVER_MM.experiments.gradient_inversion
"""
import json
import time

import numpy as np
import torch

from CLEAVER_MM import config as cfg
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.cesn.model import csv_write
from CLEAVER_MM.experiments import early_decision_cv as E
from CLEAVER_MM.experiments.three_selection import perceived
from CLEAVER_MM.perception_three import ScenePerception

OUT = cfg.MM_RESULTS / "gradient_inversion"
MODE = "vision+proprio"
N = 60
NS = (3, 5, 10, 15, 20, 30, 45, 60)
S0_GRID = (0.1, 1.0, 10.0, 100.0)
NV, NP = mm.NV, mm.NP
I_SPEED = len(cfg.ITEMS)          # speed row in the context / Win
F_SPEED = 1 + len(cfg.ITEMS)      # speed row in the readout features [1, onehot, speed, xy, r]


def weights(var, w_v, n):
    """Per-step, per-dimension weights equivalent to the batch prefix loss (times n)."""
    wv = cfg.OBS_EVERY * w_v / NV / var[:n, :NV]
    wp = (1 - w_v) / NP / var[:n, NV:]
    return wv, wp


@torch.no_grad()
def track(m, d, xyn_obj, var, w_v, n, s_init, S0, update=True):
    """Runs the 3 object hypotheses per episode for n steps with speed s (normalised), updated online if
    update. Returns per-step estimates s [n, B, I], accumulated loss L [n, B, I] and, for the fixed-s mode,
    the Gauss-Newton sums g, h [B, I]."""
    B, I, dev = len(d["keys"]), len(cfg.ITEMS), m.device
    ep = torch.arange(B, device=dev).repeat_interleave(I)
    item = torch.arange(I, device=dev).repeat(B)
    xy, static = xyn_obj[ep, item], d["static_n"][ep]
    s = s_init.reshape(-1).clone()
    S = torch.full_like(s, S0)
    BI = len(s)
    r, psi = torch.zeros(BI, m.n, device=dev), torch.zeros(BI, m.n, device=dev)
    pv, pp = torch.zeros(BI, NV, device=dev), torch.zeros(BI, NP, device=dev)
    dpv, dpp = torch.zeros_like(pv), torch.zeros_like(pp)
    Ro = m.readout
    Rr, rs = Ro[1 + m.C + 2:], Ro[F_SPEED]
    win_s = m.Win[I_SPEED]
    wv_all, wp_all = weights(var, w_v, n)
    zo, qo = d["zn"][ep, :n], d["qn"][ep, :n]
    L = torch.zeros(BI, device=dev)
    g, h = torch.zeros(BI, device=dev), torch.zeros(BI, device=dev)
    hist_s, hist_L = [], []
    for t in range(n):
        c = m.context(item, s, static, xy)
        u = c @ m.Win + m.bias + r @ m.W + pv @ m.Wv + pp @ m.Wp
        du = win_s + psi @ m.W + dpv @ m.Wv + dpp @ m.Wp
        th = torch.tanh(u)
        r = (1 - m.leak) * r + m.leak * th
        psi = (1 - m.leak) * psi + m.leak * (1 - th * th) * du
        co = torch.cat([torch.ones(BI, 1, device=dev), m._ctx_out(c)], -1)
        y = torch.cat([co, r], -1) @ Ro
        J = rs + psi @ Rr
        seen_v = t % cfg.OBS_EVERY == 0
        ep_ = qo[:, t] - y[:, NV:]
        gt = (wp_all[t] * J[:, NV:] * ep_).sum(1)
        ht = (wp_all[t] * J[:, NV:].square()).sum(1)
        lt = (wp_all[t] * ep_.square()).sum(1)
        if seen_v:
            ev = zo[:, t] - y[:, :NV]
            gt = gt + (wv_all[t] * J[:, :NV] * ev).sum(1)
            ht = ht + (wv_all[t] * J[:, :NV].square()).sum(1)
            lt = lt + (wv_all[t] * ev.square()).sum(1)
        L = L + lt
        g, h = g + gt, h + ht
        if update:
            S = S + ht
            s = (s + gt / S).clamp(-1, 1)
        pv, dpv = (zo[:, t], torch.zeros_like(dpv)) if seen_v else (y[:, :NV], J[:, :NV])
        pp, dpp = qo[:, t], torch.zeros_like(dpp)
        hist_s.append(s.view(B, I).clone())
        hist_L.append(L.view(B, I).clone())
    return torch.stack(hist_s), torch.stack(hist_L), g.view(B, I), h.view(B, I)


@torch.no_grad()
def grid_online(m, d, xyn_obj, var, w_v, n, K):
    """Incremental enumeration with K speeds: estimates [n, B, I] (best speed per object), losses [n, B, I]."""
    B, I, dev = len(d["keys"]), len(cfg.ITEMS), m.device
    hyps = torch.linspace(-1, 1, K, device=dev)
    est, Ls = [], []
    for i in range(I):  # one object at a time (memory)
        item = torch.full((K * B,), i, device=dev)
        sp = hyps.repeat_interleave(B)
        c = m.context(item, sp, d["static_n"].repeat(K, 1), xyn_obj[:, i].repeat(K, 1))
        zo, qo = d["zn"][:, :n].repeat(K, 1, 1), d["qn"][:, :n].repeat(K, 1, 1)
        y = m.run(c, n, zo, qo, cfg.OBS_EVERY, 1)
        wv, wp = weights(var, w_v, n)
        t = torch.arange(n, device=dev)
        seen = (t % cfg.OBS_EVERY == 0).float()
        lt = ((y[:, :, NV:] - qo).square() * wp).sum(2) + ((y[:, :, :NV] - zo).square() * wv).sum(2) * seen
        L = lt.cumsum(1).view(K, B, n)              # [K, B, n]
        best = L.argmin(0)                         # [B, n]
        est.append(hyps[best].T)                   # [n, B]
        Ls.append(L.min(0).values.T)
    return torch.stack(est, -1), torch.stack(Ls, -1)


def gn_rerun(m, d, xyn_obj, var, w_v, n_max):
    """At each n: one exact Gauss-Newton step on the prefix 1..n from the previous estimate."""
    B, I, dev = len(d["keys"]), len(cfg.ITEMS), m.device
    s = torch.zeros(B, I, device=dev)
    est, Ls = [], []
    for n in range(1, n_max + 1):
        _, Lh, g, h = track(m, d, xyn_obj, var, w_v, n, s, 0.0, update=False)
        s = (s + g / h.clamp(min=1e-8)).clamp(-1, 1)
        _, Lh, _, _ = track(m, d, xyn_obj, var, w_v, n, s, 0.0, update=False)
        est.append(s.clone())
        Ls.append(Lh[-1])
    return torch.stack(est), torch.stack(Ls)


def to_cms(s):
    lo, hi = cfg.SPEED_RANGE
    return (np.asarray(s) + 1) / 2 * (hi - lo) + lo


def metrics(name, split, d, est, Ls, sec, updates_per_step, extra=None):
    """est, Ls [n, B, I] -> rows per n in NS."""
    rows = []
    est, Ls = est.cpu().numpy(), Ls.cpu().numpy()
    for n in NS:
        if n > len(est):
            continue
        item = Ls[n - 1].argmin(1)
        v = to_cms(est[n - 1][np.arange(len(item)), item])
        v_true_obj = to_cms(est[n - 1][np.arange(len(item)), d["item"]])
        cls = (v >= cfg.PAIN_SPEED).astype(int)
        pain = np.array([cfg.pain_rule(int(i), int(c)) for i, c in zip(item, cls)])
        brick = d["item"] == 1
        rows.append(dict(split=split, method=name, n=n, **(extra or {}),
                         target_acc=100 * float((item == d["item"]).mean()),
                         speed_mae_cms=float(np.abs(v_true_obj - d["speed_v"]).mean()),
                         speed_mae_brick_cms=float(np.abs(v_true_obj - d["speed_v"])[brick].mean()),
                         pain_acc=100 * float((pain == d["label"]).mean()),
                         ms_per_step=1000 * sec / len(est), updates_per_step_per_episode=updates_per_step))
    return rows


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def run_split(split, rows, device, det, S0_sel=None):
    if split == "validation":
        tr, te = mm.split(rows, ["train"]), mm.split(rows, ["validation"])
        perc, path = ScenePerception.fit(cfg.TRAIN), cfg.RGB
    else:
        tr = mm.split(rows, ["train", "validation"])
        te = mm.stack(mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents_interp.h5"))
        perc, path = ScenePerception.fit(cfg.TRAIN + cfg.VALIDATION), cfg.TEST_RGB
    info = mm.normalize(tr, [tr, te], device)
    sel = json.loads((cfg.MM_RESULTS / "selection.json").read_text())["selected"]
    m = mm.MMCESN(device, leak=sel["leak"], gain_p=sel["gain_p"], gain_v=sel["gain_v"])
    m.fit(tr)
    _, xt = perceived(tr, perc, info, device)
    _, xe = perceived(te, perc, info, device, path)
    true_xy = xt[torch.arange(len(tr["keys"])), torch.as_tensor(tr["item"], device=device)]
    var = E.residual_var(m, tr, true_xy, MODE).detach()
    w_v = det["per_mode"][MODE]["w_v"]
    B, I = len(te["keys"]), len(cfg.ITEMS)
    out = []
    for K in (25, 101):
        (est, Ls), sec = timed(lambda: grid_online(m, te, xe, var, w_v, N, K))
        out += metrics(f"grid{K}", split, te, est, Ls, sec, I * K)
    zero = torch.zeros(B, I, device=device)
    for S0 in (S0_GRID if S0_sel is None else (S0_sel,)):
        (res, sec) = timed(lambda: track(m, te, xe, var, w_v, N, zero, S0))
        out += metrics("rpem", split, te, res[0], res[1], sec, 2 * I, dict(S0=S0))
    (est, Ls), sec = timed(lambda: gn_rerun(m, te, xe, var, w_v, N))
    out += metrics("gn_rerun", split, te, est, Ls, sec, 2 * 2 * I * (N + 1) / 2)
    for r in out:
        print(f"[{split}] {r['method']:9s} S0={r.get('S0', '-')!s:5s} n={r['n']:3d} target {r['target_acc']:5.1f}% "
              f"speed MAE {r['speed_mae_cms']:.2f} (brick {r['speed_mae_brick_cms']:.2f}) cm/s pain {r['pain_acc']:5.1f}% "
              f"| {r['updates_per_step_per_episode']:.0f} updates/step, {r['ms_per_step']:.2f} ms/step", flush=True)
    return out


def main():
    assert cfg.CONTINUOUS_SPEED, "run with CLEAVER_MM_TASK=speed"
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    det = json.loads((cfg.MM_RESULTS / "early_decision" / "detector_selected.json").read_text())
    rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5")
    val = run_split("validation", rows, device, det)
    # S0 on validation: lowest mean speed MAE over NS (ties: target accuracy)
    cand = {}
    for r in val:
        if r["method"] == "rpem":
            cand.setdefault(r["S0"], []).append((r["speed_mae_cms"], -r["target_acc"]))
    S0 = min(cand, key=lambda k: tuple(np.mean(cand[k], 0)))
    print("selected S0 (validation):", S0, flush=True)
    test = run_split("test", rows, device, det, S0)
    csv_write(OUT / "results.csv", val + test)
    (OUT / "selected.json").write_text(json.dumps(dict(S0=S0, criterion="validation: mean speed MAE over n in NS"), indent=2))
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
