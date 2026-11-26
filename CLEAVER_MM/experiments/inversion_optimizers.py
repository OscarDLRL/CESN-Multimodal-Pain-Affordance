"""How should the CESN context be inverted? Optimisers compared with each other and with simpler methods.

Task: CLEAVER_MM_TASK=speed (continuous approach speed). Loss = whitened prefix loss of the frozen
detector configuration (vision + proprioception, fusion weight from detector_selected.json).

Experiment A, speed only (1 continuous parameter per object, 3 objects):
  grid25      the deployed inversion: 25 speeds per object
  grid5       coarse grid
  random25    25 uniform random speeds per object (same budget as grid25)
  golden      golden-section search per object (derivative-free, bounded, 14 iterations)
  lbfgs       L-BFGS through the CESN, 3 restarts, speed bounded by tanh
  adam        Adam through the CESN, 60 steps from the centre
Experiment B, speed + correction of the target XY (3 parameters per object, XY within +-XY_BOX around
the perceived position): grid 9x5x5, random 225, lbfgs (3 restarts), adam (100 steps).
Simple methods without inversion: nearest training prefix (speed of the neighbour; target = object
closest to the neighbour's target) and ridge regression of the speed on the proprioceptive prefix.

Metrics per prefix length n: target correct, speed MAE (cm/s), pain correct, (B) XY error of the
target vs the perception error, CESN sequence evaluations per decision, wall time per episode.
Reported on validation (CESN fitted on train) and on test (fitted on train+validation). No method is
selected on test.

    CLEAVER_MM_TASK=speed python -m CLEAVER_MM.experiments.inversion_optimizers
"""
import json
import math
import time

import numpy as np
import torch

from CLEAVER_MM import config as cfg
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.cesn.model import csv_write
from CLEAVER_MM.experiments import early_decision_cv as E
from CLEAVER_MM.experiments.three_selection import perceived
from CLEAVER_MM.perception_three import ScenePerception

OUT = cfg.MM_RESULTS / "inversion_optimizers"
NS = (5, 10, 20, 45)
NS_B = (20, 45)
XY_BOX = 0.025  # m
MODE = "vision+proprio"
CHUNK = 3072
NV, NP = mm.NV, mm.NP


class Problem:
    """Differentiable whitened prefix loss of hypotheses (episode, object, speed, XY offset)."""

    def __init__(self, m, d, xyn_objects, var, w_v, info):
        self.m, self.d, self.xyn, self.var, self.w_v = m, d, xyn_objects, var, w_v
        span = torch.as_tensor(info["hi"] - info["lo"], dtype=torch.float32, device=m.device)
        self.m_to_n = 2 / span  # metres -> normalised XY units
        self.evals = 0

    def loss(self, ep, item, speed, dxy, n):
        """ep, item [N] long; speed [N] in [-1, 1]; dxy [N, 2] metres -> [N] loss (differentiable)."""
        out = []
        for i in range(0, len(ep), CHUNK):
            sl = slice(i, i + CHUNK)
            e, it = ep[sl], item[sl]
            xy = self.xyn[e, it] + dxy[sl] * self.m_to_n
            c = self.m.context(it, speed[sl], self.d["static_n"][e], xy)
            zo, qo = self.d["zn"][e, :n], self.d["qn"][e, :n]
            y = self.m.run(c, n, zo, qo, cfg.OBS_EVERY, 1)
            t = torch.arange(n, device=y.device)
            seen = (t % cfg.OBS_EVERY == 0).float()
            w = 1 / self.var[:n]
            lv = (((y[:, :, :NV] - zo).square() * w[:, :NV]).mean(2) * seen).sum(1) / seen.sum()
            lp = ((y[:, :, NV:] - qo).square() * w[:, NV:]).mean(2).mean(1)
            out.append(self.w_v * lv + (1 - self.w_v) * lp)
        self.evals += len(ep)
        return torch.cat(out)


def pick(prob, ep, item, speed, dxy, loss, B):
    """Best hypothesis per episode -> (object, speed in cm/s, dxy in m)."""
    best = torch.full((B,), float("inf"), device=loss.device)
    arg = torch.zeros(B, dtype=torch.long, device=loss.device)
    for b in range(B):
        mk = ep == b
        j = torch.nonzero(mk).squeeze(1)
        k = j[loss[j].argmin()]
        best[b], arg[b] = loss[k], k
    v = (speed[arg].detach().cpu().numpy() + 1) / 2 * (cfg.SPEED_RANGE[1] - cfg.SPEED_RANGE[0]) + cfg.SPEED_RANGE[0]
    return item[arg].cpu().numpy(), v, dxy[arg].detach().cpu().numpy()


def hyps(B, I, values):
    """All (episode, object, value) combinations; values [K, P] -> ep, item [N], vals [N, P]."""
    K = len(values)
    ep = torch.arange(B).repeat_interleave(I * K)
    item = torch.arange(I).repeat_interleave(K).repeat(B)
    return ep, item, values.repeat(B * I, 1)


@torch.no_grad()
def enumerate_values(prob, n, values, joint):
    B, I, dev = len(prob.d["keys"]), len(cfg.ITEMS), prob.m.device
    ep, item, vals = hyps(B, I, values)
    ep, item, vals = ep.to(dev), item.to(dev), vals.to(dev)
    dxy = vals[:, 1:3] if joint else torch.zeros(len(ep), 2, device=dev)
    L = prob.loss(ep, item, vals[:, 0], dxy, n)
    return pick(prob, ep, item, vals[:, 0], dxy, L, B)


@torch.no_grad()
def golden(prob, n, iters=14):
    B, I, dev = len(prob.d["keys"]), len(cfg.ITEMS), prob.m.device
    ep = torch.arange(B, device=dev).repeat_interleave(I)
    item = torch.arange(I, device=dev).repeat(B)
    z = torch.zeros(len(ep), 2, device=dev)
    g = (math.sqrt(5) - 1) / 2
    a, b = torch.full((len(ep),), -1.0, device=dev), torch.full((len(ep),), 1.0, device=dev)
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = prob.loss(ep, item, c, z, n), prob.loss(ep, item, d, z, n)
    for _ in range(iters):
        left = fc < fd
        b = torch.where(left, d, b)
        a = torch.where(left, a, c)
        c2, d2 = b - g * (b - a), a + g * (b - a)
        x = torch.where(left, c2, d2)
        fx = prob.loss(ep, item, x, z, n)
        c, d = torch.where(left, c2, d), torch.where(left, c, d2)
        fc, fd = torch.where(left, fx, fd), torch.where(left, fc, fx)
    s = torch.where(fc < fd, c, d)
    return pick(prob, ep, item, s, z, torch.minimum(fc, fd), B)


def gradient(prob, n, joint, method, restarts=(-0.5, 0.0, 0.5), steps=60):
    """Bounded parameters: speed = tanh(a), dxy = XY_BOX * tanh(b)."""
    B, I, dev = len(prob.d["keys"]), len(cfg.ITEMS), prob.m.device
    starts = restarts if method == "lbfgs" else (0.0,)
    R = len(starts)
    ep = torch.arange(B, device=dev).repeat_interleave(I * R)
    item = torch.arange(I, device=dev).repeat_interleave(R).repeat(B)
    a0 = torch.tensor(starts, device=dev).repeat(B * I)
    raw = torch.cat([torch.atanh(a0.clamp(-0.99, 0.99))[:, None], torch.zeros(len(ep), 2, device=dev)], 1)
    raw = raw.requires_grad_(True)

    def params():
        sp = torch.tanh(raw[:, 0])
        dxy = XY_BOX * torch.tanh(raw[:, 1:]) if joint else torch.zeros(len(ep), 2, device=dev)
        return sp, dxy

    if method == "lbfgs":
        opt = torch.optim.LBFGS([raw], lr=1.0, max_iter=20, history_size=10, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            sp, dxy = params()
            loss = prob.loss(ep, item, sp, dxy, n).sum()
            loss.backward()
            return loss
        opt.step(closure)
    else:
        opt = torch.optim.Adam([raw], lr=0.1)
        for _ in range(steps):
            opt.zero_grad()
            sp, dxy = params()
            prob.loss(ep, item, sp, dxy, n).sum().backward()
            opt.step()
    with torch.no_grad():
        sp, dxy = params()
        L = prob.loss(ep, item, sp, dxy, n)
    return pick(prob, ep, item, sp, dxy, L, B)


def simple_methods(tr, te, xy_te, n):
    """Nearest training prefix and ridge regression of the speed on the proprioceptive prefix."""
    qa = tr["qn"][:, :n].reshape(len(tr["keys"]), -1)
    qb = te["qn"][:, :n].reshape(len(te["keys"]), -1)
    j = torch.cdist(qb, qa).argmin(1).cpu().numpy()
    nn_item = np.linalg.norm(xy_te - tr["xy"][j][:, None], axis=2).argmin(1)
    X = torch.cat([qa, torch.ones(len(qa), 1, device=qa.device)], 1).double()
    w = torch.linalg.solve(X.T @ X + 1.0 * torch.eye(X.shape[1], device=X.device, dtype=X.dtype),
                           X.T @ torch.as_tensor(tr["speed_v"], device=X.device, dtype=X.dtype))
    ridge_v = (torch.cat([qb, torch.ones(len(qb), 1, device=qb.device)], 1).double() @ w).cpu().numpy()
    return {"nearest (no inversion)": (nn_item, tr["speed_v"][j]), "ridge speed (no inversion)": (None, ridge_v)}


def score(name, exp, n, split, d, item, v, dxy, xy_true_err, sec, evals):
    row = dict(split=split, experiment=exp, method=name, n=n, speed_mae_cms=float(np.abs(v - d["speed_v"]).mean()),
               seconds_per_episode=sec / len(d["keys"]), cesn_evals_per_episode=evals / len(d["keys"]))
    cls = (np.asarray(v) >= cfg.PAIN_SPEED).astype(int)
    if item is not None:
        row["target_acc"] = 100 * float((item == d["item"]).mean())
        pain = np.array([cfg.pain_rule(i, c) for i, c in zip(item, cls)])
        row["pain_acc"] = 100 * float((pain == d["label"]).mean())
    else:  # speed only: pain assuming the true object
        row["pain_acc_true_object"] = 100 * float((np.array([cfg.pain_rule(i, c) for i, c in zip(d["item"], cls)]) == d["label"]).mean())
    if dxy is not None and xy_true_err is not None:
        row.update(xy_err_mm=xy_true_err(item, dxy))
    return row


def run_split(split, rows, device, det):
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
    xy_te, xe = perceived(te, perc, info, device, path)
    true_xy = xt[torch.arange(len(tr["keys"])), torch.as_tensor(tr["item"], device=device)]
    var = E.residual_var(m, tr, true_xy, MODE).detach()
    prob = Problem(m, te, xe, var, det["per_mode"][MODE]["w_v"], info)
    B = len(te["keys"])
    true_target_xy = te["objects_xy"][np.arange(B), te["item"]]
    perc_err = float(np.linalg.norm(xy_te[np.arange(B), te["item"]] - true_target_xy, axis=1).mean() * 1000)

    def xy_err(item, dxy):
        est = xy_te[np.arange(B), item] + dxy
        ok = item == te["item"]
        return float(np.linalg.norm(est[ok] - true_target_xy[ok], axis=1).mean() * 1000) if ok.any() else float("nan")

    dev = device
    g25 = torch.linspace(-1, 1, 25, device=dev)[:, None]
    g5 = torch.linspace(-1, 1, 5, device=dev)[:, None]
    gen = torch.Generator(device="cpu").manual_seed(cfg.SEED)
    r25 = (torch.rand(25, 1, generator=gen) * 2 - 1).to(dev)
    gs, gx = torch.linspace(-1, 1, 9, device=dev), torch.linspace(-XY_BOX, XY_BOX, 5, device=dev)
    g225 = torch.stack(torch.meshgrid(gs, gx, gx, indexing="ij"), -1).reshape(-1, 3)
    r225 = torch.cat([torch.rand(225, 1, generator=gen) * 2 - 1, (torch.rand(225, 2, generator=gen) * 2 - 1) * XY_BOX], 1).to(dev)
    methods_a = {
        "grid25": lambda n: enumerate_values(prob, n, g25, False),
        "grid5": lambda n: enumerate_values(prob, n, g5, False),
        "random25": lambda n: enumerate_values(prob, n, r25, False),
        "golden": lambda n: golden(prob, n),
        "lbfgs": lambda n: gradient(prob, n, False, "lbfgs"),
        "adam": lambda n: gradient(prob, n, False, "adam"),
    }
    methods_b = {
        "grid9x5x5": lambda n: enumerate_values(prob, n, g225, True),
        "random225": lambda n: enumerate_values(prob, n, r225, True),
        "lbfgs": lambda n: gradient(prob, n, True, "lbfgs"),
        "adam": lambda n: gradient(prob, n, True, "adam", steps=100),
    }
    out = []
    for exp, methods, ns in (("A speed", methods_a, NS), ("B speed+XY", methods_b, NS_B)):
        for n in ns:
            for name, fn in methods.items():
                prob.evals = 0
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                item, v, dxy = fn(n)
                torch.cuda.synchronize()
                sec = time.perf_counter() - t0
                out.append(score(name, exp, n, split, te, item, v, dxy if exp.startswith("B") else None,
                                 xy_err if exp.startswith("B") else None, sec, prob.evals))
                r = out[-1]
                print(f"[{split}] {exp:10s} n={n:3d} {name:10s} target {r.get('target_acc', float('nan')):5.1f}% "
                      f"speed MAE {r['speed_mae_cms']:.2f} cm/s pain {r.get('pain_acc', float('nan')):5.1f}% "
                      + (f"XY err {r['xy_err_mm']:.1f} mm (perception {perc_err:.1f}) " if exp.startswith("B") else "")
                      + f"| {r['cesn_evals_per_episode']:.0f} evals, {1000 * r['seconds_per_episode']:.1f} ms/episode", flush=True)
    for n in NS:
        t0 = time.perf_counter()
        res = simple_methods(tr, te, xy_te, n)
        sec = time.perf_counter() - t0
        for name, (item, v) in res.items():
            out.append(score(name, "simple", n, split, te, item, np.asarray(v, float), None, None, sec / 2, 0))
            r = out[-1]
            print(f"[{split}] simple     n={n:3d} {name:26s} target {r.get('target_acc', float('nan')):5.1f}% "
                  f"speed MAE {r['speed_mae_cms']:.2f} cm/s", flush=True)
    return out, perc_err


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert cfg.CONTINUOUS_SPEED, "run with CLEAVER_MM_TASK=speed"
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    det = json.loads((cfg.MM_RESULTS / "early_decision" / "detector_selected.json").read_text())
    rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5")
    allrows, perc = [], {}
    for split in ("validation", "test"):
        r, perc[split] = run_split(split, rows, device, det)
        allrows += r
    keys = list(dict.fromkeys(k for r in allrows for k in r))  # rows of A, B and simple have different fields
    csv_write(OUT / "results.csv", [{k: r.get(k) for k in keys} for r in allrows])
    (OUT / "perception_error_mm.json").write_text(json.dumps(perc, indent=2))
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
