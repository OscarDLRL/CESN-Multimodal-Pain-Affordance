"""Baseline trained by backpropagation: a Conditional Neural Process (CNP) adapted to the task.

CNPs (Garnelo et al. 2018) and their trajectory form CNMP (Seker et al. 2019), on which DMBN is built,
encode a set of observed points, average the encodings, and decode the prediction at any query point.
Adaptation (same inputs, same inversion, same selection protocol as the CESN):
  encoders  one MLP per modality, point (t/T, y_t) -> r_t; averaged over the observed points of that
            modality; the available modalities are averaged (DMBN-style blending), with availability flags
  causal    the representation used at step t aggregates only the observations before t (exclusive
            cumulative mean), so one pass gives the one-step-ahead prediction of every step, as the CESN
  decoder   MLP of [t/T, hypothesis context (object, speed, z_static, XY of the object), r, flags] ->
            mean and log-variance of both modalities (vision z_dynamic, proprioception)
  training  Gaussian negative log-likelihood of both modalities at every step, true hypothesis; per
            episode a random observation mode (both / vision / proprio, camera every 5 steps) and, with
            probability 1/2, a random cut-off after which nothing is observed (prediction ahead)
  inversion every (object, speed) hypothesis; prefix loss = cumulative mean NLL of the observed modality
            at its observed steps (the CNP's own variance replaces the CESN's whitening); fusion weight,
            tau, K by layout CV exactly as for the CESN
Selection: width and iterations on VALIDATION (fit on train) by the CESN's criterion (mean early joint
accuracy over modes); detector by layout CV; test once. Also reported: one-shared-representation check
(as shared_state.py), joint encoder noise, training cost.

Writes <MM_RESULTS>/baseline_cnp/.

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.experiments.baseline_cnp
"""
import itertools
import json
import time

import numpy as np
import torch
from torch import nn

from CLEAVER_MM import config as cfg
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.cesn.model import csv_write
from CLEAVER_MM.experiments import early_decision_cv as E
from CLEAVER_MM.experiments.noise_robustness import KS, TAUS, perceive, reference_frames, stop_metrics
from CLEAVER_MM.experiments.real_sensors import stack_norm, with_joints
from CLEAVER_MM.experiments.three_evaluation import FRAMES, accuracy_row
from CLEAVER_MM.experiments.three_selection import EARLY, LATE
from CLEAVER_MM.perception_three import ScenePerception

OUT = cfg.MM_RESULTS / "baseline_cnp"
NV, NP = mm.NV, mm.NP
GRID = dict(width=[128, 256], iters=[1000, 2000, 4000])  # 128: canonical CNMP width
SEEDS = [42, 1, 2, 3, 4]
LR, WD, R_DIM = 1e-3, 1e-4, 128
MODE_FLAGS = {"vision+proprio": (1, 1), "vision": (1, 0), "proprio": (0, 1)}


def mlp(i, w, o, n=3):
    layers, d = [], i
    for _ in range(n - 1):
        layers += [nn.Linear(d, w), nn.ReLU()]
        d = w
    return nn.Sequential(*layers, nn.Linear(d, o))


class CNP(nn.Module):
    def __init__(self, width, n_ctx):
        super().__init__()
        self.ev, self.ep = mlp(1 + NV, width, R_DIM), mlp(1 + NP, width, R_DIM)
        self.dec = mlp(1 + n_ctx + R_DIM + 2, width, 2 * (NV + NP), 3)  # CNMP: [w, w, out]
        self.C = len(cfg.ITEMS) + (1 if cfg.CONTINUOUS_SPEED else len(cfg.SPEEDS))

    def context(self, item, speed, static_n, xyn):
        oh = torch.nn.functional.one_hot
        sp = speed.float()[:, None] if cfg.CONTINUOUS_SPEED else oh(speed.long(), len(cfg.SPEEDS)).float()
        return torch.cat([oh(item.long(), len(cfg.ITEMS)).float(), sp, static_n, xyn], -1)

    def forward(self, c, z, q, mv, mp, p_v=None):
        """c [B, n_ctx]; z [B, T, NV]; q [B, T, NP]; mv, mp [B, T] observation masks ->
        mean, logvar [B, T, NV+NP] of step t given the observations before t."""
        B, T = mv.shape
        tt = (torch.arange(T, device=c.device, dtype=torch.float32) / T)[None, :, None].expand(B, T, 1)
        rs, avail = [], []
        for enc, y, m in ((self.ev, z, mv), (self.ep, q, mp)):
            r = enc(torch.cat([tt, y], -1)) * m[..., None]
            S = torch.cumsum(r, 1) - r                       # exclusive: points before t
            N = torch.cumsum(m, 1) - m
            rs.append(S / N.clamp(min=1)[..., None])
            avail.append((N > 0).float())
        av = torch.stack(avail, -1)
        # DMBN blending: weights p (vision) and 1 - p (proprio), p ~ U(0, 1) per episode in training, 0.5 at test
        pv = torch.full((B, 1, 1), 0.5, device=c.device) if p_v is None else p_v[:, None, None]
        wv, wp = av[..., :1] * pv, av[..., 1:] * (1 - pv)
        r = (rs[0] * wv + rs[1] * wp) / (wv + wp).clamp(min=1e-6)
        out = self.dec(torch.cat([tt, c[:, None].expand(B, T, -1), r, av], -1))
        return out[..., :NV + NP], out[..., NV + NP:].clamp(-8, 8)


def masks(B, T, mode_v, mode_p, cut, device):
    t = torch.arange(T, device=device)[None]
    before = (t < cut[:, None]).float()
    return before * mode_v[:, None] * (t % cfg.OBS_EVERY == 0).float(), before * mode_p[:, None]


def nll(mu, lv, y):
    return 0.5 * (lv + (y - mu).square() / lv.exp())


def train(d, width, iters, device, seed=cfg.SEED):
    torch.manual_seed(seed)
    item = torch.as_tensor(d["item"], device=device)
    model = CNP(width, 0).to(device)
    c = model.context(item, mm.true_speed(d, device), d["static_n"], d["xyn"])
    model = CNP(width, c.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    B, T = d["zn"].shape[:2]
    g = torch.Generator(device=device).manual_seed(seed)
    flags = torch.tensor(list(MODE_FLAGS.values()), dtype=torch.float32, device=device)
    for _ in range(iters):
        f = flags[torch.randint(3, (B,), generator=g, device=device)]
        cut = torch.where(torch.rand(B, generator=g, device=device) < 0.5,
                          torch.randint(1, T + 1, (B,), generator=g, device=device), torch.full((B,), T, device=device))
        mv, mp = masks(B, T, f[:, 0], f[:, 1], cut, device)
        mu, lv = model(c, d["zn"], d["qn"], mv, mp, torch.rand(B, generator=g, device=device))
        y = torch.cat([d["zn"], d["qn"]], -1)
        e = nll(mu, lv, y)
        loss = 0.5 * (e[..., :NV].mean() + e[..., NV:].mean())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    return model


@torch.no_grad()
def cnp_parts(model, d, objects_xyn, mode, T=E.T_MAX):
    """As E.gen_parts: cumulative mean NLL per modality for every (object, speed) hypothesis."""
    B, I = len(d["keys"]), len(cfg.ITEMS)
    hyps = mm.speed_hyps(objects_xyn.device)
    S = len(hyps)
    item = torch.arange(I, device=objects_xyn.device).repeat_interleave(S * B)
    sp = hyps.repeat_interleave(B).repeat(I)
    xy = objects_xyn.permute(1, 0, 2).repeat_interleave(S, 0).reshape(-1, 2)
    c = model.context(item, sp, d["static_n"].repeat(S * I, 1), xy)
    z, q = d["zn"][:, :T].repeat(S * I, 1, 1), d["qn"][:, :T].repeat(S * I, 1, 1)
    fv, fp = MODE_FLAGS[mode]
    n = len(c)
    mv, mp = masks(n, T, torch.full((n,), float(fv), device=c.device), torch.full((n,), float(fp), device=c.device),
                   torch.full((n,), T, device=c.device), c.device)
    ev = ep = None
    for i in range(0, n, 1024):
        mu, lv = model(c[i:i + 1024], z[i:i + 1024], q[i:i + 1024], mv[i:i + 1024], mp[i:i + 1024])
        # + 4: the NLL per dimension is >= 0.5 * logvar >= -4 (clamp), so losses stay positive for the
        # ratio-based margin score; a constant shift, causal and identical for every hypothesis
        e = nll(mu, lv, torch.cat([z[i:i + 1024], q[i:i + 1024]], -1)) + 4.001
        if fv:
            seen = mv[i:i + 1024]
            v = (e[..., :NV].mean(2) * seen).cumsum(1) / seen.cumsum(1).clamp(min=1)
            ev = v if ev is None else torch.cat([ev, v])
        if fp:
            p = e[..., NV:].mean(2).cumsum(1) / torch.arange(1, T + 1, device=c.device)
            ep = p if ep is None else torch.cat([ep, p])
    return ev, ep, (I, S, B, T)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    assert cfg.TEST_RGB
    rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5")
    test_rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents_interp.h5")
    for r in rows + test_rows:
        r["angles"] = r["q"][:, :7].copy()
    refs_tr, refs_te = reference_frames(rows, cfg.RGB), reference_frames(test_rows, cfg.TEST_RGB)
    fit_times = []

    def fit(pairs, width, iters, seed=cfg.SEED):
        tr, info = stack_norm(rows, pairs, None, device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model = train(tr, width, iters, device, seed)
        torch.cuda.synchronize()
        fit_times.append(time.perf_counter() - t0)
        return model, info

    # 1. width / iterations on validation
    sel_rows, best = [], None
    for width, iters in itertools.product(GRID["width"], GRID["iters"]):
        model, info = fit(cfg.TRAIN, width, iters)
        va, _ = stack_norm(rows, cfg.VALIDATION, info, device)
        xyn = perceive(va, refs_tr, ScenePerception.fit(cfg.TRAIN), info, device)
        score, late = [], []
        for mode in mm.MODES:
            cls, _ = E.gen_score(E.combine(cnp_parts(model, va, xyn, mode, T=max(EARLY + LATE))))
            true = va["item"] * 2 + va["speed"]
            accs = [100 * float((cls[:, n - 1] == true).mean()) for n in EARLY + LATE]
            score.append(np.mean(accs[:len(EARLY)]))
            late.append(np.mean(accs[len(EARLY):]))
        s = (float(np.mean(score)), float(np.mean(late)))
        sel_rows.append(dict(width=width, iters=iters, early=s[0], late=s[1], fit_s=fit_times[-1]))
        print(f"SELECT width {width} iters {iters}: early {s[0]:.1f} late {s[1]:.1f} per mode {np.round(score, 1)} "
              f"({fit_times[-1]:.0f} s)", flush=True)
        if best is None or s > best[0]:
            best = (s, dict(width=width, iters=iters))
        del model
    csv_write(OUT / "selection.csv", sel_rows)
    hp = best[1]
    print("SELECTED", hp, flush=True)

    lays = E.layouts_of(cfg.TRAIN + cfg.VALIDATION)

    def run_seed(seed):
        # 2. detector by layout CV
        lays = E.layouts_of(cfg.TRAIN + cfg.VALIDATION)
        collected = {}
        for held in E.folds(lays):
            rest = E.pairs_of([l for l in lays if l not in held])
            model, info = fit(rest, **hp, seed=seed)
            va, _ = stack_norm(rows, E.pairs_of(held), info, device)
            xyn = perceive(va, refs_tr, ScenePerception.fit(rest), info, device)
            for mode in mm.MODES:
                parts = cnp_parts(model, va, xyn, mode)
                for w in (E.W_VISION if mode == "vision+proprio" else [0.5]):
                    cls, sc = E.gen_score(E.combine(parts, w))
                    c = collected.setdefault((mode, w), dict(cls=[], sc=[], true=[], contact=[], pain=[]))
                    for k_, v in (("cls", cls), ("sc", sc), ("true", va["item"] * 2 + va["speed"]),
                                  ("contact", va["contact"]), ("pain", va["label"])):
                        c[k_].append(v)
            print(f"CV fold {held} done", flush=True)
            del model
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
            print(f"[seed {seed}] CV {mode:15s} {det[mode]}", flush=True)

        # 3. test: final model on train+validation, with training cost
        import pynvml
        pynvml.nvmlInit()
        gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(gpu)
        model, info = fit(cfg.TRAIN + cfg.VALIDATION, **hp, seed=seed)
        energy_j = (pynvml.nvmlDeviceGetTotalEnergyConsumption(gpu) - e0) / 1000
        n_params = sum(p.numel() for p in model.parameters())
        perc = ScenePerception.fit(cfg.TRAIN + cfg.VALIDATION)
        pairs_te = sorted({r["pair"] for r in test_rows})
        hist, online = [], []
        for sq in (0.0, 1e-4, 3e-4, 1e-3):
            te, _ = stack_norm(with_joints(test_rows, "diff1", sq, np.random.default_rng(7)), pairs_te, info, device)
            xyn = perceive(te, refs_te, perc, info, device)
            for mode in mm.MODES:
                parts = cnp_parts(model, te, xyn, mode)
                cls, sc = E.gen_score(E.combine(parts, det[mode]["w_v"]))
                st, fa, alarm = stop_metrics(sc, te, det[mode]["tau"], det[mode]["k"], cfg.OBS_EVERY if mode == "vision" else 1)
                online.append(dict(seed=seed, sigma_q=sq, mode=mode, stopped=st, false_alarms=fa, alarm_fast=alarm))
                if sq == 0:
                    for n in [f for f in FRAMES if f <= E.T_MAX]:
                        hist.append(accuracy_row(mode, n, cls[:, n - 1] // 2, cls[:, n - 1] % 2, te))
                print(f"[seed {seed}] TEST sigma_q {sq:<7} {mode:15s} stopped {st:5.1f}% FA {fa:5.1f}% alarm {alarm}", flush=True)
        return det, model, info, perc, pairs_te, hist, online, energy_j, n_params

    # 2-3. for every seed (as for the CESN): detector by layout CV, then the test once
    all_online, dets = [], {}
    for seed in SEEDS:
        res = run_seed(seed)
        dets[seed] = res[0]
        all_online += res[6]
        if seed == cfg.SEED:
            det, model, info, perc, pairs_te, hist, online, energy_j, n_params = res
        else:
            del res
    csv_write(OUT / "online_seeds.csv", all_online)
    for mode in mm.MODES:
        r = [o for o in all_online if o["mode"] == mode and o["sigma_q"] == 0]
        print(f"SEEDS {mode:15s} stopped {np.mean([o['stopped'] for o in r]):.1f} +- {np.std([o['stopped'] for o in r]):.1f} | "
              f"FA {np.mean([o['false_alarms'] for o in r]):.1f} +- {np.std([o['false_alarms'] for o in r]):.1f}", flush=True)
    csv_write(OUT / "history.csv", hist)
    csv_write(OUT / "online.csv", online)
    for mode in mm.MODES:
        print(f"{mode:15s} joint acc " + " ".join(f"{h['frames']}:{h['joint_acc']:.0f}" for h in hist
                                                  if h["mode"] == mode and h["frames"] in (3, 5, 10, 20, 45, 90)), flush=True)

    # 4. one shared representation? true hypothesis, both / one / no modality observed
    te, _ = stack_norm(test_rows, pairs_te, info, device)
    xyn = perceive(te, refs_te, perc, info, device)
    item = torch.as_tensor(te["item"], device=device)
    c = model.context(item, mm.true_speed(te, device), te["static_n"], xyn[torch.arange(len(item)), item])
    B, T = te["zn"].shape[:2]
    shared = {}
    with torch.no_grad():
        for name, (fv, fp) in dict(both=(1, 1), vision=(1, 0), proprio=(0, 1), none=(0, 0)).items():
            mv, mp = masks(B, T, torch.full((B,), float(fv), device=device), torch.full((B,), float(fp), device=device),
                           torch.full((B,), T, device=device), device)
            mu, _ = model(c, te["zn"], te["qn"], mv, mp)
            shared[name] = {w: dict(vision=float((mu[:, s:e, :NV] - te["zn"][:, s:e]).square().mean().sqrt()),
                                    proprio=float((mu[:, s:e, NV:] - te["qn"][:, s:e]).square().mean().sqrt()))
                            for w, (s, e) in (("first 30 steps", (0, 30)), ("whole episode", (0, T)))}
            print("SHARED", name, shared[name], flush=True)
    n_fits = len(GRID["width"]) * len(GRID["iters"]) + len(SEEDS) * (len(E.folds(lays)) + 1)
    (OUT / "summary.json").write_text(json.dumps(dict(
        selected=hp, selection_score_early=best[0][0], detector=det, detectors_per_seed=dets, shared=shared, parameters=n_params,
        final_fit_s=fit_times[-1], final_fit_gpu_energy_j=energy_j, fits_for_selection=n_fits,
        selection_fit_s_total=float(sum(fit_times))), indent=2))
    print(f"COST params {n_params:,} | final fit {fit_times[-1]:.1f} s, {energy_j:.0f} J | {n_fits} fits, "
          f"{sum(fit_times):.0f} s in total", flush=True)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
