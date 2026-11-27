"""Sensor noise: how much noise breaks the CESN, and does training on noisy copies help?

Noise models (applied to the recorded test episodes, fixed random seed):
  joints  Gaussian noise of s.d. sigma_q (rad) on the 7 joint angles at every step; the backward
          differences are recomputed from the noisy angles, as a robot would.
  camera  Gaussian pixel noise of s.d. sigma_px (images in [0, 1], clipped, quantised to 8 bit) on every
          frame including the reference frame: z_static, z_dynamic (re-encoded by the frozen autoencoder)
          and the three-object perception all see it.
Test conditions: joints only, camera only, and both together.

Models (each with its own detector re-selected by layout CV on train+validation, inputs of the held-out
layouts at the model's training noise; nothing is chosen on test):
  clean   the deployed CESN (teacher forced on clean data)
  low     teacher forced on the clean episodes + COPIES noisy copies at (sigma_q, sigma_px) = TRAIN["low"]
  high    same at TRAIN["high"]
Noisy copies feed noisy observations back into the reservoir while the readout targets stay clean
(denoising teacher forcing); the whitening variance is measured on a noisy training copy.
The training noise levels were fixed before any test result; every (model, test noise) cell is reported.

Writes <MM_RESULTS>/noise/{results.csv, detector_selected.json}. Encoded noisy latents are cached in
outputs/noise_latents/.

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.experiments.noise_robustness
"""
import json

import h5py
import numpy as np
import torch

from CLEAVER_MM import config as cfg
from CLEAVER_MM import data
from CLEAVER_MM.autoencoder.model import load_checkpoint
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.cesn.model import csv_write
from CLEAVER_MM.experiments import early_decision_cv as E
from CLEAVER_MM.perception_three import ScenePerception

OUT = cfg.MM_RESULTS / "noise"
CACHE = cfg.OUT / "noise_latents" / cfg.AE_RUN
SIGMA_Q = [0.0, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1]  # rad
SIGMA_PX = [0.0, 0.02, 0.05, 0.1, 0.2]                 # fraction of the 8-bit range
COMBINED = [(0.0, 0.0), (0.003, 0.02), (0.01, 0.05), (0.03, 0.1)]
TRAIN = {"clean": (0.0, 0.0), "low": (0.003, 0.02), "high": (0.01, 0.05)}
COPIES = 2
TAUS, KS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], [2, 3, 5]
NV = mm.NV


# ------------------------------------------------------------------ noisy observations
_AE = None


@torch.no_grad()
def encode(path, keys, sigma_px, seed, tag):
    """{key: (z_static [128], z_dynamic [T, 128], noisy reference frame uint8)} for one noise level."""
    global _AE
    f_cache = CACHE / f"{tag}_px{sigma_px}_seed{seed}.npz"
    if f_cache.exists():
        z = np.load(f_cache)
        return {k: (z[f"s_{k}"], z[f"d_{k}"], z[f"r_{k}"]) for k in keys}
    if _AE is None:
        _AE = load_checkpoint(cfg.OUT / "autoencoder" / cfg.AE_RUN / "autoencoder.pt", "cuda")[0]
    g = torch.Generator(device="cuda").manual_seed(seed)
    start, out = cfg.REFERENCE_FRAME, {}
    with h5py.File(path, "r") as f:
        for key in keys:
            rgb = torch.as_tensor(f[key]["rgb"][()], device="cuda")
            x = rgb.float() / 255
            x = ((x + sigma_px * torch.randn(x.shape, generator=g, device="cuda")).clamp(0, 1) * 255).round().to(torch.uint8)
            ref = data.to_tensor(x[start:start + 1], "cuda")
            with torch.autocast("cuda", dtype=torch.float16):
                zs = _AE.encode_static(ref)[0].float().cpu().numpy()
                zd = torch.cat([_AE.encode_dynamic(data.to_tensor(x[t:t + 64], "cuda") - ref).float()
                                for t in range(start, len(x), 64)]).cpu().numpy()
            out[key] = (zs, zd, x[start].cpu().numpy())
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f_cache, **{f"{p}_{k}": v[i] for k, v in out.items() for i, p in enumerate("sdr")})
    print(f"encoded {tag} px {sigma_px} seed {seed}: {len(keys)} episodes", flush=True)
    return out


def noisy_rows(rows, path, sigma_q, sigma_px, seed, tag):
    """Copy of the clean rows with noisy joints / camera; 'ref' holds the (noisy) reference frame."""
    rng = np.random.default_rng(seed)
    enc = encode(path, [r["key"] for r in rows], sigma_px, seed, tag) if sigma_px > 0 else None
    out = []
    for r in rows:
        r = dict(r)
        if sigma_q > 0:
            q = r["q"][:, :7]
            r["q"] = mm.proprio((q + sigma_q * rng.standard_normal(q.shape)).astype(np.float32))
        if enc is not None:
            r["static"], r["z"], r["ref"] = enc[r["key"]]
        out.append(r)
    return out


def reference_frames(rows, path):
    with h5py.File(path, "r") as f:
        return {r["key"]: r.get("ref", f[r["key"]]["rgb"][cfg.REFERENCE_FRAME]) for r in rows}


def perceive(d, refs, perc, info, device):
    xy = np.stack([perc(refs[k])[0] for k in d["keys"]])
    return torch.as_tensor(2 * (xy - info["lo"]) / (info["hi"] - info["lo"]) - 1, dtype=torch.float32, device=device)


# ------------------------------------------------------------------ CESN with noisy teacher forcing
@torch.no_grad()
def fit_copies(m, clean, copies, ridge=cfg.RIDGE):
    """Ridge readout on the states of every copy (noisy feedback and z_static), clean targets."""
    Y = torch.cat([clean["zn"], clean["qn"]], -1)
    item, speed = torch.as_tensor(clean["item"], device=m.device), mm.true_speed(clean, m.device)
    G = torch.zeros(m.D, m.D, device=m.device, dtype=torch.float64)
    H = torch.zeros(m.D, Y.shape[-1], device=m.device, dtype=torch.float64)
    for d in copies:
        c = m.context(item, speed, d["static_n"], clean["xyn"])
        for i in range(0, len(Y), 8):
            f = m.run(c[i:i + 8], Y.shape[1], d["zn"][i:i + 8], d["qn"][i:i + 8], collect=True).reshape(-1, m.D).double()
            G += f.T @ f
            H += f.T @ Y[i:i + 8].reshape(-1, Y.shape[-1]).double()
    G.diagonal().add_(ridge)
    G[0, 0] -= ridge
    m.readout = torch.linalg.solve(G, H).float()


def build(rows_by_copy, pairs, info=None, device="cuda"):
    """Stack the rows of `pairs` for each copy; normalisation from the clean copy unless given."""
    sets = [mm.split_pairs(r, pairs) for r in rows_by_copy]
    info = info or mm.normalize(sets[0], [], device)
    for s in sets:
        _norm(s, info, device)
    return sets, info


def _norm(d, info, device):
    t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)  # noqa: E731
    d["static_n"] = t((d["static"] - info["static_mean"]) / info["static_scale"])
    d["zn"] = t((d["z"] - info["z_mean"]) / info["z_scale"])
    d["qn"] = t((d["q"] - info["q_mean"]) / info["q_scale"])
    d["xyn"] = t(2 * (d["xy"] - info["lo"]) / (info["hi"] - info["lo"]) - 1)


def signals(m, tr_var, xyn_tr_true, d, xyn, mode):
    """{(w_v, temp): (joint class [B, T], pain score [B, T])} of the whitened inversion."""
    parts = E.gen_parts(m, d, xyn, mode, var=E.residual_var(m, tr_var, xyn_tr_true, mode))
    ws = E.W_VISION if mode == "vision+proprio" else [0.5]
    temps = [None] + (E.TEMPS if cfg.CONTINUOUS_SPEED else [])
    return {(w, t): E.gen_score(E.combine(parts, w), t) for w in ws for t in temps}


def stop_metrics(score, d, tau, k, step):
    r = E.detector(score, d["contact"], d["label"], [tau], [k], step)[0]
    return r["detect_in_time"], r["false_alarm"], r["median_alarm_fast_pain"]


# ------------------------------------------------------------------ main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    sel = json.loads((cfg.MM_RESULTS / "selection.json").read_text())["selected"]
    rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5")
    rows = [r for r in rows if r["pair"] in set(cfg.TRAIN + cfg.VALIDATION)]
    assert cfg.TEST_RGB, "needs a separate test set (dense / speed)"
    test_rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents_interp.h5")
    test_path = cfg.TEST_RGB or cfg.RGB
    lays = E.layouts_of(cfg.TRAIN + cfg.VALIDATION)
    new = lambda: mm.MMCESN(device, leak=sel["leak"], gain_p=sel["gain_p"], gain_v=sel["gain_v"])  # noqa: E731

    chosen, results = {}, []
    for model, (sq, spx) in TRAIN.items():
        copies = [rows] + ([noisy_rows(rows, cfg.RGB, sq, spx, 100 + i, "train") for i in range(COPIES)] if sq or spx else [])
        held_rows = copies[1] if len(copies) > 1 else rows          # held-out inputs at the training noise
        held_refs = reference_frames(held_rows, cfg.RGB)
        var_rows = copies[-1]                                        # whitening on a (noisy) training copy

        # detector by layout CV
        collected = {}
        for held in E.folds(lays):
            rest = E.pairs_of([l for l in lays if l not in held])
            tr_sets, info = build(copies, rest, device=device)
            (va,), _ = build([held_rows], E.pairs_of(held), info, device)
            (tv,), _ = build([var_rows], rest, info, device)
            perc = ScenePerception.fit(rest)
            m = new()
            fit_copies(m, tr_sets[0], tr_sets)
            xyn_tv = perceive(tv, reference_frames(var_rows, cfg.RGB), perc, info, device)
            xyn_tv_true = xyn_tv[torch.arange(len(tv["keys"])), torch.as_tensor(tv["item"], device=device)]
            xyn_va = perceive(va, held_refs, perc, info, device)
            for mode in mm.MODES:
                for key, (cls, sc) in signals(m, tv, xyn_tv_true, va, xyn_va, mode).items():
                    c = collected.setdefault((mode, key), dict(cls=[], sc=[], true=[], contact=[], pain=[]))
                    c["cls"].append(cls)
                    c["sc"].append(sc)
                    c["true"].append(va["item"] * 2 + va["speed"])
                    c["contact"].append(va["contact"])
                    c["pain"].append(va["label"])
            del m
        chosen[model] = {}
        for mode in mm.MODES:
            step = cfg.OBS_EVERY if mode == "vision" else 1
            cand = []
            for (md, key), c in collected.items():
                if md != mode:
                    continue
                cls, sc, true = np.concatenate(c["cls"]), np.concatenate(c["sc"]), np.concatenate(c["true"])
                early = 100 * np.mean([(cls[:, n - 1] == true).mean() for n in (2, 3, 5, 10, 15, 20)])
                taus = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9] if key[1] is not None else TAUS
                for r in E.detector(sc, np.concatenate(c["contact"]), np.concatenate(c["pain"]), taus, KS, step):
                    cand.append(dict(r, w_v=key[0], temp=key[1], early=early))
            ok = [r for r in cand if r["false_alarm"] == 0] or cand
            b = max(ok, key=lambda r: (-r["false_alarm"], r["detect_in_time"], r["median_lead"] or 0, r["early"]))
            chosen[model][mode] = dict(tau=b["tau"], k=b["k"], w_v=b["w_v"], temp=b["temp"], cv_detect=b["detect_in_time"],
                                       cv_false_alarm=b["false_alarm"], cv_early_acc=b["early"])
            print(f"[{model}] CV {mode:15s} {chosen[model][mode]}", flush=True)

        # final model on train+validation, evaluated on the noisy test sets
        pairs = cfg.TRAIN + cfg.VALIDATION
        tr_sets, info = build(copies, pairs, device=device)
        (tv,), _ = build([var_rows], pairs, info, device)
        perc = ScenePerception.fit(pairs)
        m = new()
        fit_copies(m, tr_sets[0], tr_sets)
        xyn_tv = perceive(tv, reference_frames(var_rows, cfg.RGB), perc, info, device)
        xyn_tv_true = xyn_tv[torch.arange(len(tv["keys"])), torch.as_tensor(tv["item"], device=device)]
        conds = ([("joints", q, 0.0) for q in SIGMA_Q] + [("camera", 0.0, p) for p in SIGMA_PX[1:]]
                 + [("both", q, p) for q, p in COMBINED[1:]])
        for kind, q, p in conds:
            te_rows = noisy_rows(test_rows, test_path, q, p, 7, "test")
            (te,), _ = build([te_rows], sorted({r["pair"] for r in te_rows}), info, device)
            xyn_te = perceive(te, reference_frames(te_rows, test_path), perc, info, device)
            for mode in mm.MODES:
                ch = chosen[model][mode]
                parts = E.gen_parts(m, te, xyn_te, mode, var=E.residual_var(m, tv, xyn_tv_true, mode))
                cls, sc = E.gen_score(E.combine(parts, ch["w_v"]), ch["temp"])
                true = te["item"] * 2 + te["speed"]
                st, fa, alarm = stop_metrics(sc, te, ch["tau"], ch["k"], cfg.OBS_EVERY if mode == "vision" else 1)
                row = dict(model=model, train_sigma_q=TRAIN[model][0], train_sigma_px=TRAIN[model][1], noise=kind,
                           sigma_q=q, sigma_px=p, mode=mode, stopped=st, false_alarms=fa, alarm_fast=alarm,
                           **{f"acc{n}": 100 * float((cls[:, n - 1] == true).mean()) for n in (5, 10, 20, 45)})
                results.append(row)
                print(f"[{model}] test {kind:6s} q={q:<6} px={p:<5} {mode:15s} stopped {st:5.1f}% FA {fa:5.1f}% "
                      f"acc10 {row['acc10']:5.1f} acc20 {row['acc20']:5.1f}", flush=True)
        del m
        csv_write(OUT / "results.csv", results)
        (OUT / "detector_selected.json").write_text(json.dumps(dict(train_noise=TRAIN, copies=COPIES, per_model=chosen), indent=2))
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
