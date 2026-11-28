"""Architecture search within ONE reservoir, by a composite VALIDATION criterion fixed before any result.

Variants of the single-reservoir CESN (all fitted on the training layouts, scored on the validation layouts):
  leak in {0.15, 0.3}, proprioceptive gain in {1, 3}, visual gain in {1, 3, 10}
  training: TF (teacher forcing, deployed) | MD0.25 / MD1 (modality-dropout passes with weight 0.25 / 1,
            see single_reservoir_test.py) | SF3 (sparse-feedback closed-loop training, 3 rounds: every
            training episode observed only at random key frames, the CESN's own prediction fed back in
            between, sometimes one modality withheld for the whole episode; the readout is refitted on
            these closed-loop states, the teacher-forced states kept at weight 0.1 for stability) | SF3mix (the
            same with the teacher-forced states at weight 1)
  noise:    none | range (4 noisy copies: joint encoder noise U(0, 1) mrad on the angles with recomputed
            differences, visual noise U(0, 10%), clean targets)
  inputs:   full (each modality drives every unit) | half (each modality drives a random half of the units,
            the two halves overlap by chance; the recurrent matrix is unchanged: still one reservoir)
Criterion: mean of three early joint accuracies (steps 2-20, whitened inversion, fusion weight 0.5):
  A  clean, averaged over the three observation modes (the deployed criterion)
  B  vision + proprio with joint noise 1 mrad and visual noise 10%
  C  vision + proprio under the four sensor failures from step 5 with the failed modality switched to the
     CESN's own prediction (oracle switch), averaged over failures
Also recorded, not part of the criterion (added after the first results, reported separately):
  D  generation quality: true hypothesis, both modalities observed for the first 20 steps, then the CESN
     runs on its own predictions; joint RMS error (deg) and visual NRMSE over steps 20-222 (validation)
Writes <MM_RESULTS>/architecture_search/{search.csv, selected.json}.

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.experiments.architecture_search
"""
import itertools
import json
import time

import numpy as np
import torch

from CLEAVER_MM import config as cfg
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.cesn.model import csv_write
from CLEAVER_MM.experiments import early_decision_cv as E
from CLEAVER_MM.experiments.noise_robustness import perceive, reference_frames
from CLEAVER_MM.experiments.real_sensors import stack_norm, vision_noise, with_joints
from CLEAVER_MM.experiments.single_reservoir_test import FAULTS, SCHEDULES, T_FAIL, corrupt, masked_parts, run_masked, schedule
from CLEAVER_MM.perception_three import ScenePerception

OUT = cfg.MM_RESULTS / "architecture_search"
NV, NP = mm.NV, mm.NP
GRID = dict(leak=[0.15, 0.3], gain_p=[1.0, 3.0], gain_v=[1.0, 3.0, 10.0], training=["TF", "MD0.25", "MD1", "SF3", "SF3mix"],
            noise=["none", "range"], inputs=["full", "half"])
SIGMA_DESIGN, EPS_VISION, COPIES = 1e-3, 0.10, 4
EARLY = (2, 3, 5, 10, 15, 20)


def make(hp, device):
    m = mm.MMCESN(device, leak=hp["leak"], gain_p=hp["gain_p"], gain_v=hp["gain_v"])
    if hp["inputs"] == "half":
        g = np.random.default_rng(cfg.SEED + 7)
        mv = torch.tensor(g.random(m.n) < 0.5, device=device, dtype=torch.float32)
        mp = torch.tensor(g.random(m.n) < 0.5, device=device, dtype=torch.float32)
        m.Wv = m.Wv * mv[None] * np.sqrt(2)
        m.Wp = m.Wp * mp[None] * np.sqrt(2)
    return m


@torch.no_grad()
def keyframe_masks(B, T, device, g):
    """Random key-frame schedules: proprio every 1-6 steps, vision every 5 or 10 steps; per episode the mode
    is both (1/2), vision only (1/4) or proprio only (1/4)."""
    mv = torch.zeros(B, T, dtype=torch.bool)
    mp = torch.zeros(B, T, dtype=torch.bool)
    for b in range(B):
        mode = g.choice(3, p=[0.5, 0.25, 0.25])
        if mode in (0, 1):
            t = int(g.integers(0, 2)) * cfg.OBS_EVERY
            while t < T:
                mv[b, t] = True
                t += int(g.integers(1, 3)) * cfg.OBS_EVERY
        if mode in (0, 2):
            t = int(g.integers(0, 3))
            while t < T:
                mp[b, t] = True
                t += int(g.integers(1, 7))
    return mv.to(device), mp.to(device)


def fit_general(m, clean, copies, md_weight, ridge=cfg.RIDGE, sf_rounds=0, sf_tf_weight=0.1):
    """Teacher-forced ridge over all copies (clean targets); with md_weight > 0 a second pass adds the
    states of the deployment schedules with one modality withheld (fed from the first readout)."""
    Y = torch.cat([clean["zn"], clean["qn"]], -1)
    B, T = Y.shape[:2]
    item, speed = torch.as_tensor(clean["item"], device=m.device), mm.true_speed(clean, m.device)
    full = torch.ones(B, T, dtype=torch.bool, device=m.device)

    def accumulate(plans, weight, G, H):
        for d in copies:
            c = m.context(item, speed, d["static_n"], clean["xyn"])
            for mv, mp in plans:
                for i in range(0, B, 8):
                    _, f = run_masked(m, c[i:i + 8], T, d["zn"][i:i + 8], d["qn"][i:i + 8], mv[i:i + 8], mp[i:i + 8], collect=True)
                    f = f.reshape(-1, m.D).double()
                    G += weight * (f.T @ f)
                    H += weight * (f.T @ Y[i:i + 8].reshape(-1, NV + NP).double())

    def solve(G, H):
        G = G.clone()
        G.diagonal().add_(ridge)
        G[0, 0] -= ridge
        m.readout = torch.linalg.solve(G, H).float()

    G = torch.zeros(m.D, m.D, device=m.device, dtype=torch.float64)
    H = torch.zeros(m.D, NV + NP, device=m.device, dtype=torch.float64)
    m.readout = torch.zeros(m.D, NV + NP, device=m.device)   # not used with full masks
    accumulate([(full, full)], 1.0, G, H)
    solve(G, H)
    if sf_rounds:
        g = np.random.default_rng(cfg.SEED + 3)
        for _ in range(sf_rounds):
            G2, H2 = sf_tf_weight * G, sf_tf_weight * H
            accumulate([keyframe_masks(B, T, m.device, g)], 1.0, G2, H2)
            solve(G2, H2)
        return
    if md_weight > 0:
        accumulate([schedule(B, T, v, p, m.device) for v, p in SCHEDULES.values()], md_weight, G, H)
        solve(G, H)


def train_variant(hp, rows, pairs, device, seed=cfg.SEED):
    """-> fitted CESN, clean normalised set, the set used for the whitening, normalisation info."""
    rng = np.random.default_rng(seed)
    g = torch.Generator(device=device).manual_seed(seed)
    tr, info = stack_norm(with_joints(rows, "diff1", 0.0, rng), pairs, None, device)
    copies = [tr]
    if hp["noise"] == "range":
        for _ in range(COPIES):
            c, _ = stack_norm(with_joints(rows, "diff1", SIGMA_DESIGN, rng, random_level=True), pairs, info, device)
            copies.append(vision_noise(c, EPS_VISION, g, random_level=True))
    m = make(hp, device)
    trn = hp["training"]
    fit_general(m, tr, copies, float(trn[2:]) if trn.startswith("MD") else 0.0,
                sf_rounds=int(trn[2]) if trn.startswith("SF") else 0, sf_tf_weight=1.0 if trn.endswith("mix") else 0.1)
    return m, tr, copies[-1], info


def early_acc(cls, d):
    true = d["item"] * 2 + d["speed"]
    return 100 * float(np.mean([(cls[:, n - 1] == true).mean() for n in EARLY]))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    rows = [r for r in mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5") if r["pair"] in set(cfg.TRAIN + cfg.VALIDATION)]
    for r in rows:
        r["angles"] = r["q"][:, :7].copy()
    refs = reference_frames(rows, cfg.RGB)
    perc = ScenePerception.fit(cfg.TRAIN)
    done = {}
    path = OUT / "search.csv"
    if path.exists():  # resume (rows from before D was recorded are recomputed)
        import csv
        for r in csv.DictReader(open(path)):
            if r.get("D_joint_deg"):
                done[tuple(r[k] for k in GRID)] = r
    out = list(done.values())
    for combo in itertools.product(*GRID.values()):
        hp = dict(zip(GRID, combo))
        if tuple(str(v) for v in combo) in done:
            continue
        t0 = time.perf_counter()
        m, tr, tv, info = train_variant(hp, rows, cfg.TRAIN, device)
        xt = perceive(tv, refs, perc, info, device)
        xtt = xt[torch.arange(len(tv["keys"])), torch.as_tensor(tv["item"], device=device)]
        var = {mode: E.residual_var(m, tv, xt[torch.arange(len(tv["keys"])), torch.as_tensor(tv["item"], device=device)], mode)
               for mode in mm.MODES}
        del xtt
        va, _ = stack_norm(with_joints(rows, "diff1", 0.0, np.random.default_rng(1)), cfg.VALIDATION, info, device)
        xv = perceive(va, refs, perc, info, device)
        A = [early_acc(E.gen_score(E.combine(E.gen_parts(m, va, xv, mode, var=var[mode])))[0], va) for mode in mm.MODES]
        vn, _ = stack_norm(with_joints(rows, "diff1", SIGMA_DESIGN, np.random.default_rng(2)), cfg.VALIDATION, info, device)
        vn = vision_noise(vn, EPS_VISION, torch.Generator(device=device).manual_seed(2))
        Bn = early_acc(E.gen_score(E.combine(E.gen_parts(m, vn, xv, "vision+proprio", var=var["vision+proprio"])))[0], vn)
        C = []
        nb, T = len(va["keys"]), E.T_MAX
        for fault in FAULTS:
            z, q = corrupt(va, fault, T_FAIL, info, device)
            mv, mp = schedule(nb, T, True, True, device)
            off = torch.arange(T, device=device)[None] >= T_FAIL
            if fault.startswith("camera"):
                mv = mv & ~off
            else:
                mp = mp & ~off
            parts = masked_parts(m, va, xv, var["vision+proprio"], mv, mp, z, q)[:3]
            C.append(early_acc(E.gen_score(E.combine(parts))[0], va))
        # D: generation quality after 20 observed steps, true hypothesis
        item = torch.as_tensor(va["item"], device=device)
        TT = va["zn"].shape[1]
        c = m.context(item, mm.true_speed(va, device), va["static_n"], xv[torch.arange(nb), item])
        mv, mp = schedule(nb, TT, True, True, device)
        pre = (torch.arange(TT, device=device) < 20)[None]
        y = run_masked(m, c, TT, va["zn"], va["qn"], mv & pre, mp & pre)[0]
        qs = torch.as_tensor(info["q_scale"][:7], device=device, dtype=torch.float32)
        D_joint = float(((y[:, 20:, NV:NV + 7] - va["qn"][:, 20:, :7]) * qs).square().mean().sqrt()) * 57.2958
        D_vision = float((y[:, 20:, :NV] - va["zn"][:, 20:]).square().mean().sqrt())
        row = dict(hp, D_joint_deg=D_joint, D_vision_nrmse=D_vision, A=float(np.mean(A)), A_vision=A[0], A_proprio=A[1], A_both=A[2], B=Bn, C=float(np.mean(C)),
                   **{f"C_{f}": c for f, c in zip(FAULTS, C)}, fit_eval_s=time.perf_counter() - t0)
        row["score"] = (row["A"] + row["B"] + row["C"]) / 3
        out.append(row)
        print(f"{hp} | A {row['A']:5.1f} B {Bn:5.1f} C {row['C']:5.1f} -> {row['score']:5.1f} | D {D_joint:5.1f} deg "
              f"{D_vision:.2f} ({row['fit_eval_s']:.0f} s)", flush=True)
        csv_write(path, out)
        del m
        torch.cuda.empty_cache()
    best = max(out, key=lambda r: float(r["score"]))
    deployed = next(r for r in out if float(r["leak"]) == 0.15 and float(r["gain_p"]) == 3.0 and float(r["gain_v"]) == 1.0
                    and r["training"] == "TF" and r["noise"] == "none" and r["inputs"] == "full")
    (OUT / "selected.json").write_text(json.dumps(dict(
        selected={k: best[k] for k in GRID}, score=float(best["score"]), deployed_score=float(deployed["score"]),
        criterion="validation only: mean of A (clean early accuracy over modes), B (V+P, joint noise 1 mrad + 10% "
                  "visual), C (V+P, four sensor failures from step 5, oracle switch)"), indent=2, default=str))
    print("BEST", best, "\nDEPLOYED", deployed, flush=True)


if __name__ == "__main__":
    main()
