"""Is the CESN truly multimodal? One shared reservoir state, any subset of modalities in, all out.

The CESN fitted for the evaluation (train+validation, selected leak/gain) runs on the TEST set under the
TRUE hypothesis (true target and speed, perceived XY of the target) for the whole episode, with four
observation conditions:
    both      vision every 5 steps + proprioception every step (deployment schedule)
    vision    vision every 5 steps; the proprioceptive feedback is the CESN's own prediction
    proprio   proprioception every step; the visual feedback is the CESN's own prediction
    none      no observation at all: context only, the CESN feeds back its own predictions (open loop)

1. prediction NRMSE of each modality per condition. Cross-modal transfer = the error of the unobserved
   modality drops below the open-loop ("none") error: information from one modality reaches the other's
   readout only through the shared reservoir state.
2. recovered state: 1 - |r_c - r_both|^2 / |r_none - r_both|^2, i.e. the fraction of the observation-driven
   part of the state (both vs. context only) that one modality alone reproduces.
3. leakage check: the decision scores of the single-modality modes are recomputed after replacing the
   UNOBSERVED modality of the test set by random numbers; they must not change at all.

Writes <MM_RESULTS>/shared_state.json.

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.experiments.shared_state
"""
import json

import numpy as np
import torch

from CLEAVER_MM import config as cfg
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.experiments import early_decision_cv as E
from CLEAVER_MM.experiments.three_selection import perceived
from CLEAVER_MM.perception_three import ScenePerception

NV, NP = mm.NV, mm.NP
CONDITIONS = {"both": (True, True), "vision": (True, False), "proprio": (False, True), "none": (False, False)}
WINDOWS = {"first 30 steps": (0, 30), "whole episode": (0, None)}


@torch.no_grad()
def run_with_states(m, c, T, zobs=None, qobs=None, every_v=cfg.OBS_EVERY, every_p=1):
    """MMCESN.run, returning predictions [B, T, NV+NP] and reservoir states [B, T, n]."""
    B = len(c)
    r = c.new_zeros(B, m.n)
    pv, pp = c.new_zeros(B, NV), c.new_zeros(B, NP)
    base = c @ m.Win + m.bias
    co = torch.cat([c.new_ones(B, 1), m._ctx_out(c)], -1)
    ys, rs = [], []
    for t in range(T):
        r = (1 - m.leak) * r + m.leak * torch.tanh(base + r @ m.W + pv @ m.Wv + pp @ m.Wp)
        y = torch.cat([co, r], -1) @ m.readout
        ys.append(y)
        rs.append(r)
        pv = zobs[:, t] if zobs is not None and t % every_v == 0 else y[:, :NV]
        pp = qobs[:, t] if qobs is not None and t % every_p == 0 else y[:, NV:]
    return torch.stack(ys, 1), torch.stack(rs, 1)


def main():
    device = torch.device("cuda")
    torch.manual_seed(cfg.SEED)
    torch.set_float32_matmul_precision("high")
    sel = json.loads((cfg.MM_RESULTS / "selection.json").read_text())["selected"]
    det = json.loads((cfg.MM_RESULTS / "early_decision" / "detector_selected.json").read_text())["per_mode"]
    rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5")
    tr = mm.split(rows, ["train", "validation"])
    te = mm.stack(mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents_interp.h5")) if cfg.TEST_RGB else mm.split(rows, ["test"])
    info = mm.normalize(tr, [tr, te], device)
    m = mm.MMCESN(device, leak=sel["leak"], gain_p=sel["gain_p"], gain_v=sel["gain_v"])
    m.fit(tr)
    perc = ScenePerception.fit(cfg.TRAIN + cfg.VALIDATION)
    _, xyn_te = perceived(te, perc, info, device, cfg.TEST_RGB or cfg.RGB)
    _, xyn_tr = perceived(tr, perc, info, device)
    item = torch.as_tensor(te["item"], device=device)
    c = m.context(item, mm.true_speed(te, device), te["static_n"], xyn_te[torch.arange(len(item)), item])
    T = te["zn"].shape[1]

    preds, states = {}, {}
    for name, (v, p) in CONDITIONS.items():
        preds[name], states[name] = run_with_states(m, c, T, te["zn"] if v else None, te["qn"] if p else None)
    out = dict(task=cfg.TASK, reservoir=m.n, episodes=len(item), steps=T, nrmse={}, recovered_state={}, leakage={})
    for wname, (s, e) in WINDOWS.items():
        e = e or T
        for name in CONDITIONS:
            y = preds[name][:, s:e]
            out["nrmse"].setdefault(wname, {})[name] = dict(
                vision=float((y[..., :NV] - te["zn"][:, s:e]).square().mean().sqrt()),
                proprio=float((y[..., NV:] - te["qn"][:, s:e]).square().mean().sqrt()))
        out["nrmse"][wname]["training_mean"] = dict(
            vision=float((tr["zn"].mean(0)[None, s:e] - te["zn"][:, s:e]).square().mean().sqrt()),
            proprio=float((tr["qn"].mean(0)[None, s:e] - te["qn"][:, s:e]).square().mean().sqrt()))
        gap = (states["none"][:, s:e] - states["both"][:, s:e]).square().sum()
        for name in ("vision", "proprio", "none"):
            out["recovered_state"].setdefault(wname, {})[name] = float(
                1 - (states[name][:, s:e] - states["both"][:, s:e]).square().sum() / gap)

    # leakage check: the unobserved modality of the test set is replaced by random numbers
    true_xy = xyn_tr[torch.arange(len(tr["keys"])), torch.as_tensor(tr["item"], device=device)]
    g = torch.Generator(device=device).manual_seed(0)
    for mode, hidden in (("vision", "qn"), ("proprio", "zn")):
        var = E.residual_var(m, tr, true_xy, mode)
        w_v, temp = det[mode].get("w_v", 0.5), det[mode].get("temp")
        _, s0 = E.gen_score(E.gen_losses(m, te, xyn_te, mode, var=var, w_v=w_v), temp)
        bad = dict(te)
        bad[hidden] = torch.randn(te[hidden].shape, generator=g, device=device) * 10
        _, s1 = E.gen_score(E.gen_losses(m, bad, xyn_te, mode, var=var, w_v=w_v), temp)
        out["leakage"][mode] = dict(replaced=hidden, max_abs_score_change=float(np.abs(s0 - s1).max()))

    path = cfg.MM_RESULTS / "shared_state.json"
    path.write_text(json.dumps(out, indent=2))
    for wname in WINDOWS:
        print(f"\n{wname}: NRMSE (vision / proprio)")
        for name, v in out["nrmse"][wname].items():
            print(f"  {name:14s} {v['vision']:.3f} / {v['proprio']:.3f}")
        print("  recovered state fraction:", {k: round(v, 3) for k, v in out["recovered_state"][wname].items()})
    print("leakage:", out["leakage"])
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
