"""Normalised feedback noise eps: does training on noisy copies make the CESN robust?

Noise is added in the CESN's own (normalised) units, where every channel has unit scale:
  vision   uniform noise in [-eps, +eps] on the normalised dynamic latents z_d (the static context z_s and
           the object perception stay clean)
  joints   Gaussian noise, two variants:
           channel  s.d. eps on every normalised proprioceptive channel, angles and differences each at
                    eps of their own scale (feedback noise in the network's units)
           angles   s.d. eps on the normalised angles only; the differences are recomputed from the noisy
                    angles (physically consistent; eps of the angle scale is 5-38 mrad at eps = 0.1)
Models: clean (the deployed CESN), and CESNs teacher forced on the clean episodes plus COPIES noisy copies
at eps = TRAIN_EPS, one per joint variant (noisy observations fed back, clean readout targets). Each model
gets its own detector by layout CV on train+validation with held-out inputs at its training noise.
Test: eps in TEST_EPS on both modalities at once, for both joint variants; every cell is reported.

Writes <MM_RESULTS>/noise_eps/{results.csv, detector_selected.json}.

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.experiments.noise_eps
"""
import json

import numpy as np
import torch

from CLEAVER_MM import config as cfg
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.cesn.model import csv_write
from CLEAVER_MM.experiments import early_decision_cv as E
from CLEAVER_MM.experiments.noise_robustness import KS, TAUS, build, fit_copies, perceive, reference_frames, stop_metrics
from CLEAVER_MM.perception_three import ScenePerception

OUT = cfg.MM_RESULTS / "noise_eps"
TRAIN_EPS = 0.10
TEST_EPS = [0.0, 0.03, 0.1, 0.3, 0.5]
COPIES = 2
MODELS = {"clean": None, "eps10_channel": "channel", "eps10_angles": "angles"}
NV = mm.NV


def noisy(d, eps, variant, info, gen):
    """Copy of a normalised set with feedback noise eps (see module doc)."""
    if eps == 0:
        return d
    d = dict(d)
    z = d["zn"]
    d["zn"] = z + eps * (2 * torch.rand(z.shape, generator=gen, device=z.device) - 1)
    q = d["qn"]
    if variant == "channel" or not cfg.PROPRIO_VEL:
        d["qn"] = q + eps * torch.randn(q.shape, generator=gen, device=q.device)
    else:
        qm = torch.as_tensor(info["q_mean"], dtype=torch.float32, device=q.device)
        qs = torch.as_tensor(info["q_scale"], dtype=torch.float32, device=q.device)
        ang = q[..., :7] + eps * torch.randn(q[..., :7].shape, generator=gen, device=q.device)
        raw = ang * qs[:7] + qm[:7]
        diff = torch.diff(raw, dim=1, prepend=raw[:, :1])
        d["qn"] = torch.cat([ang, (diff - qm[7:]) / qs[7:]], -1)
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    assert cfg.TEST_RGB, "needs a separate test set (dense / speed)"
    sel = json.loads((cfg.MM_RESULTS / "selection.json").read_text())["selected"]
    rows = [r for r in mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5") if r["pair"] in set(cfg.TRAIN + cfg.VALIDATION)]
    test_rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents_interp.h5")
    refs_tr, refs_te = reference_frames(rows, cfg.RGB), reference_frames(test_rows, cfg.TEST_RGB)
    lays = E.layouts_of(cfg.TRAIN + cfg.VALIDATION)
    new = lambda: mm.MMCESN(device, leak=sel["leak"], gain_p=sel["gain_p"], gain_v=sel["gain_v"])  # noqa: E731

    def train(pairs, variant, seed):
        """Fitted CESN, the (noisy) training copy for the whitening, its perceived XY and the norm info."""
        (tr,), info = build([rows], pairs, device=device)
        g = torch.Generator(device=device).manual_seed(seed)
        eps = TRAIN_EPS if variant else 0.0
        copies = [tr] + [noisy(tr, eps, variant, info, g) for _ in range(COPIES if variant else 0)]
        m = new()
        fit_copies(m, tr, copies)
        perc = ScenePerception.fit(pairs)
        xyn = perceive(tr, refs_tr, perc, info, device)
        xyn_true = xyn[torch.arange(len(tr["keys"])), torch.as_tensor(tr["item"], device=device)]
        return m, copies[-1], xyn_true, info, perc, g

    chosen, results = {}, []
    for model, variant in MODELS.items():
        collected = {}
        for fi, held in enumerate(E.folds(lays)):
            rest = E.pairs_of([l for l in lays if l not in held])
            m, tv, xyn_tv, info, perc, g = train(rest, variant, 10 + fi)
            (va,), _ = build([rows], E.pairs_of(held), info, device)
            va = noisy(va, TRAIN_EPS if variant else 0.0, variant, info, g)
            xyn_va = perceive(va, refs_tr, perc, info, device)
            for mode in mm.MODES:
                parts = E.gen_parts(m, va, xyn_va, mode, var=E.residual_var(m, tv, xyn_tv, mode))
                ws = E.W_VISION if mode == "vision+proprio" else [0.5]
                temps = [None] + (E.TEMPS if cfg.CONTINUOUS_SPEED else [])
                for w in ws:
                    for t in temps:
                        cls, sc = E.gen_score(E.combine(parts, w), t)
                        c = collected.setdefault((mode, w, t), dict(cls=[], sc=[], true=[], contact=[], pain=[]))
                        for k, v in (("cls", cls), ("sc", sc), ("true", va["item"] * 2 + va["speed"]),
                                     ("contact", va["contact"]), ("pain", va["label"])):
                            c[k].append(v)
            del m
        chosen[model] = {}
        for mode in mm.MODES:
            step = cfg.OBS_EVERY if mode == "vision" else 1
            cand = []
            for (md, w, t), c in collected.items():
                if md != mode:
                    continue
                cls, sc, true = np.concatenate(c["cls"]), np.concatenate(c["sc"]), np.concatenate(c["true"])
                early = 100 * np.mean([(cls[:, n - 1] == true).mean() for n in (2, 3, 5, 10, 15, 20)])
                for r in E.detector(sc, np.concatenate(c["contact"]), np.concatenate(c["pain"]),
                                    [0.0, 0.2, 0.4, 0.6, 0.8, 0.9] if t is not None else TAUS, KS, step):
                    cand.append(dict(r, w_v=w, temp=t, early=early))
            ok = [r for r in cand if r["false_alarm"] == 0] or cand
            b = max(ok, key=lambda r: (-r["false_alarm"], r["detect_in_time"], r["median_lead"] or 0, r["early"]))
            chosen[model][mode] = dict(tau=b["tau"], k=b["k"], w_v=b["w_v"], temp=b["temp"], cv_detect=b["detect_in_time"],
                                       cv_false_alarm=b["false_alarm"], cv_early_acc=b["early"])
            print(f"[{model}] CV {mode:15s} detect {b['detect_in_time']:5.1f}% FA {b['false_alarm']:4.1f}% "
                  f"tau {b['tau']} K {b['k']} w_v {b['w_v']}", flush=True)

        m, tv, xyn_tv, info, perc, _ = train(cfg.TRAIN + cfg.VALIDATION, variant, 99)
        (te0,), _ = build([test_rows], sorted({r["pair"] for r in test_rows}), info, device)
        xyn_te = perceive(te0, refs_te, perc, info, device)
        var = {mode: E.residual_var(m, tv, xyn_tv, mode) for mode in mm.MODES}
        for test_variant in ("channel", "angles"):
            for eps in TEST_EPS:
                if eps == 0 and test_variant == "angles":
                    continue
                te = noisy(te0, eps, test_variant, info, torch.Generator(device=device).manual_seed(7))
                for mode in mm.MODES:
                    ch = chosen[model][mode]
                    cls, sc = E.gen_score(E.combine(E.gen_parts(m, te, xyn_te, mode, var=var[mode]), ch["w_v"]), ch["temp"])
                    true = te["item"] * 2 + te["speed"]
                    st, fa, alarm = stop_metrics(sc, te, ch["tau"], ch["k"], cfg.OBS_EVERY if mode == "vision" else 1)
                    row = dict(model=model, train_eps=TRAIN_EPS if variant else 0.0, train_variant=variant or "-",
                               test_variant=test_variant if eps else "-", test_eps=eps, mode=mode, stopped=st,
                               false_alarms=fa, alarm_fast=alarm,
                               **{f"acc{n}": 100 * float((cls[:, n - 1] == true).mean()) for n in (5, 10, 20, 45)})
                    results.append(row)
                    print(f"[{model}] test {row['test_variant']:7s} eps {eps:<4} {mode:15s} stopped {st:5.1f}% FA {fa:5.1f}% "
                          f"acc10 {row['acc10']:5.1f} acc20 {row['acc20']:5.1f}", flush=True)
        del m
        csv_write(OUT / "results.csv", results)
        (OUT / "detector_selected.json").write_text(json.dumps(dict(train_eps=TRAIN_EPS, copies=COPIES, models=MODELS,
                                                                    per_model=chosen), indent=2))
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
