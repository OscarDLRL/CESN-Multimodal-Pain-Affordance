"""Baseline: fully connected network (MLP) trained end-to-end, same inputs and protocol as the CESN.

The CESN works on vectors (AE latents, joint angles, object positions); images are encoded/decoded by the
autoencoder. The MLP is the most generic learner on exactly those vectors.

Input at step t: the observations of the last W steps, flattened (zero-padded at the episode start):
z_dynamic (held between camera frames, every OBS_EVERY steps) and/or proprioception (angles + backward
differences when cfg.PROPRIO_VEL), plus the perceived XY of the three objects. Output: logits of the 6
(target object, speed) classes; the output at step t only uses observations <= t (decision after n
observations = output n-1, as for the CESN). 2 hidden layers of 256 ReLU units; AdamW lr 1e-3;
cross-entropy on every step 1..T_MAX, full batch.
Selection budget: window W {10, 30, 60} x epochs {100, 300} x weight decay {1e-3, 1e-2}, chosen jointly
with the detector tau/K by the same layout CV criterion as the CESN (0 false alarms, then detection,
then lead, then early accuracy). Test evaluated once.

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.experiments.baseline_mlp
"""
import json
import time

import numpy as np
import torch
from torch import nn

from CLEAVER_MM import config as cfg
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.cesn.model import csv_write
from CLEAVER_MM.experiments import early_decision_cv as E
from CLEAVER_MM.experiments.three_selection import perceived
from CLEAVER_MM.perception_three import ScenePerception

OUT = cfg.MM_RESULTS / "baseline_mlp"
T = E.T_MAX
HIDDEN, LR = 256, 1e-3
GRID = [dict(window=w, epochs=ep, wd=wd) for w in (10, 30, 60) for ep in (100, 300) for wd in (1e-3, 1e-2)]
TAUS, KS = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95], [2, 3, 5]
# 6 classes = object x speed class (speed class = fast / at or above the pain speed in the continuous task)
RULE = torch.tensor([[cfg.pain_rule(i, c) for c in (0, 1)] for i in range(len(cfg.ITEMS))]).bool().reshape(-1)


def tag(h):
    return f"w{h['window']}_ep{h['epochs']}_wd{h['wd']}"


def streams(d, xyn, mode):
    """(per-step observations [B, T, C], scene context [B, 6])."""
    parts = []
    if mm.MODES[mode]["v"]:
        idx = torch.arange(T, device=d["zn"].device)
        parts.append(d["zn"][:, (idx // cfg.OBS_EVERY) * cfg.OBS_EVERY])  # last camera frame <= t
    if mm.MODES[mode]["p"]:
        parts.append(d["qn"][:, :T])
    return torch.cat(parts, -1), xyn.reshape(len(d["keys"]), -1)


def windows(obs, ctx, w):
    """[B, T, C] -> [B, T, w*C + 6]: last w steps (oldest first), zero-padded, plus scene context."""
    B, _, C = obs.shape
    padded = torch.cat([obs.new_zeros(B, w - 1, C), obs], 1)
    win = padded.unfold(1, w, 1)                      # [B, T, C, w]
    win = win.permute(0, 1, 3, 2).reshape(B, T, w * C)
    return torch.cat([win, ctx[:, None].expand(B, T, ctx.shape[1])], -1)


class MLP(nn.Module):
    def __init__(self, f_in, n_cls=6):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(f_in, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, n_cls))

    def forward(self, x):  # [..., F] -> [..., n_cls]
        return self.net(x)


def train(x, y, h, seed=cfg.SEED):
    """x [B, T, F], y [B] -> trained model, seconds."""
    torch.manual_seed(seed)
    model = MLP(x.shape[-1]).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=h["wd"])
    X, Y = x.reshape(-1, x.shape[-1]), y.repeat_interleave(x.shape[1])
    if x.is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(h["epochs"]):
        opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(X), Y).backward()
        opt.step()
    if x.is_cuda:
        torch.cuda.synchronize()
    return model.eval(), time.perf_counter() - t0


@torch.no_grad()
def scores(model, x):
    """joint class [B, T] and pain score P(pain) - P(safe) [B, T]."""
    p = model(x).softmax(-1)
    rule = RULE.to(p.device)
    return p.argmax(-1).cpu().numpy(), (p[..., rule].sum(-1) - p[..., ~rule].sum(-1)).cpu().numpy()


def online_eval(score, d, tau, k, step):
    rows = []
    for i in range(len(d["keys"])):
        run, alarm = 0, None
        for n in range(step, T + 1, step):
            run = run + 1 if score[i, n - 1] > tau else 0
            if run >= k:
                alarm = n
                break
        rows.append(dict(trajectory=d["keys"][i], item=int(d["item"][i]), moved=int(d["moved"][i]), speed=int(d["speed"][i]),
                         pain=int(d["label"][i]), contact=int(d["contact"][i]), alarm=alarm,
                         stopped=int(alarm is not None and alarm < d["contact"][i])))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5")
    lays = E.layouts_of(cfg.TRAIN + cfg.VALIDATION)
    collected, n_fits = {}, 0
    for held in E.folds(lays):
        rest = [l for l in lays if l not in held]
        tr, va = mm.split_pairs(rows, E.pairs_of(rest)), mm.split_pairs(rows, E.pairs_of(held))
        info = mm.normalize(tr, [tr, va], device)
        perc = ScenePerception.fit(E.pairs_of(rest))
        _, xt = perceived(tr, perc, info, device)
        _, xv = perceived(va, perc, info, device)
        y = torch.as_tensor(tr["item"] * 2 + tr["speed"], device=device)
        for mode in mm.MODES:
            (ot, ct), (ov, cv) = streams(tr, xt, mode), streams(va, xv, mode)
            for h in GRID:
                model, _ = train(windows(ot, ct, h["window"]), y, h)
                n_fits += 1
                cls, sc = scores(model, windows(ov, cv, h["window"]))
                c = collected.setdefault((mode, tag(h)), dict(cls=[], score=[], true=[], contact=[], pain=[], h=h))
                for key, v in (("cls", cls), ("score", sc), ("true", va["item"] * 2 + va["speed"]), ("contact", va["contact"]), ("pain", va["label"])):
                    c[key].append(v)
        print(f"fold {held} done", flush=True)
    best, acc_rows, det_rows = {}, [], []
    for (mode, name), c in collected.items():
        cls, sc = np.concatenate(c["cls"]), np.concatenate(c["score"])
        true, contact, pain = np.concatenate(c["true"]), np.concatenate(c["contact"]), np.concatenate(c["pain"])
        acc = 100 * (cls == true[:, None]).mean(0)
        early = float(np.mean([acc[n - 1] for n in (2, 3, 5, 10, 15, 20)]))
        acc_rows.append(dict(mode=mode, config=name, **{f"n{n}": acc[n - 1] for n in (2, 3, 5, 10, 15, 20, 30, 60, 120)}))
        det = E.detector(sc, contact, pain, TAUS, KS, cfg.OBS_EVERY if mode == "vision" else 1)
        det_rows += [dict(mode=mode, config=name, **r) for r in det]
        for r in det:
            key = (-r["false_alarm"], r["detect_in_time"], r["median_lead"] or 0, early)
            if mode not in best or key > best[mode][0]:
                best[mode] = (key, dict(config=name, h=c["h"], tau=r["tau"], k=r["k"], cv_detect=r["detect_in_time"],
                                        cv_false_alarm=r["false_alarm"], cv_early_acc=early,
                                        cv_acc={n: acc[n - 1] for n in (2, 3, 5, 10, 20, 30, 60)}))
    chosen = {mode: best[mode][1] for mode in mm.MODES}
    for mode, b in chosen.items():
        print(f"CV {mode:15s} chosen {b['config']} tau={b['tau']} K={b['k']}: detect {b['cv_detect']:.0f}% FA {b['cv_false_alarm']:.0f}% "
              f"| joint acc " + " ".join(f"{n}:{v:.0f}" for n, v in b["cv_acc"].items()), flush=True)
    csv_write(OUT / "accuracy_cv.csv", acc_rows)
    csv_write(OUT / "detector_cv.csv", det_rows)
    (OUT / "detector_selected.json").write_text(json.dumps(dict(per_mode=chosen, cv_fits=n_fits), indent=2))

    # ---- test, once
    tr = mm.split(rows, ["train", "validation"])
    te = mm.stack(mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents_interp.h5")) if cfg.TEST_RGB else mm.split(rows, ["test"])
    info = mm.normalize(tr, [tr, te], device)
    perc = ScenePerception.fit(cfg.TRAIN + cfg.VALIDATION)
    _, xt = perceived(tr, perc, info, device)
    _, xe = perceived(te, perc, info, device, cfg.TEST_RGB or cfg.RGB)
    y = torch.as_tensor(tr["item"] * 2 + tr["speed"], device=device)
    hist, online = [], []
    for mode in mm.MODES:
        h = chosen[mode]["h"]
        model, _ = train(windows(*streams(tr, xt, mode), h["window"]), y, h)
        cls, sc = scores(model, windows(*streams(te, xe, mode), h["window"]))
        for n in (1, 2, 3, 5, 10, 20, 45, 90, 150):
            ok = cls[:, n - 1] == te["item"] * 2 + te["speed"]
            row = dict(mode=mode, frames=n, joint_acc=100 * ok.mean())
            if (te["moved"] >= 0).all():
                row.update(joint_acc_target_moved=100 * ok[te["moved"] == 1].mean(), joint_acc_target_anchor=100 * ok[te["moved"] == 0].mean())
            hist.append(row)
        on = online_eval(sc, te, chosen[mode]["tau"], chosen[mode]["k"], cfg.OBS_EVERY if mode == "vision" else 1)
        online += [dict(mode=mode, **r) for r in on]
        p, s = [r for r in on if r["pain"]], [r for r in on if not r["pain"]]
        fast = [r["alarm"] for r in p if r["speed"] == 1 and r["alarm"] is not None]
        extra = ""
        if (te["moved"] >= 0).all():
            extra = " | moved {:.1f}% anchor {:.1f}%".format(100 * np.mean([r["stopped"] for r in p if r["moved"] == 1]),
                                                             100 * np.mean([r["stopped"] for r in p if r["moved"] == 0]))
        print(f"TEST {mode:15s} joint acc " + " ".join(f"{q['frames']}:{q['joint_acc']:.0f}" for q in hist if q["mode"] == mode)
              + f" | stopped in time {100 * np.mean([r['stopped'] for r in p]):.1f}% false alarms "
              f"{100 * np.mean([r['alarm'] is not None for r in s]):.1f}% alarm fast {np.median(fast) if fast else None}{extra}", flush=True)
    csv_write(OUT / "history.csv", hist)
    csv_write(OUT / "online.csv", online)


if __name__ == "__main__":
    main()
