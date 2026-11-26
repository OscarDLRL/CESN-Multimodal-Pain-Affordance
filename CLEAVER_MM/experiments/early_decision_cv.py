"""Early, reliable pain decisions: diagnosis + candidates, by leave-one-layout-out CV (train+validation).

Test is never touched here. For every held-out layout the CESN is fitted on the other layouts.

Decision signals, all causal (step t only uses observations before t):
  gen     generative inversion: cumulative prefix loss of the 6 (target, speed) hypotheses; one full-length
          run per hypothesis gives the loss of every prefix (cumulative sums), identical to re-running.
  disc    discriminative readout: same reservoir driven by the observations under a hypothesis-free context
          [z_static, XY of the three objects]; ridge readout r_t -> one-hot (target, speed).
Pain score per step: gen = (min safe loss - min pain loss) / sum; disc = P(pain) - P(safe).
Online detector: alarm when score > tau for K consecutive decisions. Reported per (signal, tau, K):
detection in time, false alarms, median lead, and joint accuracy vs step.

    CLEAVER_MM_TASK=three python -m CLEAVER_MM.experiments.early_decision_cv
"""
import json

import numpy as np
import torch

from CLEAVER_MM import config as cfg
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.cesn.model import csv_write
from CLEAVER_MM.experiments.three_selection import perceived
from CLEAVER_MM.perception_three import ScenePerception

OUT = cfg.MM_RESULTS / "early_decision"
T_MAX = cfg.DECISION_HORIZON
NV, NP = mm.NV, mm.NP
# Reservoir warm-up (10/30/60 steps with context + first observation held before t=0, in fit and
# inference) was tried and HURT: vision+proprio joint accuracy at 10 steps 75% -> 59-60% (CV).
# The discriminative readout was tried (ridge 10..1e5, with and without context): target accuracy stays
# at chance under leave-one-layout-out CV (a linear readout cannot map "moves towards wherever object X
# is"), speed only after 30-60 steps. Kept for reference, off by default.
DISC = False
SIGNAL = "white"  # the detector frozen for evaluation (whitened generative inversion)
W_VISION = [0.1, 0.25, 0.5, 0.75]  # fusion weight of the vision loss (vision + proprio), chosen by CV
# Continuous speed only: the margin score compares neighbouring grid speeds across the pain threshold
# (near-zero margin even when the estimated speed is far above it: brick stopped 50% on validation), so
# the posterior score is added as a candidate, its temperature chosen by the same CV.
TEMPS = [0.01, 0.03, 0.1, 0.3, 1.0]
RULE = mm.hyp_rule("cpu").numpy()  # [I, S] pain under each (object, speed) hypothesis


def layouts_of(pairs):
    return sorted({p // 3 for p in pairs}) if cfg.TASK == "three" else sorted(set(pairs))


def pairs_of(layouts):
    return [3 * l + s for l in layouts for s in range(3)] if cfg.TASK == "three" else list(layouts)


def folds(lays):
    """three: leave one layout out (7 folds). dense: 6 groups of consecutive layout ids (each group has
    two layouts per robot start, since starts cycle R2, R5, R8)."""
    return [[l] for l in lays] if cfg.TASK == "three" else [lays[6 * i:6 * i + 6] for i in range(len(lays) // 6)]


@torch.no_grad()
def residual_var(m, d, xyn_true, mode, T=T_MAX, floor=1e-3):
    """Per-step, per-dimension residual variance of the CESN on TRAIN under the true hypothesis
    (same observation schedule as the decision) -> [T, NV+NP]."""
    c = m.context(torch.as_tensor(d["item"], device=m.device), mm.true_speed(d, m.device), d["static_n"], xyn_true)
    obs_v, obs_p = mm.MODES[mode]["v"], mm.MODES[mode]["p"]
    y = m.run(c, T, d["zn"][:, :T] if obs_v else None, d["qn"][:, :T] if obs_p else None, cfg.OBS_EVERY, 1)
    r2 = (y - torch.cat([d["zn"][:, :T], d["qn"][:, :T]], -1)).square().mean(0)
    return r2.clamp(min=floor)


@torch.no_grad()
def gen_parts(m, d, xyn, mode, T=T_MAX, var=None):
    """Per-modality cumulative prefix losses (vision, proprio; None if not observed), each [I*2*B, T].
    var [T, NV+NP]: if given, squared errors are divided by it (whitened, likelihood-like)."""
    B, I = len(d["keys"]), len(cfg.ITEMS)
    hyps = mm.speed_hyps(m.device)
    S = len(hyps)
    item = torch.arange(I, device=m.device).repeat_interleave(S * B)
    sp = hyps.repeat_interleave(B).repeat(I)
    xy = xyn.permute(1, 0, 2).repeat_interleave(S, 0).reshape(-1, 2)
    c = m.context(item, sp, d["static_n"].repeat(S * I, 1), xy)
    obs_v, obs_p = mm.MODES[mode]["v"], mm.MODES[mode]["p"]
    zo = d["zn"][:, :T].repeat(S * I, 1, 1)
    qo = d["qn"][:, :T].repeat(S * I, 1, 1)
    y = m.run(c, T, zo if obs_v else None, qo if obs_p else None, cfg.OBS_EVERY, 1)
    t = torch.arange(T, device=m.device)
    w = (1 / var) if var is not None else torch.ones(T, NV + NP, device=m.device)
    ev = ep = None
    if obs_v:
        seen = (t % cfg.OBS_EVERY == 0).float()
        ev = (((y[:, :, :NV] - zo).square() * w[:, :NV]).mean(2) * seen).cumsum(1) / seen.cumsum(0).clamp(min=1)
    if obs_p:
        ep = ((y[:, :, NV:] - qo).square() * w[:, NV:]).mean(2).cumsum(1) / (t + 1).float()
    return ev, ep, (I, S, B, T)


def combine(parts, w_v=0.5):
    """[B, T, I, 2] prefix losses; with both modalities: w_v * vision + (1 - w_v) * proprio."""
    ev, ep, (I, S, B, T) = parts
    loss = ep if ev is None else ev if ep is None else w_v * ev + (1 - w_v) * ep
    return loss.view(I, S, B, T).permute(2, 3, 0, 1)


def gen_losses(m, d, xyn, mode, T=T_MAX, var=None, w_v=0.5):
    """[B, T, I, 2] prefix losses for every prefix length n = 1..T (index n-1)."""
    return combine(gen_parts(m, d, xyn, mode, T, var), w_v)


def gen_score(L, temp=None):
    """[B, T, I, S] -> joint class [B, T] (object * 2 + speed class), pain score [B, T].
    temp None: margin score (best safe vs best painful hypothesis). temp > 0: posterior score
    P(pain) - P(safe) with P(h) proportional to exp(-L_h / temp) over all hypotheses; needed when
    neighbouring hypotheses straddle the pain threshold (continuous speed grid)."""
    B, T, I, S = L.shape
    flat = L.reshape(B, T, -1)
    rule = torch.as_tensor(RULE.reshape(-1), device=L.device)
    best = flat.argmin(-1).cpu().numpy()
    if temp is None:
        lp, ls = flat[..., rule].min(-1).values, flat[..., ~rule].min(-1).values
        score = (ls - lp) / (ls + lp + 1e-12)
    else:
        p = torch.softmax(-(flat - flat.min(-1, keepdim=True).values) / temp, -1)
        score = p[..., rule].sum(-1) - p[..., ~rule].sum(-1)
    return (best // S) * 2 + mm.speed_class(best % S), score.cpu().numpy()


def parse_signal(name):
    """'white', 'white_wv0.1', 'white_wv0.1_T0.03' -> (w_v, temp)."""
    w_v, temp = 0.5, None
    for part in name.split("_")[1:]:
        if part.startswith("wv"):
            w_v = float(part[2:])
        elif part.startswith("T"):
            temp = float(part[1:])
    return w_v, temp


def gen_speed(L):
    """[B, T, I, S] -> estimated speed [B, T] in cm/s (continuous task) of the best hypothesis."""
    B, T, I, S = L.shape
    return mm.speed_grid_cms()[(L.reshape(B, T, -1).argmin(-1) % S).cpu().numpy()]


class Discriminative:
    """Reservoir of an MMCESN driven by the observations with a hypothesis-free context."""

    def __init__(self, m, ridge=1.0):
        rng = np.random.default_rng(cfg.SEED + 1)
        self.m, self.ridge = m, ridge
        self.Win = torch.tensor(rng.uniform(-0.5, 0.5, (cfg.STATIC_LATENT_DIM + 2 * len(cfg.ITEMS), m.n)).astype(np.float32),
                                device=m.device)

    @torch.no_grad()
    def states(self, d, xyn, mode, T=T_MAX):
        m = self.m
        B = len(d["keys"])
        base = torch.cat([d["static_n"], xyn.reshape(B, -1)], -1) @ self.Win + m.bias
        r = base.new_zeros(B, m.n)
        pv, pp = base.new_zeros(B, NV), base.new_zeros(B, NP)
        out = []
        for t in range(T):
            r = (1 - m.leak) * r + m.leak * torch.tanh(base + r @ m.W + pv @ m.Wv + pp @ m.Wp)
            out.append(r)
            if mm.MODES[mode]["v"] and t % cfg.OBS_EVERY == 0:
                pv = d["zn"][:, t]          # sample and hold between camera frames
            if mm.MODES[mode]["p"]:
                pp = d["qn"][:, t]
        return torch.stack(out, 1)  # r_t has seen observations < t (causal, like the generative run)

    def fit(self, d, xyn, mode):
        R = self.states(d, xyn, mode)
        B, T, n = R.shape
        X = torch.cat([R.new_ones(B, T, 1), R], -1).reshape(-1, n + 1).double()
        y = torch.as_tensor(d["item"] * 2 + d["speed"], device=R.device).repeat_interleave(T)
        Y = torch.nn.functional.one_hot(y, 2 * len(cfg.ITEMS)).double()
        G = X.T @ X
        G.diagonal().add_(self.ridge * len(X) / 1000)
        self.Wout = torch.linalg.solve(G, X.T @ Y).float()

    def predict(self, d, xyn, mode):
        R = self.states(d, xyn, mode)
        P = torch.cat([R.new_ones(*R.shape[:2], 1), R], -1) @ self.Wout  # [B, T, 6]
        rule = torch.as_tensor(RULE.reshape(-1), device=P.device)
        score = P[..., rule].sum(-1) - P[..., ~rule].sum(-1)
        return P.argmax(-1).cpu().numpy(), score.cpu().numpy()


def detector(score, contact, pain, taus, ks, step):
    """score [B, T]; decisions every `step` steps from step `step` on (as in the evaluation)."""
    idx = np.arange(step, T_MAX + 1, step)  # decision after observing n steps -> score[:, n-1]
    rows = []
    for tau in taus:
        for k in ks:
            alarms = []
            for b in range(len(score)):
                run, alarm = 0, None
                for n in idx:
                    run = run + 1 if score[b, n - 1] > tau else 0
                    if run >= k:
                        alarm = n
                        break
                alarms.append(alarm)
            ok = np.array([a is not None and a < c for a, c in zip(alarms, contact)])
            fa = np.array([a is not None for a in alarms])
            lead = [c - a for a, c, p in zip(alarms, contact, pain) if p and a is not None and a < c]
            rows.append(dict(tau=tau, k=k, detect_in_time=100 * ok[pain == 1].mean(), false_alarm=100 * fa[pain == 0].mean(),
                             median_lead=float(np.median(lead)) if lead else None,
                             median_alarm_fast_pain=float(np.median([a for a, p, c in zip(alarms, pain, contact)
                                                                      if p and a is not None and c < 100] or [np.nan]))))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    sel = json.loads((cfg.MM_RESULTS / "selection.json").read_text())["selected"]
    rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5")
    lays = layouts_of(cfg.TRAIN + cfg.VALIDATION)
    collected = {}
    for held in folds(lays):
        rest = [l for l in lays if l not in held]
        tr = mm.split_pairs(rows, pairs_of(rest))
        va = mm.split_pairs(rows, pairs_of(held))
        info = mm.normalize(tr, [tr, va], device)
        perc = ScenePerception.fit(pairs_of(rest))
        _, xyn_tr = perceived(tr, perc, info, device)
        _, xyn_va = perceived(va, perc, info, device)
        m = mm.MMCESN(device, leak=sel["leak"], gain_p=sel["gain_p"], gain_v=sel["gain_v"])
        m.fit(tr)
        xyn_tr_true = xyn_tr[torch.arange(len(tr["keys"])), torch.as_tensor(tr["item"], device=device)]
        for mode in mm.MODES:
            cls_g, sc_g = gen_score(gen_losses(m, va, xyn_va, mode))
            parts = gen_parts(m, va, xyn_va, mode, var=residual_var(m, tr, xyn_tr_true, mode))
            signals = [("gen", cls_g, sc_g), ("white", *gen_score(combine(parts)))]
            if mode == "vision+proprio":  # fusion weight of vision, chosen by this CV
                signals += [(f"white_wv{w}", *gen_score(combine(parts, w))) for w in W_VISION if w != 0.5]
            if cfg.CONTINUOUS_SPEED:  # posterior score, temperature chosen by this CV
                for w in (W_VISION if mode == "vision+proprio" else [0.5]):
                    L = combine(parts, w)
                    signals += [(f"white_wv{w}_T{t}", *gen_score(L, t)) for t in TEMPS]
            if DISC:
                dsc = Discriminative(m)
                dsc.fit(tr, xyn_tr, mode)
                signals.append(("disc", *dsc.predict(va, xyn_va, mode)))
            for name, cls, sc in signals:
                c = collected.setdefault((name, mode), dict(cls=[], score=[], true=[], contact=[], pain=[]))
                c["cls"].append(cls)
                c["score"].append(sc)
                c["true"].append(va["item"] * 2 + va["speed"])
                c["contact"].append(va["contact"])
                c["pain"].append(va["label"])
        print(f"fold layouts {held} done", flush=True)
        del m
    acc_rows, det_rows = [], []
    for (name, mode), c in collected.items():
        cls, sc = np.concatenate(c["cls"]), np.concatenate(c["score"])
        true, contact, pain = np.concatenate(c["true"]), np.concatenate(c["contact"]), np.concatenate(c["pain"])
        acc = 100 * (cls == true[:, None]).mean(0)
        acc_rows.append(dict(signal=name, mode=mode, **{f"n{n}": acc[n - 1] for n in (2, 3, 5, 10, 15, 20, 30, 60, 120)}))
        safe = sc[pain == 0]
        print(f"{name:4s} {mode:15s} joint acc n2..120: " + " ".join(f"{n}:{acc[n - 1]:.0f}" for n in (2, 3, 5, 10, 15, 20, 30, 60, 120))
              + f" | max SAFE score at n=2,5,10,20: " + " ".join(f"{safe[:, n - 1].max():+.2f}" for n in (2, 5, 10, 20)), flush=True)
        step = cfg.OBS_EVERY if mode == "vision" else 1
        taus = ([0.0, 0.2, 0.4, 0.6] if name == "disc" else [0.0, 0.2, 0.4, 0.6, 0.8, 0.9] if "_T" in name
                else [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        for r in detector(sc, contact, pain, taus, [2, 3, 5], step):
            det_rows.append(dict(signal=name, mode=mode, **r))
    csv_write(OUT / "accuracy_cv.csv", acc_rows)
    csv_write(OUT / "detector_cv.csv", det_rows)
    chosen = {}
    print("\nDETECTOR (CV, all held-out layouts): best per signal/mode with false alarms == 0, then max detection")
    for name in sorted({k[0] for k in collected}):
        for mode in mm.MODES:
            cand = [r for r in det_rows if r["signal"] == name and r["mode"] == mode]
            if not cand:
                continue
            cur = next((r for r in cand if r["tau"] == cfg.DETECT_TAU and r["k"] == cfg.DETECT_CONSECUTIVE), None)
            ok = sorted([r for r in cand if r["false_alarm"] == 0], key=lambda r: (-r["detect_in_time"], -(r["median_lead"] or 0)))
            b = ok[0] if ok else min(cand, key=lambda r: (r["false_alarm"], -r["detect_in_time"]))
            if cur:
                print(f"  {name:4s} {mode:15s} current tau={cfg.DETECT_TAU} K={cfg.DETECT_CONSECUTIVE}: detect {cur['detect_in_time']:.0f}% "
                      f"FA {cur['false_alarm']:.0f}%")
            print(f"  {name:4s} {mode:15s} best tau={b['tau']} K={b['k']}: detect {b['detect_in_time']:.0f}% FA {b['false_alarm']:.0f}% "
                  f"lead {b['median_lead']} | fast-pain alarm step {b['median_alarm_fast_pain']}", flush=True)
    early = {(r["signal"], r["mode"]): np.mean([r[f"n{n}"] for n in (2, 3, 5, 10, 15, 20)]) for r in acc_rows}
    for mode in mm.MODES:
        cand = [r for r in det_rows if r["mode"] == mode and (r["signal"] == SIGNAL or r["signal"].startswith(SIGNAL + "_wv"))]
        ok = [r for r in cand if r["false_alarm"] == 0] or cand
        b = max(ok, key=lambda r: (-r["false_alarm"], r["detect_in_time"], r["median_lead"] or 0, early[(r["signal"], mode)]))
        w_v, temp = parse_signal(b["signal"])
        chosen[mode] = dict(tau=b["tau"], k=b["k"], w_v=w_v, temp=temp, cv_detect=b["detect_in_time"], cv_false_alarm=b["false_alarm"],
                            cv_lead=b["median_lead"], cv_early_acc=early[(b["signal"], mode)])
        print(f"CHOSEN {mode:15s} w_v={w_v} temp={temp} tau={b['tau']} K={b['k']}: detect {b['detect_in_time']:.0f}% FA {b['false_alarm']:.0f}% "
              f"lead {b['median_lead']} | early joint acc (n2..20) {early[(b['signal'], mode)]:.1f}%", flush=True)
    (OUT / "detector_selected.json").write_text(json.dumps(dict(
        signal=SIGNAL, per_mode=chosen, criterion="leave-one-layout-out CV on train+validation: false alarms == 0, "
        "then max detection in time, then max lead, then early accuracy; whitened likelihood; vision+proprio fusion "
        "weight w_v (and, continuous speed only, posterior-score temperature) chosen by the same criterion"), indent=2))
    print("saved", OUT / "detector_selected.json", flush=True)


if __name__ == "__main__":
    main()
