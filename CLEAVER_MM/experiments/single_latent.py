"""Single shared latent CESN (DMBN-style), run ALONGSIDE the reported two-channel model (nothing replaced).

The reported CESN has two feedback channels (vision z_v, proprioception q). Here the reservoir has ONE channel:
the shared latent z of the DMBN-style AE (CLEAVER_MM/autoencoder/shared.py), where

    z_v = E_v(frame)     z_p = E_p(joints)     both decoded by the same image and joint decoders.

    input at step t     both sensors observed -> 0.5 (z_v + z_p)   (DMBN test-time blend)
                        one sensor            -> its own encoding
                        none (between frames) -> the CESN's own prediction z_hat
    readout             [1, context, r] -> z_hat (128), ONE vector; joints = joint decoder(z_hat)
    training (ridge)    teacher forced three times per episode, as DMBN's modality blending:
                        input z_v (vision only), z_p (joints only), a z_v + (1 - a) z_p with a ~ U(0, 1)
                        per step; target = 0.5 (z_v + z_p).

So that the unchanged study code (selection, layout-CV detector, test evaluation, mirror) runs on it, the
model is an adapter with the MMCESN interface: the "proprio" channel of the data carries z_p (normalised with
the SAME mean / scale as z_v) and the output z_hat is returned twice, [z_hat, z_hat], so the vision loss
compares it with z_v and the proprio loss with z_p. Selection grid: leak x gain_p, gain_p = the gain of the
single channel. The "extras" stage adds what the study code cannot measure: alignment of z_v and z_p, and the
joint ANGLES decoded from the CESN's vision-only prediction (the DMBN mirror pathway through the CESN).

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.experiments.single_latent shared_dense selection detector evaluation extras
-> CLEAVER_MM/outputs/final/<MM_OUT>_<run>_single/results/
"""
import json
import sys

import h5py
import numpy as np
import torch

from CLEAVER_MM import config as cfg

RUN, STAGES = sys.argv[1], sys.argv[2:]
cfg.AE_RUN = RUN
cfg.PROPRIO_DIM = cfg.DYNAMIC_LATENT_DIM  # the proprio channel now carries z_p = E_p(q)
BASE_RESULTS = cfg.OUT / "final" / f"{cfg.MM_OUT.name}_{RUN}_single" / "results"
cfg.MM_RESULTS = BASE_RESULTS
# Q2 variants, each in its own folder (the seed-42 clean results are never overwritten):
#   CLEAVER_MM_SEED=s           reservoir seed s (selection and detector re-run for it)
#   CLEAVER_MM_JOINT_NOISE=x    Gaussian noise of s.d. x rad on the recorded joint ANGLES of the test sets, before
#                               the joint encoder; model, selection and detector are the clean seed-42 ones
import os  # noqa: E402
import shutil  # noqa: E402

JOINT_NOISE = float(os.environ.get("CLEAVER_MM_JOINT_NOISE", "0"))
if cfg.SEED != 42:
    cfg.MM_RESULTS = BASE_RESULTS / "seeds" / f"seed{cfg.SEED}"
if JOINT_NOISE > 0:
    cfg.MM_RESULTS = BASE_RESULTS / "noise" / f"sigma{1000 * JOINT_NOISE:g}mrad"
    (cfg.MM_RESULTS / "early_decision").mkdir(parents=True, exist_ok=True)
    for f in ("selection.json", "early_decision/detector_selected.json"):
        shutil.copy(BASE_RESULTS / f, cfg.MM_RESULTS / f)
cfg.MM_RESULTS.mkdir(parents=True, exist_ok=True)

from CLEAVER_MM.autoencoder import shared  # noqa: E402
from CLEAVER_MM.cesn import multimodal as mm  # noqa: E402

assert mm.NP == mm.NV, "config patch must precede the import of multimodal"
NV, NJ = mm.NV, shared.NJ
AE, CK = shared.load_shared(RUN)
QM, QS = np.asarray(CK["q_mean"], np.float32), np.asarray(CK["q_std"], np.float32)
ANGLES = {}  # (file name, trajectory key) -> raw joint angles [T, 7]
_load, _normalize, _MMCESN = mm.load, mm.normalize, mm.MMCESN


DQ = CK.get("dq_std")


@torch.no_grad()
def encode_joints(angles):
    a = torch.as_tensor(shared.joint_input((angles - QM) / QS, DQ), device="cuda")
    return AE.joint_encoder(a).float().cpu().numpy()


_NOISE_RNG = np.random.default_rng(0)


def load(path):
    """Same rows as mm.load; q := z_p = E_p(joint angles) of the recorded own joints (noisy angles on the test
    sets when CLEAVER_MM_JOINT_NOISE is set)."""
    rows = _load(path)
    with h5py.File(path, "r") as f:
        for r in rows:
            ang = np.asarray(f[r["key"]]["qpos"], np.float32)[:, :NJ]
            if JOINT_NOISE > 0 and path.name != "latents.h5":
                ang = ang + _NOISE_RNG.normal(0, JOINT_NOISE, ang.shape).astype(np.float32)
            ANGLES[(path.name, r["key"])] = ang
            r["q"] = encode_joints(ang)
    return rows


def normalize(tr, sets, device):
    """z_v as before; z_p with the SAME mean and scalar scale, so the two encodings stay comparable."""
    info = _normalize(tr, sets, device)
    zm, zs = info["z_mean"], info["z_scale"]
    for d in sets:
        d["qn"] = torch.as_tensor((d["q"] - zm) / zs, dtype=torch.float32, device=device)
    info["q_mean"], info["q_scale"] = zm, np.full(NV, zs)
    return info


class SingleLatentCESN:
    """One reservoir, one shared-latent feedback channel. MMCESN interface (see module docstring)."""

    def __init__(self, device, n=cfg.RESERVOIR_SIZE, radius=cfg.SPECTRAL_RADIUS, leak=cfg.LEAK_RATE,
                 gain_v=cfg.FEEDBACK_GAIN, gain_p=cfg.FEEDBACK_GAIN, seed=cfg.SEED):
        base = _MMCESN(device, n=n, radius=radius, leak=leak, gain_v=gain_p, gain_p=gain_p, seed=seed)
        self.W, self.Win, self.bias, self.Wz = base.W, base.Win, base.bias, base.Wv  # same random draw as MMCESN
        self.C, self.n, self.leak, self.device, self.D = base.C, n, leak, device, base.D
        self.context, self._ctx_out = base.context, base._ctx_out
        self.readout = None

    def _start(self, c):
        B = len(c)
        return c.new_zeros(B, self.n), c @ self.Win + self.bias, torch.cat([c.new_ones(B, 1), self._ctx_out(c)], -1)

    def run(self, c, T, zobs=None, qobs=None, every_v=1, every_p=1, collect=False):
        r, base, co = self._start(c)
        p = c.new_zeros(len(c), NV)
        out = []
        for t in range(T):
            r = (1 - self.leak) * r + self.leak * torch.tanh(base + r @ self.W + p @ self.Wz)
            f = torch.cat([co, r], -1)
            y = f @ self.readout
            out.append(torch.cat([y, y], -1))
            sv = zobs is not None and t < zobs.shape[1] and t % every_v == 0
            sp = qobs is not None and t < qobs.shape[1] and t % every_p == 0
            p = 0.5 * (zobs[:, t] + qobs[:, t]) if sv and sp else zobs[:, t] if sv else qobs[:, t] if sp else y
        return torch.stack(out, 1)

    def _states(self, c, inp):
        r, base, co = self._start(c)
        p = c.new_zeros(len(c), NV)
        out = []
        for t in range(inp.shape[1]):
            r = (1 - self.leak) * r + self.leak * torch.tanh(base + r @ self.W + p @ self.Wz)
            out.append(torch.cat([co, r], -1))
            p = inp[:, t]
        return torch.stack(out, 1)

    @torch.no_grad()
    def fit(self, d, ridge=cfg.RIDGE):
        c = self.context(torch.as_tensor(d["item"], device=self.device), mm.true_speed(d, self.device), d["static_n"], d["xyn"])
        zv, zp = d["zn"], d["qn"]
        Y = 0.5 * (zv + zp)
        G = torch.zeros(self.D, self.D, device=self.device, dtype=torch.float64)
        H = torch.zeros(self.D, NV, device=self.device, dtype=torch.float64)
        gen = torch.Generator(device=self.device).manual_seed(cfg.SEED)
        for i in range(0, len(Y), 8):
            s = slice(i, i + 8)
            a = torch.rand(*zv[s].shape[:2], 1, device=self.device, generator=gen)
            for inp in (zv[s], zp[s], a * zv[s] + (1 - a) * zp[s]):
                f = self._states(c[s], inp).reshape(-1, self.D).double()
                G += f.T @ f
                H += f.T @ Y[s].reshape(-1, NV).double()
        G.diagonal().add_(ridge)
        G[0, 0] -= ridge
        self.readout = torch.linalg.solve(G, H).float()


mm.load, mm.normalize, mm.MMCESN = load, normalize, SingleLatentCESN


# ------------------------------------------------------------------ extras
@torch.no_grad()
def decode_angles(zn, info):
    """normalised shared latent [..., 128] -> normalised joint angles [..., 7] (the shared AE's units)."""
    z = zn * float(info["z_scale"]) + torch.as_tensor(info["z_mean"], dtype=torch.float32, device=zn.device)
    return AE.joint_decoder(z).float()


def extras():
    from CLEAVER_MM.experiments.three_evaluation import PRED_FROM
    from CLEAVER_MM.experiments.three_selection import perceived
    from CLEAVER_MM.perception_three import ScenePerception
    device = torch.device("cuda")
    sel = json.loads((cfg.MM_RESULTS / "selection.json").read_text())["selected"]
    ae_dir = cfg.OUT / "autoencoder" / RUN
    tr = mm.split(mm.load(ae_dir / "latents.h5"), ["train", "validation"])
    te = mm.stack(mm.load(ae_dir / "latents_interp.h5"))
    info = mm.normalize(tr, [tr, te], device)
    out = {}
    # 1. alignment of the two encodings of the same instant (normalised units)
    for name, d in (("fit", tr), ("test", te)):
        gap = (d["zn"] - d["qn"]).square().sum(-1).mean().sqrt()
        spread = (d["zn"] - d["zn"].mean((0, 1))).square().sum(-1).mean().sqrt()
        # does z_v land nearer its own z_p than other instants' z_p? (per-frame retrieval inside each episode set)
        zv, zp = d["zn"][:, ::5].reshape(-1, NV), d["qn"][:, ::5].reshape(-1, NV)
        hit = (torch.cdist(zv, zp).argmin(1) == torch.arange(len(zv), device=device)).float().mean()
        out[f"alignment_{name}"] = dict(gap_rms=float(gap), zv_spread_rms=float(spread), gap_over_spread=float(gap / spread),
                                        zv_to_own_zp_retrieval_pct=100 * float(hit))
    # 2. joint angles decoded from the CESN prediction, per observed modality (inferred hypothesis, then free run)
    m = mm.MMCESN(device, leak=sel["leak"], gain_p=sel["gain_p"], gain_v=sel["gain_v"])
    m.fit(tr)
    perc = ScenePerception.fit(cfg.TRAIN + cfg.VALIDATION)
    _, xyn = perceived(te, perc, info, device, cfg.TEST_RGB or cfg.RGB)
    ang_true = torch.as_tensor(np.stack([(ANGLES[("latents_interp.h5", k)] - QM) / QS for k in te["keys"]]), device=device)
    ang_fit = np.stack([(ANGLES[("latents.h5", k)] - QM) / QS for k in tr["keys"]])
    mean_ang = torch.as_tensor(ang_fit.mean(0), device=device)
    T = cfg.SEQ_LEN
    rows = []
    for mode in mm.MODES:
        L = mm.hypothesis_losses(m, te, xyn, PRED_FROM, mode)
        it, _, _, _ = mm.decide(L)
        it_t = torch.as_tensor(it, device=device)
        c = m.context(it_t, mm.best_speed_context(L), te["static_n"], xyn[torch.arange(len(it)), it_t])
        y = m.run(c, T, te["zn"][:, :PRED_FROM] if mm.MODES[mode]["v"] else None,
                  te["qn"][:, :PRED_FROM] if mm.MODES[mode]["p"] else None, cfg.OBS_EVERY, 1)[:, :, :NV]
        ang = decode_angles(y, info)
        for wname, s, e in (("observed window", 0, PRED_FROM), ("future", PRED_FROM, T), ("all", 0, T)):
            rows.append(dict(observed=mode, window=wname,
                             angle_nrmse=float((ang[:, s:e] - ang_true[:, s:e]).square().mean().sqrt()),
                             context_free_mean=float((mean_ang[None, s:e] - ang_true[:, s:e]).square().mean().sqrt()),
                             ae_ceiling_decode_true_zv=float((decode_angles(te["zn"][:, s:e], info) - ang_true[:, s:e]).square().mean().sqrt())))
            print(f"ANGLES from CESN, observed {mode:15s} {wname:16s} NRMSE {rows[-1]['angle_nrmse']:.3f} "
                  f"(context-free mean {rows[-1]['context_free_mean']:.3f}, AE decode of true z_v {rows[-1]['ae_ceiling_decode_true_zv']:.3f})",
                  flush=True)
    out["decoded_angles"] = rows
    out["selection"] = sel
    (cfg.MM_RESULTS / "single_latent_extras.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k.startswith("alignment")}, indent=2), flush=True)


# ------------------------------------------------------------------ sensor failures (Q2)
T_FAIL = 5
FAULTS = ("camera_frozen", "camera_noise", "joints_frozen", "joints_noise")


@torch.no_grad()
def _fault_losses(m, d, xyn, var, Z, Q, v_until, p_until, w_v, T):
    """Whitened prefix losses [B, T, I, S] when vision is observed before v_until (every 5 steps) and the
    joints before p_until; afterwards the CESN feeds back its own prediction and the modality leaves the loss."""
    from CLEAVER_MM.experiments import early_decision_cv as E
    B, I = len(d["keys"]), len(cfg.ITEMS)
    hyps = mm.speed_hyps(m.device)
    S = len(hyps)
    item = torch.arange(I, device=m.device).repeat_interleave(S * B)
    sp = hyps.repeat_interleave(B).repeat(I)
    xy = xyn.permute(1, 0, 2).repeat_interleave(S, 0).reshape(-1, 2)
    c = m.context(item, sp, d["static_n"].repeat(S * I, 1), xy)
    Zr, Qr = Z[:, :T].repeat(S * I, 1, 1), Q[:, :T].repeat(S * I, 1, 1)
    y = m.run(c, T, Zr[:, :v_until], Qr[:, :p_until], cfg.OBS_EVERY, 1)
    t = torch.arange(T, device=m.device)
    w = 1 / var[:T]
    sv = ((t % cfg.OBS_EVERY == 0) & (t < v_until)).float()
    spm = (t < p_until).float()
    ev = (((y[:, :, :NV] - Zr).square() * w[:, :NV]).mean(2) * sv).cumsum(1) / sv.cumsum(0).clamp(min=1)
    ep = (((y[:, :, NV:] - Qr).square() * w[:, NV:]).mean(2) * spm).cumsum(1) / spm.cumsum(0).clamp(min=1)
    L = w_v * ev + (1 - w_v) * ep
    return L.view(I, S, B, T).permute(2, 3, 0, 1)


def faults():
    """Sensor failure from step T_FAIL on (test, vision + joints), as experiments/single_reservoir_test:
    camera latent frozen / uniform noise +-1 (normalised); joint ANGLES frozen / Gaussian noise of one angle s.d.
    per joint (then encoded by E_p). Policies: naive (failed sensor fed as if it worked) and oracle (from the
    failure on, the failed modality is unobserved: own prediction fed back, out of the loss)."""
    from CLEAVER_MM.cesn.model import csv_write
    from CLEAVER_MM.experiments import early_decision_cv as E
    from CLEAVER_MM.experiments.three_selection import perceived
    from CLEAVER_MM.perception_three import ScenePerception
    device = torch.device("cuda")
    sel = json.loads((cfg.MM_RESULTS / "selection.json").read_text())["selected"]
    det = json.loads((cfg.MM_RESULTS / "early_decision" / "detector_selected.json").read_text())["per_mode"]["vision+proprio"]
    ae_dir = cfg.OUT / "autoencoder" / RUN
    tr = mm.split(mm.load(ae_dir / "latents.h5"), ["train", "validation"])
    te = mm.stack(mm.load(ae_dir / "latents_interp.h5"))
    info = mm.normalize(tr, [tr, te], device)
    m = mm.MMCESN(device, leak=sel["leak"], gain_p=sel["gain_p"], gain_v=sel["gain_v"])
    m.fit(tr)
    perc = ScenePerception.fit(cfg.TRAIN + cfg.VALIDATION)
    _, xyn = perceived(te, perc, info, device, cfg.TEST_RGB or cfg.RGB)
    _, xt = perceived(tr, perc, info, device)
    var = E.residual_var(m, tr, xt[torch.arange(len(tr["keys"])), torch.as_tensor(tr["item"], device=device)], "vision+proprio")
    T = E.T_MAX
    zm, zs = info["z_mean"], float(info["z_scale"])
    ang = np.stack([ANGLES[("latents_interp.h5", k)] for k in te["keys"]])
    g = torch.Generator(device=device).manual_seed(11)
    rng = np.random.default_rng(11)

    def zp(A):
        return torch.as_tensor(np.stack([(encode_joints(a) - zm) / zs for a in A]), dtype=torch.float32, device=device)

    rows = []
    for fault in FAULTS:
        Z, Q = te["zn"].clone(), te["qn"].clone()
        if fault == "camera_frozen":
            last = (T_FAIL - 1) // cfg.OBS_EVERY * cfg.OBS_EVERY
            Z[:, T_FAIL:] = Z[:, last:last + 1]
        elif fault == "camera_noise":
            Z[:, T_FAIL:] = 2 * torch.rand(Z[:, T_FAIL:].shape, generator=g, device=device) - 1
        else:
            A = ang.copy()
            if fault == "joints_frozen":
                A[:, T_FAIL:] = A[:, T_FAIL - 1:T_FAIL]
            else:
                A[:, T_FAIL:] += (rng.standard_normal(A[:, T_FAIL:].shape) * QS).astype(np.float32)
            Q = zp(A)
        cam = fault.startswith("camera")
        for policy in ("naive", "oracle"):
            v_until = T_FAIL if (policy == "oracle" and cam) else T
            p_until = T_FAIL if (policy == "oracle" and not cam) else T
            L = _fault_losses(m, te, xyn, var, Z, Q, v_until, p_until, det.get("w_v", 0.5), T)
            _, score = E.gen_score(L, det.get("temp"))
            alarms = []
            for i in range(len(te["keys"])):
                run, alarm = 0, None
                for n in range(1, T + 1):
                    run = run + 1 if score[i, n - 1] > det["tau"] else 0
                    if run >= det["k"]:
                        alarm = n
                        break
                alarms.append(alarm)
            pain, contact = te["label"], te["contact"]
            stopped = 100 * np.mean([a is not None and a < c for a, c, p in zip(alarms, contact, pain) if p])
            false = 100 * np.mean([a is not None for a, p in zip(alarms, pain) if not p])
            rows.append(dict(fault=fault, policy=policy, stopped_pct=float(stopped), false_alarm_pct=float(false)))
            print(f"FAULT {fault:14s} {policy:7s} stopped {stopped:5.1f}% false {false:4.1f}%", flush=True)
    csv_write(cfg.MM_RESULTS / "faults.csv", rows)
    print("saved", cfg.MM_RESULTS / "faults.csv", flush=True)


if __name__ == "__main__":
    from CLEAVER_MM.experiments import early_decision_cv, frames_needed, mirror_agent, three_evaluation, three_selection
    STEPS = {"selection": three_selection.main, "detector": early_decision_cv.main,
             "evaluation": three_evaluation.main, "mirror": mirror_agent.main, "extras": extras, "frames": frames_needed.main, "faults": faults}
    for s in STAGES:
        print(f"===== {s} ({RUN}, single latent) -> {cfg.MM_RESULTS}", flush=True)
        STEPS[s]()
