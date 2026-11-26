"""Two-modality Context ESN: vision (z_dynamic, 128) + proprioception (7 arm joints).

Context  c = [item one-hot (3), speed one-hot (2), z_static (128), object XY (2)]
Drive      = c @ Win + bias + r @ W + y_vis(t-1) @ Wv + y_prop(t-1) @ Wp
Readout    = [1, item, speed, XY, r] -> [z_dynamic(t), joints(t)]
Each modality has its own observation rate; on steps without an observation the
reservoir feeds back its own prediction for that modality (cross-modal filling).
Hyperparameters = CESN B (config.py), chosen on the single-modality task.
"""
import math

import h5py
import numpy as np
import torch
from scipy.sparse.linalg import eigs

from CLEAVER_MM import config as cfg

NV, NP = cfg.DYNAMIC_LATENT_DIM, cfg.PROPRIO_DIM


def proprio(q):
    """[T, 7] joint angles -> [T, NP]: angles, plus backward differences if cfg.PROPRIO_VEL."""
    if not cfg.PROPRIO_VEL:
        return q
    return np.concatenate([q, np.diff(q, axis=0, prepend=q[:1])], 1)


def load(path):
    rows = []
    with h5py.File(path, "r") as f:
        for k in sorted(x for x in f if x.startswith("trajectory_")):
            g = f[k]
            c = np.asarray(g["contact_impulses"])
            hit = np.flatnonzero(c.sum(1) > 1e-4)
            objs = np.asarray(g["objects_xy"], np.float32) if "objects_xy" in g else np.asarray(g["target_world"], np.float32)[None, :2]
            rows.append(dict(key=k, pair=int(g.attrs["pair_id"]), objects_xy=objs,
                             position=int(g.attrs["object_id"] if "object_id" in g.attrs else g.attrs["layout_id"]),
                             start=int(g.attrs["start_id"]), item=int(g.attrs["item_id"]),
                             speed=int(g.attrs["speed_id"]), label=int(g.attrs["pain_label"]),
                             static=np.asarray(g["z_static"], np.float32), z=np.asarray(g["z_dynamic"], np.float32),
                             q=proprio(np.asarray(g["qpos"], np.float32)[:, :7]), xy=np.asarray(g["target_world"], np.float32)[:2],
                             contact=int(hit[0]) if len(hit) else cfg.SEQ_LEN,
                             moved=int(g.attrs.get("target_is_moved", -1))))
    return rows


def stack(rows):
    d = {k: np.array([r[k] for r in rows]) for k in ("pair", "position", "start", "item", "speed", "label", "contact", "moved")}
    d.update(keys=[r["key"] for r in rows], static=np.stack([r["static"] for r in rows]),
             z=np.stack([r["z"] for r in rows]), q=np.stack([r["q"] for r in rows]), xy=np.stack([r["xy"] for r in rows]),
             objects_xy=np.stack([r["objects_xy"] for r in rows]))
    return d


def split(rows, parts):
    pairs = set().union(*[set(cfg.SPLIT[p]) for p in parts])
    return stack([r for r in rows if r["pair"] in pairs])


def normalize(tr, sets, device):
    s, z, q = tr["static"].astype(np.float64), tr["z"].astype(np.float64), tr["q"].astype(np.float64)
    sm = s.mean(0)
    ss = max(float(np.linalg.norm(s - sm, ord=2) / np.sqrt(len(s))), 1e-6)
    zm, zs = z.mean((0, 1)), max(float((z - z.mean((0, 1))).std()), 1e-6)
    qm, qs = q.mean((0, 1)), q.std((0, 1)) + 1e-6
    lo, hi = tr["xy"].min(0), tr["xy"].max(0)
    t = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)  # noqa: E731
    for d in sets:
        d["static_n"] = t((d["static"] - sm) / ss)
        d["zn"] = t((d["z"] - zm) / zs)
        d["qn"] = t((d["q"] - qm) / qs)
        d["xyn"] = t(2 * (d["xy"] - lo) / (hi - lo) - 1)
        d["objects_xyn"] = t(2 * (d["objects_xy"] - lo) / (hi - lo) - 1)
    return dict(static_mean=sm, static_scale=ss, z_mean=zm, z_scale=zs, q_mean=qm, q_scale=qs, lo=lo, hi=hi)


class MMCESN:
    def __init__(self, device, n=cfg.RESERVOIR_SIZE, radius=cfg.SPECTRAL_RADIUS, leak=cfg.LEAK_RATE,
                 gain_v=cfg.FEEDBACK_GAIN, gain_p=cfg.FEEDBACK_GAIN, seed=cfg.SEED):
        rng = np.random.default_rng(seed)
        w = rng.uniform(-1, 1, (n, n)).astype(np.float32)
        w *= rng.random((n, n)) < 0.05
        rad = float(np.max(np.abs(eigs(w, k=1, which="LM", v0=np.ones(n), tol=1e-5, maxiter=5000, return_eigenvectors=False))))
        self.C = len(cfg.ITEMS) + len(cfg.SPEEDS)
        T = lambda x: torch.tensor(x, device=device)  # noqa: E731
        self.W = T(w * radius / rad)
        self.Win = T(rng.uniform(-0.5, 0.5, (self.C + cfg.STATIC_LATENT_DIM + 2, n)).astype(np.float32))
        self.Wv = T(gain_v * rng.uniform(-0.5, 0.5, (NV, n)).astype(np.float32) / math.sqrt(NV))
        self.Wp = T(gain_p * rng.uniform(-0.5, 0.5, (NP, n)).astype(np.float32) / math.sqrt(NP))
        self.bias = T(rng.uniform(-0.1, 0.1, n).astype(np.float32))
        self.n, self.leak, self.device = n, leak, device
        self.D = 1 + self.C + 2 + n
        self.readout = None

    def context(self, item, speed, static_n, xyn):
        oh = torch.nn.functional.one_hot
        return torch.cat([oh(item.long(), len(cfg.ITEMS)).float(), oh(speed.long(), len(cfg.SPEEDS)).float(), static_n, xyn], -1)

    def _ctx_out(self, c):
        return torch.cat([c[:, :self.C], c[:, -2:]], -1)

    def run(self, c, T, zobs=None, qobs=None, every_v=1, every_p=1, collect=False):
        """Returns predictions [B, T, NV+NP] (or features if collect). Observation of a modality
        is used as feedback at step t when obs is given, t < len(obs) and t % every == 0."""
        B = len(c)
        r = c.new_zeros(B, self.n)
        pv, pp = c.new_zeros(B, NV), c.new_zeros(B, NP)
        base = c @ self.Win + self.bias
        co = torch.cat([c.new_ones(B, 1), self._ctx_out(c)], -1)
        out = []
        for t in range(T):
            r = (1 - self.leak) * r + self.leak * torch.tanh(base + r @ self.W + pv @ self.Wv + pp @ self.Wp)
            f = torch.cat([co, r], -1)
            if collect:
                out.append(f)
                y = None
            else:
                y = f @ self.readout
                out.append(y)
            sv = zobs is not None and t < zobs.shape[1] and t % every_v == 0
            sp = qobs is not None and t < qobs.shape[1] and t % every_p == 0
            pv = zobs[:, t] if sv else y[:, :NV]
            pp = qobs[:, t] if sp else y[:, NV:]
        return torch.stack(out, 1)

    @torch.no_grad()
    def fit(self, d, ridge=cfg.RIDGE):
        """Teacher forced on both modalities."""
        c = self.context(torch.as_tensor(d["item"], device=self.device), torch.as_tensor(d["speed"], device=self.device), d["static_n"], d["xyn"])
        Y = torch.cat([d["zn"], d["qn"]], -1)
        G = torch.zeros(self.D, self.D, device=self.device, dtype=torch.float64)
        Hm = torch.zeros(self.D, NV + NP, device=self.device, dtype=torch.float64)
        for i in range(0, len(Y), 8):
            f = self.run(c[i:i + 8], Y.shape[1], d["zn"][i:i + 8], d["qn"][i:i + 8], collect=True)
            f = f.reshape(-1, self.D).double()
            G += f.T @ f
            Hm += f.T @ Y[i:i + 8].reshape(-1, NV + NP).double()
        G.diagonal().add_(ridge)
        G[0, 0] -= ridge
        self.readout = torch.linalg.solve(G, Hm).float()


MODES = {  # which modality is observed during the prefix, and how often
    "vision": dict(v=True, p=False),
    "proprio": dict(v=False, p=True),
    "vision+proprio": dict(v=True, p=True),
}


@torch.no_grad()
def speed_losses(m, d, item, xyn, n, mode, every_v=cfg.OBS_EVERY, every_p=1):
    """Prefix loss [B, 2] for speed hypotheses (slow, fast) given the perceived item and XY.
    Each observed modality contributes its mean squared error on its observed steps; with
    both modalities the two errors are averaged so neither dominates by dimensionality."""
    B = len(d["keys"])
    obs_v, obs_p = MODES[mode]["v"], MODES[mode]["p"]
    sp = torch.arange(2, device=m.device).repeat_interleave(B)
    c = m.context(item.repeat(2), sp, d["static_n"].repeat(2, 1), xyn.repeat(2, 1))
    zo = d["zn"][:, :n].repeat(2, 1, 1) if obs_v else None
    qo = d["qn"][:, :n].repeat(2, 1, 1) if obs_p else None
    y = m.run(c, n, zo, qo, every_v, every_p)
    loss = 0
    k = 0
    if obs_v:
        seen = torch.tensor([t % every_v == 0 for t in range(n)], device=m.device, dtype=torch.float32)
        loss = loss + ((y[:, :, :NV] - zo).square().mean(2) * seen).sum(1) / seen.sum()
        k += 1
    if obs_p:
        seen = torch.tensor([t % every_p == 0 for t in range(n)], device=m.device, dtype=torch.float32)
        loss = loss + ((y[:, :, NV:] - qo).square().mean(2) * seen).sum(1) / seen.sum()
        k += 1
    return (loss / k).view(2, B).T


@torch.no_grad()
def hypothesis_losses(m, d, objects_xyn, n, mode, every_v=cfg.OBS_EVERY, every_p=1):
    """Three-object task: prefix loss [B, items, speeds] for every (target, speed) hypothesis.
    Hypothesis (i, s) uses context item i, speed s and the (perceived) XY of object i in this scene."""
    B, I = len(d["keys"]), len(cfg.ITEMS)
    obs_v, obs_p = MODES[mode]["v"], MODES[mode]["p"]
    item = torch.arange(I, device=m.device).repeat_interleave(2 * B)            # [I*2*B]
    sp = torch.arange(2, device=m.device).repeat_interleave(B).repeat(I)
    xyn = objects_xyn.permute(1, 0, 2).repeat_interleave(2, 0).reshape(-1, 2)   # object i, both speeds
    c = m.context(item, sp, d["static_n"].repeat(2 * I, 1), xyn)
    zo = d["zn"][:, :n].repeat(2 * I, 1, 1) if obs_v else None
    qo = d["qn"][:, :n].repeat(2 * I, 1, 1) if obs_p else None
    y = m.run(c, n, zo, qo, every_v, every_p)
    loss, k = 0, 0
    if obs_v:
        seen = torch.tensor([t % every_v == 0 for t in range(n)], device=m.device, dtype=torch.float32)
        loss = loss + ((y[:, :, :NV] - zo).square().mean(2) * seen).sum(1) / seen.sum()
        k += 1
    if obs_p:
        seen = torch.tensor([t % every_p == 0 for t in range(n)], device=m.device, dtype=torch.float32)
        loss = loss + ((y[:, :, NV:] - qo).square().mean(2) * seen).sum(1) / seen.sum()
        k += 1
    return (loss / k).view(I, 2, B).permute(2, 0, 1)


def decide(L):
    """[B, I, 2] losses -> (target [B], speed [B], pain [B], pain score [B]).
    Pain score = (min loss over SAFE hypotheses - min over PAIN ones) / their sum; > 0 favours pain."""
    B, I, S = L.shape
    flat = L.reshape(B, -1).argmin(1)
    item, speed = flat // S, flat % S
    rule = torch.tensor([[cfg.pain_rule(i, s) for s in range(S)] for i in range(I)], device=L.device).bool()
    lp = L[:, rule].min(1).values
    ls = L[:, ~rule].min(1).values
    pain = torch.tensor([cfg.pain_rule(int(i), int(s)) for i, s in zip(item, speed)])
    return item.cpu().numpy(), speed.cpu().numpy(), pain.numpy(), ((ls - lp) / (ls + lp + 1e-12)).cpu().numpy()


def split_pairs(rows, pairs):
    pairs = set(pairs)
    return stack([r for r in rows if r["pair"] in pairs])
