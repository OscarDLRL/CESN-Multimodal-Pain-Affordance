"""Closed-loop replanning with the SINGLE shared-latent CESN (experiments/single_latent.py).

Same episodes, reactions and metrics as replan_mm (cleaver: stop; brick, fast: replan to brick, slow). The
reservoir has one feedback channel, the shared latent z of the DMBN-style aligned AE:
    camera frame (every 5 steps)  -> z_v = E_v(I_t - I_0)
    joints (every step, if used)  -> z_p = E_p(angles [, per-step change])
    both -> 0.5 (z_v + z_p); none -> the CESN's own prediction
The command is the AE's joint decoder applied to the one-step-ahead prediction z_hat of the safe hypothesis:
with --mode vision the executed joint angles are generated from the camera alone.

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.sim.replan_single shared_dense_a1.0 --mode vision
-> <single-latent MM_RESULTS>/replan/<mode>/
"""
import sys

RUN = sys.argv[1]
sys.argv = [sys.argv[0], RUN] + sys.argv[2:]
from CLEAVER_MM.experiments import single_latent as SL  # noqa: E402  (patches config / multimodal first)

import json  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from CLEAVER_MM import config as cfg  # noqa: E402
from CLEAVER_MM import data  # noqa: E402
from CLEAVER_MM.cesn import multimodal as mm  # noqa: E402
from CLEAVER_MM.experiments import early_decision_cv as E  # noqa: E402
from CLEAVER_MM.experiments.three_selection import perceived  # noqa: E402
from CLEAVER_MM.perception_three import ScenePerception  # noqa: E402
from CLEAVER_MM.sim import replan_mm as R  # noqa: E402

NV = mm.NV


class SingleReplanner:
    def __init__(self, m, info, var, det, perc, mode):
        self.m, self.var, self.perc, self.mode = m, var, perc, mode
        self.obs_p = mm.MODES[mode]["p"]
        self.tau, self.k, self.w_v, self.temp = det["tau"], det["k"], det.get("w_v", 0.5), det.get("temp")
        self.step_every = 1 if self.obs_p else cfg.OBS_EVERY
        self.dev = m.device
        f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.dev)  # noqa: E731
        self.sm, self.zm = f(info["static_mean"]), f(info["z_mean"])
        self.ss, self.zs = float(info["static_scale"]), float(info["z_scale"])
        self.lo, self.hi = f(info["lo"]), f(info["hi"])
        self.qm, self.qsd = f(SL.QM), f(SL.QS)
        self.rule = torch.as_tensor(E.RULE.reshape(-1), device=self.dev)
        self.ae = SL.AE

    @torch.no_grad()
    def reset(self, ref_rgb):
        self.ref = data.to_tensor(ref_rgb[None], self.dev)
        with torch.autocast("cuda", dtype=torch.float16):
            zs = self.ae.v6.encode_static(self.ref)
        static_n = (zs[0].float() - self.sm) / self.ss
        xy = torch.as_tensor(self.perc(ref_rgb)[0], dtype=torch.float32, device=self.dev)
        xyn = 2 * (xy - self.lo) / (self.hi - self.lo) - 1
        I, hyps = len(cfg.ITEMS), mm.speed_hyps(self.dev)
        self.S = S = len(hyps)
        item = torch.arange(I, device=self.dev).repeat_interleave(S)
        c = self.m.context(item, hyps.repeat(I), static_n[None].expand(I * S, -1), xyn[item])
        self.r, self.base, self.co = self.m._start(c)
        self.p = c.new_zeros(I * S, NV)
        self.sv, self.sp, self.nv, self.run, self.shape = c.new_zeros(I * S), c.new_zeros(I * S), 0, 0, (I, S)
        self.angles = []

    def _zp(self, q7):
        """normalised z_p of the current joints (angles, plus their change when the AE uses it)."""
        self.angles.append(np.asarray(q7, np.float32))
        a = np.stack(self.angles[-2:])
        z = SL.encode_joints(a)[-1]
        return (torch.as_tensor(z, device=self.dev) - self.zm) / self.zs

    @torch.no_grad()
    def observe(self, t, rgb, q7, decide=True):
        m = self.m
        self.r = (1 - m.leak) * self.r + m.leak * torch.tanh(self.base + self.r @ m.W + self.p @ m.Wz)
        y = torch.cat([self.co, self.r], -1) @ m.readout  # [H, 128]
        losses = decide and t < len(self.var)
        zp = self._zp(q7) if self.obs_p else None
        zv = None
        if t % cfg.OBS_EVERY == 0:
            with torch.autocast("cuda", dtype=torch.float16):
                z = self.ae.encode_v(self.ref, data.to_tensor(rgb[None], self.dev))
            zv = (z[0].float() - self.zm) / self.zs
        if losses:
            if zp is not None:
                self.sp += ((y - zp).square() / self.var[t][NV:]).mean(1)
            if zv is not None:
                self.sv += ((y - zv).square() / self.var[t][:NV]).mean(1)
                self.nv += 1
        if zv is not None and zp is not None:
            self.p = (0.5 * (zv + zp)).expand_as(self.p)
        elif zv is not None or zp is not None:
            self.p = (zv if zv is not None else zp).expand_as(self.p)
        else:
            self.p = y
        if not losses or (t + 1) % self.step_every:
            return False, None
        ev = self.sv / max(self.nv, 1)
        L = ev if not self.obs_p else self.w_v * ev + (1 - self.w_v) * self.sp / (t + 1)
        _, score = E.gen_score(L.view(1, 1, *self.shape), self.temp)
        self.run = self.run + 1 if float(score[0, 0]) > self.tau else 0
        return self.run >= self.k, L

    @torch.no_grad()
    def rollout(self, h, H):
        m = self.m
        r, p, zs_ = self.r[h], self.p[h], []
        for _ in range(H):
            r = (1 - m.leak) * r + m.leak * torch.tanh(self.base[h] + r @ m.W + p @ m.Wz)
            p = torch.cat([self.co[h], r]) @ m.readout
            zs_.append(p)
        qn = self.ae.joint_decoder(torch.stack(zs_) * self.zs + self.zm).float()
        return (qn * self.qsd + self.qm).cpu().numpy()

    @torch.no_grad()
    def next_joints(self, h):
        m = self.m
        r = (1 - m.leak) * self.r[h] + m.leak * torch.tanh(self.base[h] + self.r[h] @ m.W + self.p[h] @ m.Wz)
        zn = torch.cat([self.co[h], r]) @ m.readout
        qn = self.ae.joint_decoder((zn * self.zs + self.zm)[None]).float()[0]
        return (qn * self.qsd + self.qm).cpu().numpy()


def main():
    a = R.args()
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    det = json.loads((cfg.MM_RESULTS / "early_decision" / "detector_selected.json").read_text())["per_mode"][a.mode]
    sel = json.loads((cfg.MM_RESULTS / "selection.json").read_text())["selected"]
    tr = mm.split(mm.load(cfg.OUT / "autoencoder" / RUN / "latents.h5"), ["train", "validation"])
    info = mm.normalize(tr, [tr], device)
    tr["angles"] = [SL.ANGLES[("latents.h5", k)] for k in tr["keys"]]
    m = mm.MMCESN(device, leak=sel["leak"], gain_p=sel["gain_p"], gain_v=sel["gain_v"])
    m.fit(tr)
    perc = ScenePerception.fit(cfg.TRAIN + cfg.VALIDATION)
    _, xt = perceived(tr, perc, info, device)
    var = E.residual_var(m, tr, xt[torch.arange(len(tr["keys"])), torch.as_tensor(tr["item"], device=device)], a.mode).detach()
    rp = SingleReplanner(m, info, var, det, perc, a.mode)
    R.run(rp, R.slow_max_step(tr), a.mode, cfg.MM_RESULTS / "replan" / a.mode.replace("+", "_"), a.limit, a.gifs)


if __name__ == "__main__":
    main()
