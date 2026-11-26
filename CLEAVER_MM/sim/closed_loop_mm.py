"""Closed loop in ManiSkill for the three-object tasks (CLEAVER_MM_TASK = dense | speed).

The robot executes the planned reach of every TEST episode (interpolation set: same layout, robot start,
target and speed as the recorded episode). An online detector watches it: proprioception every control
step, the camera every OBS_EVERY steps (encoded by the AE). It keeps one reservoir state per (object,
speed) hypothesis, accumulates the same whitened prefix loss, uses the same pain score and the frozen
detector (tau, K, fusion weight, temperature) as three_evaluation. On alarm the arm HOLDS its current
joint configuration until the end of the episode. Everything (CESN, perception, normalisation,
detector) is fitted exactly as in three_evaluation (train + validation); test was never used.

Per episode: alarm step, contact with the target in the closed-loop run (any impulse on the target),
nominal first contact (recorded episode), contact with non-target objects, detector latency, and the
offline alarm step of three_evaluation for the same episode (they must agree: before the stop the
observations are those of the recorded episode).

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.sim.closed_loop_mm
    CLEAVER_MM_TASK=speed python -m CLEAVER_MM.sim.closed_loop_mm
"""
import csv
import json
import time

import gymnasium as gym
import h5py
import numpy as np
import sapien
import torch

from CLEAVER_MM import config as cfg
from CLEAVER_MM import data
from CLEAVER_MM.autoencoder.model import load_checkpoint
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.cesn.model import csv_write
from CLEAVER_MM.experiments import early_decision_cv as E
from CLEAVER_MM.experiments.three_selection import perceived
from CLEAVER_MM.perception_three import ScenePerception
from Data_makers import build_three_object_touch as B

MODE = "vision+proprio"
NV, NP = mm.NV, mm.NP


class OnlineDetector:
    """Incremental version of the whitened inversion + frozen detector (one state per hypothesis)."""

    def __init__(self, m, info, var, det, ae, perc):
        self.m, self.info, self.var, self.ae, self.perc = m, info, var, ae, perc
        self.tau, self.k, self.w_v, self.temp = det["tau"], det["k"], det.get("w_v", 0.5), det.get("temp")
        self.rule = torch.as_tensor(E.RULE.reshape(-1), device=m.device)
        self.dev = m.device
        f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.dev)  # noqa: E731
        self.sm, self.zm, self.qm = f(info["static_mean"]), f(info["z_mean"]), f(info["q_mean"])
        self.ss, self.zs, self.qs = float(info["static_scale"]), float(info["z_scale"]), f(info["q_scale"])
        self.lo, self.hi = f(info["lo"]), f(info["hi"])

    @torch.no_grad()
    def reset(self, ref_rgb):
        """ref_rgb: reference frame (cfg.REFERENCE_FRAME). Static latent, perception, hypothesis contexts."""
        self.ref = data.to_tensor(ref_rgb[None], self.dev)
        with torch.autocast("cuda", dtype=torch.float16):
            zs = self.ae.encode_static(self.ref)
        static_n = (zs[0].float() - self.sm) / self.ss
        xy = torch.as_tensor(self.perc(ref_rgb)[0], dtype=torch.float32, device=self.dev)
        xyn = 2 * (xy - self.lo) / (self.hi - self.lo) - 1
        I, hyps = len(cfg.ITEMS), mm.speed_hyps(self.dev)
        S = len(hyps)
        item = torch.arange(I, device=self.dev).repeat_interleave(S)
        sp = hyps.repeat(I)
        c = self.m.context(item, sp, static_n[None].expand(I * S, -1), xyn[item])
        self.base = c @ self.m.Win + self.m.bias
        self.co = torch.cat([c.new_ones(I * S, 1), self.m._ctx_out(c)], -1)
        H = I * S
        self.r = c.new_zeros(H, self.m.n)
        self.pv, self.pp = c.new_zeros(H, NV), c.new_zeros(H, NP)
        self.sv, self.sp, self.nv = c.new_zeros(H), c.new_zeros(H), 0
        self.q_prev, self.run, self.shape = None, 0, (I, S)
        return xy.cpu().numpy()

    @torch.no_grad()
    def step(self, t, rgb, q7):
        """Observe step t (camera frame if t % OBS_EVERY == 0, joints always). Returns (alarm, score)."""
        m = self.m
        self.r = (1 - m.leak) * self.r + m.leak * torch.tanh(self.base + self.r @ m.W + self.pv @ m.Wv + self.pp @ m.Wp)
        y = torch.cat([self.co, self.r], -1) @ m.readout
        q = torch.as_tensor(q7, dtype=torch.float32, device=self.dev)
        p = torch.cat([q, q - (self.q_prev if self.q_prev is not None else q)]) if cfg.PROPRIO_VEL else q
        self.q_prev = q
        pn = (p - self.qm) / self.qs
        w = 1 / self.var[t]
        self.sp += ((y[:, NV:] - pn).square() * w[NV:]).mean(1)
        if t % cfg.OBS_EVERY == 0:
            with torch.autocast("cuda", dtype=torch.float16):
                z = self.ae.encode_dynamic(data.to_tensor(rgb[None], self.dev) - self.ref)
            zn = (z[0].float() - self.zm) / self.zs
            self.sv += ((y[:, :NV] - zn).square() * w[:NV]).mean(1)
            self.nv += 1
            self.pv = zn.expand_as(self.pv)
        else:
            self.pv = y[:, :NV]
        self.pp = pn.expand_as(self.pp)
        L = self.w_v * self.sv / max(self.nv, 1) + (1 - self.w_v) * self.sp / (t + 1)
        _, score = E.gen_score(L.view(1, 1, *self.shape), self.temp)
        score = float(score[0, 0])
        self.run = self.run + 1 if score > self.tau else 0
        return self.run >= self.k, score


def plan(env, lay, item, attrs, start):
    """Same preparation and commands as the dataset generator of the task."""
    env.target = item
    env.reset(seed=123, options=dict(layout=lay, target=item))
    e = env.unwrapped
    xy = lay[item]
    top = np.array([xy[0], xy[1], e.top[item]])
    qv = np.asarray(e.agent.build_grasp_pose(np.array([0., 0., -1.]), np.array([1., 0., 0.]), top).q, float)
    planner = B.base.new_planner(env, vis=False)
    try:
        if not B.base.planner_step_ok(planner.move_to_pose_with_RRTConnect(sapien.Pose(p=start, q=qv))):
            raise RuntimeError("preparation failed")
        planner.close_gripper()
        e.hold_objects()
        env.restart_capture_from_current_state()
        tcp0 = B.base.get_tcp_xyz(env).astype(float)
        points = np.stack([tcp0, top + [0, 0, B.ABOVE], top - [0, 0, B.PRESS]])
        if cfg.CONTINUOUS_SPEED:
            length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
            steps = int(round(length / (float(attrs["speed_cms"]) / 100 * 0.05 * (1 - B.ACCEL / 2))))
        else:
            steps = B.SPEEDS[str(attrs["speed"])]
        return B.continuous_plan(planner, env, points, qv, steps)
    finally:
        planner.close()


def main(limit=None):
    assert cfg.TASK in ("dense", "speed"), "closed loop for the dense / speed tasks"
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    det_all = json.loads((cfg.MM_RESULTS / "early_decision" / "detector_selected.json").read_text())
    det = det_all["per_mode"][MODE]
    sel = json.loads((cfg.MM_RESULTS / "selection.json").read_text())["selected"]
    rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5")
    tr = mm.split(rows, ["train", "validation"])
    info = mm.normalize(tr, [tr], device)
    m = mm.MMCESN(device, leak=sel["leak"], gain_p=sel["gain_p"], gain_v=sel["gain_v"])
    m.fit(tr)
    perc = ScenePerception.fit(cfg.TRAIN + cfg.VALIDATION)
    _, xt = perceived(tr, perc, info, device)
    true_xy = xt[torch.arange(len(tr["keys"])), torch.as_tensor(tr["item"], device=device)]
    var = E.residual_var(m, tr, true_xy, MODE).detach()
    ae, _ = load_checkpoint(cfg.OUT / "autoencoder" / cfg.AE_RUN / "autoencoder.pt", device)
    ae.eval()
    detector = OnlineDetector(m, info, var, det, ae, perc)
    offline = {r["trajectory"]: r for r in csv.DictReader(open(cfg.MM_RESULTS / "online.csv"))
               if r["split"] == "test" and r["mode"] == MODE}
    ws = json.loads(B.WORKSPACE.read_text())
    starts = {s: np.array(ws["start_center"]) + np.r_[ws["start_offsets"][s], 0.0] for s in B.STARTS}
    env = B.Capture(gym.make(B.ENV_ID, obs_mode="rgb", control_mode="pd_joint_pos", render_mode="rgb_array",
                             sim_backend="physx_cpu", num_envs=1, max_episode_steps=1500))
    out, t_start = [], time.perf_counter()
    with h5py.File(cfg.TEST_RGB, "r") as f:
        layouts = json.loads(f.attrs["layouts"])
        for key in sorted(f)[:limit]:
            g = f[key]
            a = g.attrs
            lay = layouts[int(a["layout_id"])]
            item = str(a["item"])
            cmds = plan(env, lay, item, a, starts[int(a["start_id"])])
            stopped, hold, alarm, lat = False, None, None, []
            k = 0
            while len(env.rgb) < cfg.NUM_FRAMES:
                k += 1
                q = cmds[min(k, len(cmds) - 1)]
                env.step(np.r_[hold if stopped else q, -1.].astype(np.float32))
                frame = len(env.rgb) - 1
                if frame == cfg.REFERENCE_FRAME:
                    detector.reset(env.rgb[frame])
                t = frame - cfg.REFERENCE_FRAME
                if not stopped and 0 <= t < cfg.DECISION_HORIZON:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    fire, _ = detector.step(t, env.rgb[frame], np.asarray(env.qpos[frame])[:7])
                    torch.cuda.synchronize()
                    lat.append(time.perf_counter() - t0)
                    if fire:
                        stopped, alarm = True, t + 1  # decision after observing t + 1 steps
                        hold = np.asarray(env.qpos[frame])[:7].copy()
            c = np.asarray(env.contacts)
            hit = np.flatnonzero(c[:, :3].sum(1) > 1e-4)
            nominal = np.flatnonzero(np.asarray(g["contact_impulses"])[:, :3].sum(1) > 1e-4)
            off = offline.get(key, {})
            off_alarm = int(off["alarm"]) if off.get("alarm") not in (None, "") else None
            row = dict(trajectory=key, item=item, speed=str(a["speed"]), speed_cms=float(a.get("speed_cms", np.nan)),
                       pain=int(a["label"]), moved=int(a.get("target_is_moved", -1)), alarm=alarm, offline_alarm=off_alarm,
                       same_as_offline=int(alarm == off_alarm),
                       nominal_contact=int(nominal[0]) - cfg.REFERENCE_FRAME if len(nominal) else None,
                       touched=int(len(hit) > 0), contact_after_stop=int(len(hit) > 0 and stopped),
                       nontarget_contact=float(c[:, 3].max()), detector_ms_mean=1000 * float(np.mean(lat)),
                       detector_ms_max=1000 * float(np.max(lat)))
            row["lead"] = row["nominal_contact"] - alarm if alarm is not None and row["nominal_contact"] is not None else None
            out.append(row)
            print(f"[{len(out)}] {key} {item:11s} {row['speed']:4s} pain={row['pain']} alarm={alarm} (offline {off_alarm}) "
                  f"touched={row['touched']} nominal={row['nominal_contact']} {row['detector_ms_mean']:.2f} ms "
                  f"{time.perf_counter() - t_start:.0f}s", flush=True)
    if limit:
        return
    csv_write(cfg.MM_RESULTS / "closed_loop.csv", out)
    pain = [r for r in out if r["pain"]]
    safe = [r for r in out if not r["pain"]]
    leads = [r["lead"] for r in pain if r["lead"] is not None and not r["touched"]]
    summary = dict(task=cfg.TASK, episodes=len(out), painful=len(pain), safe=len(safe),
                   pain_avoided_pct=100 * float(np.mean([not r["touched"] for r in pain])),
                   pain_avoided_moved_pct=100 * float(np.mean([not r["touched"] for r in pain if r["moved"] == 1])),
                   pain_avoided_anchor_pct=100 * float(np.mean([not r["touched"] for r in pain if r["moved"] == 0])),
                   false_stops_pct=100 * float(np.mean([r["alarm"] is not None for r in safe])),
                   safe_touched_pct=100 * float(np.mean([r["touched"] for r in safe])),
                   median_lead=float(np.median(leads)) if leads else None, min_lead=float(np.min(leads)) if leads else None,
                   alarms_identical_to_offline_pct=100 * float(np.mean([r["same_as_offline"] for r in out])),
                   nontarget_contacts=int(sum(r["nontarget_contact"] > 1e-4 for r in out)),
                   detector_ms_mean=float(np.mean([r["detector_ms_mean"] for r in out])),
                   detector_ms_max=float(np.max([r["detector_ms_max"] for r in out])),
                   hypotheses=len(cfg.ITEMS) * len(mm.speed_hyps("cpu")))
    (cfg.MM_RESULTS / "closed_loop_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="first N test episodes only (smoke test)")
    main(ap.parse_args().limit)
