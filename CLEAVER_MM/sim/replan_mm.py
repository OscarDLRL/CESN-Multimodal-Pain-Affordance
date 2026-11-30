"""Closed-loop REPLANNING in ManiSkill (CESN-MM): on a pain alarm, stop for the cleaver, slow down for the brick.

Same test episodes, CESN, perception, normalisation and frozen detector as closed_loop_mm (fitted on
train + validation; test never used). The detector keeps one reservoir state per (object, speed) hypothesis,
all driven by the SAME real observations. On alarm the painful hypothesis that explains the motion best
decides the reaction:
    cleaver (painful at any speed)  -> HOLD the current joint configuration (as closed_loop_mm)
    brick, fast                     -> REPLAN: from then on the arm executes, step by step, the joint angles
                                       predicted by the (brick, slow) hypothesis. Its reservoir state was
                                       driven by the real motion so far, and it keeps receiving the real
                                       observations (joints every step, camera every 5 steps) as feedback:
                                       the generated plan is corrected by what actually happens.
Each command is the one-step-ahead joint prediction of the safe hypothesis, limited to MAX_STEP_SCALE x the
largest per-step joint change of the slow training reaches (the number of limited steps is reported).
Modes: "vision+proprio" (deployed) and "vision" (camera only: the joints fed back are the CESN's own
predictions, the commands are generated from vision alone).

Safe touch of the brick: impulse summed over the first 3 contact steps (150 ms) below 0.875 (recorded test
touches: slow <= 0.83, fast >= 0.92). Also reported: TCP speed at contact, joint jump at the switch, tracking error.

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.sim.replan_mm --mode vision+proprio [--limit N] [--gifs 4]
-> <MM_RESULTS>/replan/<mode>/{episodes.csv, summary.json, gifs/}
"""
import argparse
import csv
import json
import time

import gymnasium as gym
import h5py
import numpy as np
import torch
from PIL import Image, ImageDraw

from CLEAVER_MM import config as cfg
from CLEAVER_MM import data
from CLEAVER_MM.autoencoder.model import load_checkpoint
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.cesn.model import csv_write
from CLEAVER_MM.experiments import early_decision_cv as E
from CLEAVER_MM.experiments.three_selection import perceived
from CLEAVER_MM.perception_three import ScenePerception
from CLEAVER_MM.sim.closed_loop_mm import plan
from Data_makers import build_three_object_touch as B

NV, NP = mm.NV, mm.NP
SAFE_TOUCH_IMPULSE = 0.875
MAX_STEP_SCALE = 1.5
import os
DEBUG = os.environ.get("REPLAN_DEBUG") == "1"
HORIZON = 120  # steps of the safe plan generated at every control step
CLEAVER, BRICK, SLOW, FAST = 0, 1, 0, 1


class Replanner:
    """Incremental whitened inversion (as closed_loop_mm.OnlineDetector) for one observation mode, plus
    one-step-ahead joint prediction of any hypothesis."""

    def __init__(self, m, info, var, det, ae, perc, mode):
        self.m, self.var, self.ae, self.perc, self.mode = m, var, ae, perc, mode
        self.obs_p = mm.MODES[mode]["p"]
        self.tau, self.k, self.w_v, self.temp = det["tau"], det["k"], det.get("w_v", 0.5), det.get("temp")
        self.step_every = 1 if self.obs_p else cfg.OBS_EVERY
        self.dev = m.device
        f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.dev)  # noqa: E731
        self.sm, self.zm, self.qm = f(info["static_mean"]), f(info["z_mean"]), f(info["q_mean"])
        self.ss, self.zs, self.qs = float(info["static_scale"]), float(info["z_scale"]), f(info["q_scale"])
        self.lo, self.hi = f(info["lo"]), f(info["hi"])
        self.rule = torch.as_tensor(E.RULE.reshape(-1), device=self.dev)

    @torch.no_grad()
    def reset(self, ref_rgb):
        self.ref = data.to_tensor(ref_rgb[None], self.dev)
        with torch.autocast("cuda", dtype=torch.float16):
            zs = self.ae.encode_static(self.ref)
        static_n = (zs[0].float() - self.sm) / self.ss
        xy = torch.as_tensor(self.perc(ref_rgb)[0], dtype=torch.float32, device=self.dev)
        xyn = 2 * (xy - self.lo) / (self.hi - self.lo) - 1
        I, hyps = len(cfg.ITEMS), mm.speed_hyps(self.dev)
        self.S = S = len(hyps)
        item = torch.arange(I, device=self.dev).repeat_interleave(S)
        c = self.m.context(item, hyps.repeat(I), static_n[None].expand(I * S, -1), xyn[item])
        self.base = c @ self.m.Win + self.m.bias
        self.co = torch.cat([c.new_ones(I * S, 1), self.m._ctx_out(c)], -1)
        H = I * S
        self.r = c.new_zeros(H, self.m.n)
        self.pv, self.pp = c.new_zeros(H, NV), c.new_zeros(H, NP)
        self.sv, self.sp, self.nv, self.q_prev, self.run, self.shape = c.new_zeros(H), c.new_zeros(H), 0, None, 0, (I, S)

    def _norm_q(self, q7):
        q = torch.as_tensor(q7, dtype=torch.float32, device=self.dev)
        p = torch.cat([q, q - (self.q_prev if self.q_prev is not None else q)]) if cfg.PROPRIO_VEL else q
        self.q_prev = q
        return (p - self.qm) / self.qs

    @torch.no_grad()
    def observe(self, t, rgb, q7, decide=True):
        """Consume step t. Returns (alarm, L [H]) where L is the current fused loss (None if not deciding)."""
        m = self.m
        self.r = (1 - m.leak) * self.r + m.leak * torch.tanh(self.base + self.r @ m.W + self.pv @ m.Wv + self.pp @ m.Wp)
        y = torch.cat([self.co, self.r], -1) @ m.readout
        losses = decide and t < len(self.var)
        if self.obs_p:
            pn = self._norm_q(q7)
            if losses:
                self.sp += ((y[:, NV:] - pn).square() * (1 / self.var[t][NV:])).mean(1)
            self.pp = pn.expand_as(self.pp)
        else:
            self.pp = y[:, NV:]
        if t % cfg.OBS_EVERY == 0:
            with torch.autocast("cuda", dtype=torch.float16):
                z = self.ae.encode_dynamic(data.to_tensor(rgb[None], self.dev) - self.ref)
            zn = (z[0].float() - self.zm) / self.zs
            if losses:
                self.sv += ((y[:, :NV] - zn).square() * (1 / self.var[t][:NV])).mean(1)
                self.nv += 1
            self.pv = zn.expand_as(self.pv)
        else:
            self.pv = y[:, :NV]
        if not losses or (t + 1) % self.step_every:
            return False, None
        ev = self.sv / max(self.nv, 1)
        L = ev if not self.obs_p else self.w_v * ev + (1 - self.w_v) * self.sp / (t + 1)
        _, score = E.gen_score(L.view(1, 1, *self.shape), self.temp)
        self.run = self.run + 1 if float(score[0, 0]) > self.tau else 0
        return self.run >= self.k, L

    @torch.no_grad()
    def rollout(self, h, H):
        """Joint angles (rad) [H, 7] of hypothesis h for the next H steps, run freely from the current state
        (both channels fed back from its own predictions)."""
        m = self.m
        r, pv, pp, out = self.r[h], self.pv[h], self.pp[h], []
        for _ in range(H):
            r = (1 - m.leak) * r + m.leak * torch.tanh(self.base[h] + r @ m.W + pv @ m.Wv + pp @ m.Wp)
            y = torch.cat([self.co[h], r]) @ m.readout
            out.append(y[NV:NV + 7])
            pv, pp = y[:NV], y[NV:]
        return (torch.stack(out) * self.qs[:7] + self.qm[:7]).cpu().numpy()

    @torch.no_grad()
    def next_joints(self, h):
        """One-step-ahead joint angles (rad, 7) of hypothesis h from the current state and feedback (no commit)."""
        m = self.m
        r = (1 - m.leak) * self.r[h] + m.leak * torch.tanh(self.base[h] + self.r[h] @ m.W + self.pv[h] @ m.Wv + self.pp[h] @ m.Wp)
        y = torch.cat([self.co[h], r]) @ m.readout
        return (y[NV:NV + 7] * self.qs[:7] + self.qm[:7]).cpu().numpy()


def gif(frames, labels, path, stride=3, px=192):
    out = []
    for i in range(0, len(frames), stride):
        im = Image.fromarray(frames[i]).resize((px, px), Image.BILINEAR)
        c = Image.new("RGB", (px, px + 30), "white")
        c.paste(im, (0, 30))
        txt, col = labels[i]
        ImageDraw.Draw(c).text((5, 8), txt, fill=col)
        out.append(c.convert("P", palette=Image.ADAPTIVE, colors=128))
    out[0].save(path, save_all=True, append_images=out[1:], duration=125, loop=0, optimize=True)


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="vision+proprio", choices=list(mm.MODES))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--gifs", type=int, default=4, help="GIFs per reaction type (replan / stop)")
    ap.add_argument("--model", default="deployed", choices=["deployed", "md"],
                    help="md = modality-dropout CESN selected by architecture_search (validation only)")
    return ap.parse_known_args()[0]


def build(mode):
    """Deployed two-channel CESN-MM -> (Replanner, max_step)."""
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    det = json.loads((cfg.MM_RESULTS / "early_decision" / "detector_selected.json").read_text())["per_mode"][mode]
    sel = json.loads((cfg.MM_RESULTS / "selection.json").read_text())["selected"]
    tr = mm.split(mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5"), ["train", "validation"])
    info = mm.normalize(tr, [tr], device)
    m = mm.MMCESN(device, leak=sel["leak"], gain_p=sel["gain_p"], gain_v=sel["gain_v"])
    m.fit(tr)
    perc = ScenePerception.fit(cfg.TRAIN + cfg.VALIDATION)
    _, xt = perceived(tr, perc, info, device)
    var = E.residual_var(m, tr, xt[torch.arange(len(tr["keys"])), torch.as_tensor(tr["item"], device=device)], mode).detach()
    ae, _ = load_checkpoint(cfg.OUT / "autoencoder" / cfg.AE_RUN / "autoencoder.pt", device)
    ae.eval()
    rp = Replanner(m, info, var, det, ae, perc, mode)
    return rp, slow_max_step(tr)


def build_md(mode):
    """Modality-dropout CESN (architecture_search winner) and its CV-selected detector -> (Replanner, max_step)."""
    from CLEAVER_MM.experiments import architecture_search as AS
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    win = json.loads((cfg.MM_RESULTS / "architecture_search" / "selected.json").read_text())["selected"]
    win = {k: (float(v) if k in ("leak", "gain_p", "gain_v") else v) for k, v in win.items()}
    det = json.loads((cfg.MM_RESULTS / "single_reservoir" / "summary.json").read_text())["detector"]["selected"][mode]
    rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5")
    for r in rows:
        r["angles"] = r["q"][:, :7].copy()
    m, tr, tv, info = AS.train_variant(win, rows, cfg.TRAIN + cfg.VALIDATION, device)
    perc = ScenePerception.fit(cfg.TRAIN + cfg.VALIDATION)
    _, xt = perceived(tv, perc, info, device)
    var = E.residual_var(m, tv, xt[torch.arange(len(tv["keys"])), torch.as_tensor(tv["item"], device=device)], mode).detach()
    ae, _ = load_checkpoint(cfg.OUT / "autoencoder" / cfg.AE_RUN / "autoencoder.pt", device)
    ae.eval()
    print("MD model", win, "detector", det, flush=True)
    return Replanner(m, info, var, det, ae, perc, mode), slow_max_step(tr)


def slow_max_step(tr):
    """MAX_STEP_SCALE x the largest per-step change of each joint (rad) over the slow training reaches."""
    q = np.stack([np.asarray(r, np.float32) for r in tr["angles"]]) if "angles" in tr else tr["q"][..., :7]
    return MAX_STEP_SCALE * np.abs(np.diff(q[tr["speed"] == SLOW], axis=1)).max((0, 1))


def run(rp, max_step, mode, out_dir, limit=None, gifs=4):
    """Closed loop over the test episodes with replanner rp (reset / observe / next_joints / S / rule)."""
    (out_dir / "gifs").mkdir(parents=True, exist_ok=True)
    ws = json.loads(B.WORKSPACE.read_text())
    starts = {s: np.array(ws["start_center"]) + np.r_[ws["start_offsets"][s], 0.0] for s in B.STARTS}
    env = B.Capture(gym.make(B.ENV_ID, obs_mode="rgb", control_mode="pd_joint_pos", render_mode="rgb_array",
                             sim_backend="physx_cpu", num_envs=1, max_episode_steps=1500))
    rows, n_gif, t0 = [], {"replan": 0, "stop": 0}, time.perf_counter()
    with h5py.File(cfg.TEST_RGB, "r") as f:
        layouts = json.loads(f.attrs["layouts"])
        for key in sorted(k for k in f if k.startswith("trajectory_"))[:limit]:
            g = f[key]
            at = g.attrs
            item, item_id, speed_id = str(at["item"]), int(at["item_id"]), int(at["speed_id"])
            cmds = plan(env, layouts[int(at["layout_id"])], item, at, starts[int(at["start_id"])])
            reaction, alarm, hold, h_safe, jump, clamped, track, labels = None, None, None, None, None, 0, [], {}
            k, q_cmd = 0, None
            while len(env.rgb) < cfg.NUM_FRAMES:
                k += 1
                if reaction == "stop":
                    q = hold
                elif reaction == "replan":
                    q = q_cmd
                else:
                    q = cmds[min(k, len(cmds) - 1)]
                env.step(np.r_[q, -1.].astype(np.float32))
                frame = len(env.rgb) - 1
                if frame == cfg.REFERENCE_FRAME:
                    rp.reset(env.rgb[frame])
                t = frame - cfg.REFERENCE_FRAME
                q_now = np.asarray(env.qpos[frame])[:7]
                if reaction == "replan" and q_cmd is not None:
                    track.append(float(np.abs(q_now - q_cmd).max()))
                if t < 0 or t >= cfg.SEQ_LEN:
                    continue
                labels[frame] = (f"step {t} | observing", (74, 88, 104)) if reaction is None else (
                    (f"step {t} | ALARM at {alarm}: STOP", (228, 87, 46)) if reaction == "stop" else
                    (f"step {t} | ALARM at {alarm}: replan, brick slow", (42, 157, 143)))
                fire, L = rp.observe(t, env.rgb[frame], q_now, decide=reaction is None and t < cfg.DECISION_HORIZON)
                if reaction is None and fire:
                    alarm = t + 1
                    flat = L.view(-1)
                    best_pain = int(torch.where(rp.rule, flat, torch.full_like(flat, float("inf"))).argmin())
                    if best_pain // rp.S == BRICK:
                        reaction, h_safe = "replan", BRICK * rp.S + SLOW
                    else:
                        reaction, hold = "stop", q_now.copy()
                if reaction == "replan":
                    # follow the safe plan from where the arm IS: the plan is time-indexed for a slow reach, which
                    # at this step lags behind the arm, so continue from the point of the generated path nearest
                    # to the current joints (regenerated every step, so it keeps using the real feedback)
                    path = rp.rollout(h_safe, HORIZON)
                    j = int(np.abs(path - q_now).max(1).argmin())
                    nxt = path[min(j + 1, len(path) - 1)]
                    if DEBUG and t % 15 == 0:
                        print(f"  t={t} nearest j={j} dist={np.abs(path - q_now).max(1).min():.3f} step={np.abs(nxt - q_now).max():.4f} "
                              f"max_step={max_step.max():.4f} q_now={np.round(q_now, 2)} path0={np.round(path[0], 2)} path_end={np.round(path[-1], 2)}",
                              flush=True)
                    step = np.clip(nxt - q_now, -max_step, max_step)
                    clamped += int(np.any(np.abs(nxt - q_now) > max_step))
                    if q_cmd is None:
                        jump = float(np.abs(nxt - q_now).max())
                    q_cmd = q_now + step
            c = np.asarray(env.contacts)
            tcp = np.asarray(env.tcp_xyz)
            hit = np.flatnonzero(c[:, :3].sum(1) > 1e-4)
            first = int(hit[0]) if len(hit) else None
            imp3 = float(c[first:first + 3, :3].sum()) if first is not None else 0.0
            v_contact = float(np.linalg.norm(tcp[first] - tcp[first - 1]) * 20 * 100) if first else None
            rec_c = np.asarray(g["contact_impulses"])[:, :3].sum(1)
            rec_hit = np.flatnonzero(rec_c > 1e-4)
            contact_point = np.asarray(g["tcp_xyz"])[rec_hit[0]] if len(rec_hit) else None
            closest_mm = float(1000 * np.linalg.norm(tcp - contact_point, axis=1).min()) if contact_point is not None else None
            pain = int(at["label"])
            if reaction == "replan":
                ok = first is not None and imp3 < SAFE_TOUCH_IMPULSE and float(c[:, 3].max()) <= 1e-4
            elif reaction == "stop":
                ok = first is None
            else:
                ok = not pain
            row = dict(trajectory=key, item=item, speed=str(at["speed"]), pain=pain, moved=int(at.get("target_is_moved", -1)),
                       alarm=alarm, reaction=reaction or "none", touched=int(first is not None),
                       first_contact=None if first is None else first - cfg.REFERENCE_FRAME, impulse_3steps=imp3,
                       tcp_speed_contact_cms=v_contact, nontarget_contact=float(c[:, 3].max()), switch_jump_rad=jump,
                       clamped_steps=clamped, tracking_err_rad_max=max(track) if track else None,
                       closest_to_contact_point_mm=closest_mm, success=int(ok))
            rows.append(row)
            print(f"[{len(rows)}] {key} {item:11s} {row['speed']:4s} pain={pain} alarm={alarm} {row['reaction']:6s} "
                  f"touched={row['touched']} closest={closest_mm:.1f}mm imp3={imp3:.3f} v={v_contact} jump={jump} clamped={clamped} ok={int(ok)} "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
            kind = reaction if reaction in n_gif else None
            if kind and n_gif[kind] < gifs:
                n_gif[kind] += 1
                fr = list(range(cfg.REFERENCE_FRAME, len(env.rgb)))
                gif([env.rgb[i] for i in fr], [labels.get(i, ("", (0, 0, 0))) for i in fr],
                    out_dir / "gifs" / f"{kind}_{item}_{row['speed']}_{key}.gif")
    if limit:
        return
    csv_write(out_dir / "episodes.csv", rows)
    pick = lambda **kw: [r for r in rows if all(r[k] == v for k, v in kw.items())]  # noqa: E731
    bf, cl = pick(item="brick", speed="fast"), [r for r in rows if r["item"] == "cleaver"]
    rep = pick(reaction="replan")
    summ = dict(mode=mode, run=cfg.AE_RUN, episodes=len(rows),
                brick_fast=dict(n=len(bf), replanned_pct=100 * np.mean([r["reaction"] == "replan" for r in bf]),
                                safe_touch_pct=100 * np.mean([r["success"] for r in bf if r["reaction"] == "replan"]) if rep else None,
                                painful_contact_pct=100 * np.mean([r["touched"] and r["impulse_3steps"] >= SAFE_TOUCH_IMPULSE for r in bf])),
                cleaver=dict(n=len(cl), stopped_pct=100 * np.mean([r["reaction"] == "stop" for r in cl]),
                             contact_pct=100 * np.mean([r["touched"] for r in cl])),
                safe_episodes_disturbed_pct=100 * np.mean([r["reaction"] != "none" for r in rows if not r["pain"]]),
                replan=dict(n=len(rep), switch_jump_rad_median=float(np.median([r["switch_jump_rad"] for r in rep])) if rep else None,
                            clamped_steps_median=float(np.median([r["clamped_steps"] for r in rep])) if rep else None,
                            tracking_err_rad_max=float(max(r["tracking_err_rad_max"] or 0 for r in rep)) if rep else None,
                            tcp_speed_contact_cms_median=float(np.median([r["tcp_speed_contact_cms"] for r in rep if r["tcp_speed_contact_cms"]]))
                            if rep and any(r["tcp_speed_contact_cms"] for r in rep) else None,
                            touched_pct=100 * float(np.mean([r["touched"] for r in rep])) if rep else None,
                            closest_to_contact_point_mm_median=float(np.median([r["closest_to_contact_point_mm"] for r in rep])) if rep else None),
                criteria=dict(safe_touch=f"impulse over the first 3 contact steps < {SAFE_TOUCH_IMPULSE} and no non-target contact",
                              max_step=f"{MAX_STEP_SCALE} x largest per-step joint change of the slow training reaches"))
    (out_dir / "summary.json").write_text(json.dumps(summ, indent=2, default=float))
    print(json.dumps(summ, indent=2, default=float), flush=True)


def main():
    a = args()
    assert cfg.TASK == "dense" and not cfg.CONTINUOUS_SPEED
    rp, max_step = (build_md if a.model == "md" else build)(a.mode)
    tag = a.mode.replace("+", "_") + ("_md" if a.model == "md" else "")
    run(rp, max_step, a.mode, cfg.MM_RESULTS / "replan" / tag, a.limit, a.gifs)


if __name__ == "__main__":
    main()
