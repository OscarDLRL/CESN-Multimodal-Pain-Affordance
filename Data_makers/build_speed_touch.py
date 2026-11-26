#!/usr/bin/env python3
"""Three-object touch with CONTINUOUS approach speed (cruise speed of the gripper, cm/s).

Same scenes, objects, trajectory shape (smooth start then constant cruise, contact 1.5 cm below the
top) and fixtures as build_three_object_touch.py; only the speed changes. The reach duration follows
from the path length: steps = L / (v * dt * (1 - ACCEL/2)), dt = 1/20 s.

Pain rule (declared before any result): cleaver always | brick if v >= PAIN_SPEED | cube never.
Design fixed before generating:
  speed range        SPEED_RANGE = 4.5 .. 13 cm/s, threshold PAIN_SPEED = 8.5 cm/s
  held-out speeds    bands HOLDOUT (7.0-8.0 and 10.5-11.5 cm/s) never appear in training
  dense (train/val)  the 36 random layouts of --dense, 1 robot start each; per target one speed drawn
                     below and one above the threshold (uniform, outside the held-out bands) -> 216
  interp (test)      the 6 interpolation layouts x 3 starts x 3 targets x speeds TEST_SPEEDS (7.5 and
                     11 cm/s, inside the held-out bands) -> 108: novel positions AND novel speeds
  FRAMES = 250 so that the slowest, longest reach (<= 220 steps) is followed by a hold phase.
Attributes per episode: speed_cms (planned cruise speed), speed_id = 1 if speed_cms >= PAIN_SPEED,
speed = "fast"/"slow" by the same threshold (compatibility), reach_steps.

    python -m Data_makers.build_speed_touch --dense
    python -m Data_makers.build_speed_touch --interp
"""
import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import h5py
import numpy as np
import sapien

from Data_makers import build_three_object_touch as B

SPEED_RANGE, PAIN_SPEED = (4.5, 13.0), 8.5
HOLDOUT = ((7.0, 8.0), (10.5, 11.5))
TEST_SPEEDS = (7.5, 11.0)
FRAMES, MAX_REACH = 250, 220
SPEED_SEED = 7
OUT_DENSE = Path("datasets/three_object_touch_speed_dense_216")
OUT_INTERP = Path("datasets/three_object_touch_speed_interp_108")


def pain_rule(item, v):
    return int(item == "cleaver" or (item == "brick" and v >= PAIN_SPEED))


def draw_speed(rng, above):
    lo, hi = (PAIN_SPEED, SPEED_RANGE[1]) if above else (SPEED_RANGE[0], PAIN_SPEED)
    while True:
        v = float(rng.uniform(lo, hi))
        if not any(a <= v <= b for a, b in HOLDOUT):
            return v


def run_episode(env, lay, item, v, start):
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
        length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        steps = int(round(length / (v / 100 * 0.05 * (1 - B.ACCEL / 2))))
        if steps > MAX_REACH:
            raise RuntimeError(f"reach of {steps} steps does not fit (v={v:.2f}, L={length:.3f})")
        cmds = B.continuous_plan(planner, env, points, qv, steps)
        for q in cmds[1:]:
            env.step(np.r_[q, -1.].astype(np.float32))
        reach_end = len(env.rgb) - 1
        while len(env.rgb) < FRAMES:
            env.step(np.r_[cmds[-1], -1.].astype(np.float32))
        ep = env.episode()
        ep.update(reach_end=reach_end, touch_point=top, start=np.asarray(start, float), reach_steps=steps, path_length=length)
        return ep
    finally:
        planner.close()


def write(h, n, ep, lay, lay_id, si, item, v, extra):
    label = pain_rule(item, v)
    g = h.create_group(f"trajectory_{n:04d}")
    fast = int(v >= PAIN_SPEED)
    g.attrs.update(pair_id=extra.pop("pair_id"), layout_id=lay_id, start_id=si, item_id=B.ITEMS.index(item), item=item,
                   speed_id=fast, speed="fast" if fast else "slow", speed_cms=v, label=label, frames=len(ep["rgb"]),
                   reach_end=ep["reach_end"], reach_steps=ep["reach_steps"], path_length=ep["path_length"], **extra)
    g.create_dataset("rgb", data=ep["rgb"], compression="gzip", compression_opts=4)
    for k in ("qpos", "tcp_xyz", "object_xyz", "actions", "contact_impulses"):
        g.create_dataset(k, data=ep[k])
    g.create_dataset("target_world", data=ep["touch_point"])
    g.create_dataset("objects_xy", data=np.array([lay[i] for i in B.ITEMS], np.float32))
    g.create_dataset("requested_start_xyz", data=ep["start"])
    c = ep["contact_impulses"]
    first = np.flatnonzero(c[:, :3].sum(1) > 1e-4)
    row = dict(trajectory=n, layout=lay_id, start=si, item=item, speed_cms=v, label=label, reach_steps=ep["reach_steps"],
               first_contact=int(first[0]) if len(first) else None, peak_nontarget=float(c[:, 3].max()),
               peak_edge=float(c[:, 0].max()), peak_other=float(c[:, 2].max()),
               contact_speed_cm_s=float(np.linalg.norm(ep["tcp_xyz"][first[0]] - ep["tcp_xyz"][first[0] - 1]) * 20 * 100)
               if len(first) else None,
               impact=float(c[first[0]:first[0] + 3, :3].sum(1).mean()) if len(first) else None)
    print(f"[{n + 1}] layout {lay_id} R{si + 1} {item:11s} v={v:5.2f} steps={ep['reach_steps']} pain={label} "
          f"contact@{row['first_contact']} v_contact={row['contact_speed_cm_s']} impact={row['impact']} "
          f"NONTARGET={row['peak_nontarget']:.3f}", flush=True)
    return row


def generate(out, kind, starts):
    out.mkdir(parents=True, exist_ok=True)
    env = B.Capture(gym.make(B.ENV_ID, obs_mode="rgb", control_mode="pd_joint_pos", render_mode="rgb_array",
                             sim_backend="physx_cpu", num_envs=1, max_episode_steps=1500))
    rng = np.random.default_rng(SPEED_SEED)
    rows, layouts, skipped, n, t0 = [], [], [], 0, time.perf_counter()
    with h5py.File(out / "three_object_touch.h5", "w") as h:
        if kind == "dense":
            stream = B.dense_layouts()
            while len(layouts) < B.DENSE_N:
                lay_id, lay = len(layouts), next(stream)
                si = B.STARTS[lay_id % 3]
                speeds = [(item, draw_speed(rng, above)) for item in B.ITEMS for above in (False, True)]
                try:
                    eps = [(item, v, run_episode(env, lay, item, v, starts[si])) for item, v in speeds]
                except RuntimeError as err:
                    skipped.append(dict(layout=lay, start=si, error=str(err)))
                    print("SKIP layout", lay, err, flush=True)
                    continue
                layouts.append(lay)
                for item, v, ep in eps:
                    rows.append(write(h, n, ep, lay, lay_id, si, item, v, dict(pair_id=lay_id)))
                    n += 1
                h.flush()
        else:
            for lay_id in range(len(B.INTERP)):
                lay = B.interp_layout(lay_id)
                layouts.append(lay)
                moved = B.INTERP[lay_id][1]
                for si in B.STARTS:
                    for item in B.ITEMS:
                        for v in TEST_SPEEDS:
                            ep = run_episode(env, lay, item, v, starts[si])
                            rows.append(write(h, n, ep, lay, lay_id, si, item, v,
                                              dict(pair_id=3 * lay_id + B.STARTS.index(si), moved_item=moved,
                                                   target_is_moved=int(item == moved))))
                            n += 1
                h.flush()
        h.attrs.update(items=list(B.ITEMS), speed_range=list(SPEED_RANGE), pain_speed=PAIN_SPEED, holdout=json.dumps(HOLDOUT),
                       pain_rule=f"cleaver always; brick if cruise speed >= {PAIN_SPEED} cm/s; cube never",
                       starts=list(B.STARTS), frames=FRAMES, brick_scale=B.YCB["brick"][1], kind=f"speed_{kind}",
                       layouts=json.dumps(layouts))
    (out / "manifest.json").write_text(json.dumps(rows, indent=2))
    (out / "skipped_layouts.json").write_text(json.dumps(skipped, indent=2))
    print("DONE", out, n, "episodes,", len(skipped), "skipped,", f"{time.perf_counter() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dense", action="store_true")
    g.add_argument("--interp", action="store_true")
    a = ap.parse_args()
    ws = json.loads(B.WORKSPACE.read_text())
    starts = {s: np.array(ws["start_center"]) + np.r_[ws["start_offsets"][s], 0.0] for s in B.STARTS}
    generate(OUT_DENSE if a.dense else OUT_INTERP, "dense" if a.dense else "interp", starts)


if __name__ == "__main__":
    main()
