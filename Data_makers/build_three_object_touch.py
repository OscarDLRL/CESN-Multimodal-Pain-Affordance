#!/usr/bin/env python3
"""Three-object touch dataset (v2): all three objects are on the table in every episode.

Objects: cleaver (sharp, largest), foam brick scaled x BRICK_SCALE (medium), rubik's cube (smallest).
Pain rule (semantic, declared):  cleaver -> always | brick -> only if fast | cube -> never
Static vision alone can no longer tell what will be touched: the target has to come from the motion.

Layout l (9): objects placed on the 3 slots of TRIANGLE with permutation PERMS[l % 6], the whole
triangle shifted by SHIFTS[l]. Each layout x 3 targets x 2 speeds x 3 robot starts (R2, R5, R8)
= 162 episodes, 223 frames each. pair_id = 3 * layout + start index -> split by layout.
All three objects are held by a virtual fixture; contacts with the non-target objects are recorded
(they must stay zero).

    python -m Data_makers.build_three_object_touch --preview out.png   # reference frames of the layouts
    python -m Data_makers.build_three_object_touch --pilot             # layout 0, start R5, 6 episodes
    python -m Data_makers.build_three_object_touch
    python -m Data_makers.build_three_object_touch --interp            # interpolation test set (108)
    python -m Data_makers.build_three_object_touch --dense             # dense random training set (216)
"""
import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import h5py
import numpy as np
import sapien
import torch
from mani_skill import ASSET_DIR
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose
from PIL import Image

from Data_makers import test_cleaver_dynamic_grasp_v4 as v4

base = v4.base
ENV_ID = "ThreeObjectTouch-v1"
ITEMS = ("cleaver", "brick", "rubiks_cube")
YCB = {"brick": ("061_foam_brick", 1.5), "rubiks_cube": ("077_rubiks_cube", 1.0)}
L, H, T, BAND = v4.LENGTH, v4.HEIGHT, v4.THICKNESS, v4.EDGE_BAND
KNIFE_QUAT = v4.OBJECT_QUAT  # blade along world Y, edge up, handle towards +Y
SPEEDS = {"slow": 150, "fast": 60}
FRAMES = 223
STARTS = (1, 4, 7)  # R2, R5, R8
WORKSPACE = Path("datasets/cleaver_extended_workspace_162_complete/workspace_config.json")
OUT = Path("datasets/three_object_touch_162")
ABOVE = 0.10
# v2 trajectory: ONE velocity profile over the whole path (smooth acceleration during the first ACCEL
# fraction of the time, then constant cruise speed), no stop at the via point, and the end point PRESS
# below the top surface, so the contact happens at cruise speed (fast touches really are faster).
PRESS, ACCEL = 0.015, 0.3


def pain_rule(item, speed):
    return int(item == "cleaver" or (item == "brick" and speed == "fast"))


def ycb_builder(scene, ycb_id, scale):
    d = Path(ASSET_DIR) / "assets/mani_skill2_ycb/models" / ycb_id
    b = scene.create_actor_builder()
    b.add_multiple_convex_collisions_from_file(filename=str(d / "collision.ply"), scale=[scale] * 3, density=1000)
    b.add_visual_from_file(filename=str(d / "textured.obj"), scale=[scale] * 3)
    return b


@register_env(ENV_ID, max_episode_steps=1500)
class ThreeObjectEnv(base.PainAffordanceKnifePairEnv):
    def _load_scene(self, options):
        self.table_scene = TableSceneBuilder(env=self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        self.items = {}
        b = self.scene.create_actor_builder()
        mat = sapien.physx.PhysxMaterial(static_friction=1.0, dynamic_friction=.8, restitution=0.)

        def box(center, half, color):
            p = sapien.Pose(p=center)
            b.add_box_collision(pose=p, half_size=half, material=mat)
            b.add_box_visual(pose=p, half_size=half, material=sapien.render.RenderMaterial(base_color=color))
        box([0, 0, -BAND / 2], [L / 2, T / 2, (H - BAND) / 2], [.68, .70, .73, 1])
        box([0, 0, H / 2 - BAND / 2], [L / 2, T / 2, BAND / 2], [.85, .86, .88, 1])
        box([L / 2 + .06, 0, -H / 2 + .018], [.06, .012, .014], [.10, .10, .11, 1])
        b.initial_pose = sapien.Pose(p=[3.0, -3.0, .5])
        self.items["cleaver"] = b.build(name="cleaver")
        for i, (name, (ycb, s)) in enumerate(YCB.items(), start=1):
            yb = ycb_builder(self.scene, ycb, s)
            yb.initial_pose = sapien.Pose(p=[3.0 + i, -3.0, .5])
            self.items[name] = yb.build(name=name)
        self.layout = {}
        self.obj = self.items["cleaver"]

    def _after_reconfigure(self, options):
        self.support = {"cleaver": H / 2}
        self.top = {"cleaver": H}
        for i, name in enumerate(YCB, start=1):
            bb = np.asarray(self.items[name].get_first_collision_mesh().bounding_box.bounds, float)
            self.support[name] = -(bb[0, 2] - .5)
            self.top[name] = bb[1, 2] - bb[0, 2]
        print({k: round(v, 3) for k, v in self.top.items()}, "top heights [m]")

    def _initialize_episode(self, env_idx, options):
        self.table_scene.initialize(env_idx)
        lay = options.get("layout", dict(zip(ITEMS, CANDIDATES["row_x"])))
        self.layout = {k: np.asarray(v, float) for k, v in lay.items()}
        self.obj = self.items[options.get("target", "cleaver")]  # object_xyz is recorded for the target
        self.hold_objects()

    def hold_objects(self):
        """Virtual fixture: every object stays at its layout pose."""
        for name, act in self.items.items():
            xy = self.layout[name]
            q = KNIFE_QUAT if name == "cleaver" else np.array([1., 0, 0, 0])
            act.set_pose(Pose.create_from_pq(p=torch.tensor([[xy[0], xy[1], self.support[name]]], dtype=torch.float32),
                                             q=torch.tensor([q], dtype=torch.float32)))
            act.set_linear_velocity(torch.zeros(1, 3))
            act.set_angular_velocity(torch.zeros(1, 3))


# Candidate slot sets (world XY of the touch point of each object). Cleaver touch point = blade centre.
CANDIDATES = {
    "row_x": [(-0.06, 0.02), (0.06, 0.02), (0.18, 0.02)],
    "row_y": [(0.05, -0.16), (0.05, -0.02), (0.05, 0.12)],
    "tri":   [(-0.04, -0.12), (0.12, -0.08), (0.04, 0.08)],
    "tri_wide": [(-0.07, -0.16), (0.12, -0.12), (0.02, 0.08)],
}
PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]  # slot j holds ITEMS[perm[j]]
TRIANGLE = CANDIDATES["tri_wide"]
SHIFTS = [(0, 0), (0, 0), (0, 0), (.03, 0), (0, .03), (-.03, 0),
          (0, -.03), (.03, .03), (-.03, -.03)]
N_LAYOUTS = len(SHIFTS)


def layout(l):
    perm, d = PERMS[l % 6], np.asarray(SHIFTS[l])
    return {ITEMS[i]: (np.asarray(TRIANGLE[j]) + d).tolist() for j, i in enumerate(perm)}


# Interpolation set (fixed geometrically BEFORE any result): in each layout ONE object is moved to an
# interior point of the convex hull of its own positions in the 9 training layouts, as far as possible
# from all of them (7.9-12.5 cm); the other two stay on unshifted triangle slots. Constraints: cleaver
# blade+handle >= 8.5 cm from the others, brick-cube >= 13 cm. Two layouts per moved object.
# (permutation of the triangle slots, moved object, its new XY, distance to nearest seen position [cm])
INTERP = [((1, 2, 0), "cleaver", (0.020, -0.030), 11.4),
          ((2, 1, 0), "cleaver", (0.020, -0.030), 11.4),
          ((2, 0, 1), "brick", (-0.030, -0.035), 12.5),
          ((0, 2, 1), "brick", (0.015, -0.035), 11.3),
          ((1, 0, 2), "rubiks_cube", (0.020, -0.065), 11.1),
          ((1, 2, 0), "rubiks_cube", (0.045, -0.095), 7.9)]


def interp_layout(k):
    perm, moved, xy, _ = INTERP[k]
    lay = {ITEMS[i]: list(TRIANGLE[j]) for j, i in enumerate(perm)}
    lay[moved] = list(xy)
    return lay


# Dense training set (option B): random layouts over the whole workspace, one robot start per layout
# (cycling R2, R5, R8). Rejection rules, fixed before any result: same clearances as INTERP, and no
# object closer than DENSE_EXCLUDE to any position of the SAME object in the interpolation set.
# Region/seed: first combination whose 30 training layouts contain every interpolation position
# inside each object's convex hull (geometric criterion only).
DENSE_LO, DENSE_HI, DENSE_SEED = (-0.12, -0.22), (0.17, 0.11), 2
DENSE_N, DENSE_TRAIN, DENSE_EXCLUDE = 36, 30, 0.04


def clear(lay):
    c = np.asarray(lay["cleaver"])
    a, b = c + [0, -0.09], c + [0, 0.21]
    for o in ("brick", "rubiks_cube"):
        p = np.asarray(lay[o])
        t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        if np.linalg.norm(p - (a + t * (b - a))) < 0.085:
            return False
    return np.linalg.norm(np.asarray(lay["brick"]) - np.asarray(lay["rubiks_cube"])) >= 0.13


def dense_layouts():
    """Infinite deterministic stream of valid random layouts."""
    test = {o: np.array([interp_layout(k)[o] for k in range(len(INTERP))]) for o in ITEMS}
    rng = np.random.default_rng(DENSE_SEED)
    while True:
        lay = {o: rng.uniform(DENSE_LO, DENSE_HI) for o in ITEMS}
        if clear(lay) and all(np.linalg.norm(test[o] - lay[o], axis=1).min() >= DENSE_EXCLUDE for o in ITEMS):
            yield {o: v.tolist() for o, v in lay.items()}


def preview(out, names, interp=False):
    env = gym.make(ENV_ID, obs_mode="rgb", control_mode="pd_joint_pos", render_mode="rgb_array",
                   sim_backend="physx_cpu", num_envs=1)
    tiles = []
    for name in (["interp"] if interp else names):
        row = []
        for k, perm in enumerate(PERMS):
            layout = interp_layout(k) if interp else {ITEMS[i]: CANDIDATES[name][j] for j, i in enumerate(perm)}
            obs, _ = env.reset(seed=0, options=dict(layout=layout))
            for _ in range(3):
                env.unwrapped.hold_objects()
                q = env.unwrapped.agent.robot.get_qpos()[0, :7].cpu().numpy()
                obs, *_ = env.step(np.r_[q, 1.].astype(np.float32))
            row.append(base.observation_rgb(obs))
        tiles.append(np.concatenate(row, 1))
        print(name, "ok")
    img = np.concatenate(tiles, 0)
    Image.fromarray(img).resize((img.shape[1] * 2, img.shape[0] * 2), Image.LANCZOS).save(out)
    print("saved", out)


def contact(e, target):
    """Impulses robot<->objects: [target edge, target finger, target other, non-target objects]."""
    scene = e.scene.sub_scenes[0]
    objs = {v4.entity_name(a._objs[0]): n for n, a in e.items.items()}
    links = {v4.entity_name(x._objs[0]): x.name for x in e.agent.robot.get_links()}
    inv = e.items[target].pose.sp.inv()
    edge = finger = other = nontarget = 0.0
    for c in scene.get_contacts():
        a, b = map(v4.entity_name, c.bodies)
        if a in objs and b in links:
            obj, link = objs[a], links[b]
        elif b in objs and a in links:
            obj, link = objs[b], links[a]
        else:
            continue
        for pt in c.points:
            imp = float(np.linalg.norm(pt.impulse))
            if obj != target:
                nontarget += imp
                continue
            local = (inv * sapien.Pose(p=pt.position)).p
            if target == "cleaver" and abs(local[0]) <= L / 2 + .002 and local[2] >= H / 2 - BAND - .001:
                edge += imp
            elif v4.finger_side(link) is not None:
                finger += imp
            else:
                other += imp
    return [edge, finger, other, nontarget]


class Capture(base.CaptureEnv):
    target = "cleaver"

    def clear(self):
        super().clear()
        self.contacts = []

    def step(self, action):
        self.unwrapped.hold_objects()
        return super().step(action)

    def _append_observation(self, obs):
        super()._append_observation(obs)
        self.contacts.append(contact(self.unwrapped, self.target))

    def episode(self):
        ep = super().episode()
        ep["contact_impulses"] = np.asarray(self.contacts, np.float32)
        return ep


def ik_path(planner, env, points, quat, knots_per_m=500):
    """Joint path along straight segments through `points` (same IK rules as v4.cartesian_plan);
    returns (arc length of each knot [m], joint configurations [K, 7])."""
    backend = planner.planner
    q = backend.pad_qpos(base.get_qpos(env).astype(float))
    idx = np.asarray(backend.move_group_joint_indices, dtype=int)
    mask = np.ones(len(q), dtype=bool)
    mask[idx] = False
    s_all, path, s0 = [0.0], [q[idx].copy()], 0.0
    for seg in range(len(points) - 1):
        a, b = points[seg], points[seg + 1]
        length = float(np.linalg.norm(b - a))
        knots = max(10, int(np.ceil(length * knots_per_m)))
        for k in range(1, knots + 1):
            p = a + (b - a) * k / knots
            pose = planner._transform_pose_for_planning(sapien.Pose(p=p, q=quat))
            target = backend.transform_goal_to_wrt_base(np.r_[pose.p, pose.q])
            cands = []
            for attempts in (1, 20):
                status, sols = backend.IK(target, q.copy(), mask=mask.tolist(), n_init_qpos=attempts, threshold=.001)
                if status == "Success":
                    for v in sols:
                        v = np.asarray(v, float)
                        if v.shape == q.shape and np.isfinite(v).all():
                            d = v[idx] - q[idx]
                            cands.append((float(np.max(np.abs(d))), float(np.linalg.norm(d)), v.copy()))
                if cands and min(c[0] for c in cands) <= .15:
                    break
            if not cands:
                raise RuntimeError(f"IK failed segment {seg + 1}, knot {k}/{knots}: {status}")
            jump, _, q = min(cands, key=lambda c: (c[0], c[1]))
            if jump > .15:
                raise RuntimeError(f"IK discontinuity segment {seg + 1}, knot {k}/{knots}: {jump:.4f} rad")
            path.append(q[idx].copy())
            s_all.append(s0 + length * k / knots)
        s0 += length
    return np.asarray(s_all), np.asarray(path)


def time_profile(steps, accel=ACCEL):
    """Normalised arc length at each of steps+1 commands: velocity ramps up smoothly (smoothstep in
    velocity) during the first `accel` of the time, then stays constant until the end."""
    u = np.linspace(0, 1, steps + 1)
    x = np.clip(u / accel, 0, 1)
    v = x * x * (3 - 2 * x)
    s = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2)])
    return s / s[-1]


def continuous_plan(planner, env, points, quat, steps):
    s, path = ik_path(planner, env, points, quat)
    target = time_profile(steps) * s[-1]
    cmds = np.column_stack([np.interp(target, s, path[:, j]) for j in range(path.shape[1])])
    jump = float(np.max(np.abs(np.diff(cmds, axis=0))))
    if jump > .15:
        raise RuntimeError(f"execution jump {jump:.3f} rad")
    return cmds


def run_episode(env, lay, item, speed, start):
    env.target = item
    env.reset(seed=123, options=dict(layout=lay, target=item))
    e = env.unwrapped
    xy = lay[item]
    top = np.array([xy[0], xy[1], e.top[item]])
    qv = np.asarray(e.agent.build_grasp_pose(np.array([0., 0., -1.]), np.array([1., 0., 0.]), top).q, float)
    planner = base.new_planner(env, vis=False)
    try:
        if not base.planner_step_ok(planner.move_to_pose_with_RRTConnect(sapien.Pose(p=start, q=qv))):
            raise RuntimeError("preparation failed")
        planner.close_gripper()
        e.hold_objects()
        env.restart_capture_from_current_state()
        tcp0 = base.get_tcp_xyz(env).astype(float)
        points = np.stack([tcp0, top + [0, 0, ABOVE], top - [0, 0, PRESS]])
        cmds = continuous_plan(planner, env, points, qv, SPEEDS[speed])
        for q in cmds[1:]:
            env.step(np.r_[q, -1.].astype(np.float32))
        reach_end = len(env.rgb) - 1
        while len(env.rgb) < FRAMES:
            env.step(np.r_[cmds[-1], -1.].astype(np.float32))
        ep = env.episode()
        ep.update(reach_end=reach_end, touch_point=top, start=np.asarray(start, float))
        return ep
    finally:
        planner.close()


def generate_dense(out, starts):
    """DENSE_N layouts x 1 start x 3 targets x 2 speeds. A layout where any episode fails to plan is
    skipped (logged) and the next layout of the stream is used, so the set stays balanced."""
    out.mkdir(parents=True, exist_ok=True)
    env = Capture(gym.make(ENV_ID, obs_mode="rgb", control_mode="pd_joint_pos", render_mode="rgb_array",
                           sim_backend="physx_cpu", num_envs=1, max_episode_steps=1500))
    stream, layouts, skipped, rows, n, t0 = dense_layouts(), [], [], [], 0, time.perf_counter()
    with h5py.File(out / "three_object_touch.h5", "w") as h:
        while len(layouts) < DENSE_N:
            lay_id = len(layouts)
            si = STARTS[lay_id % 3]
            lay = next(stream)
            try:
                eps = [(ii, item, vi, speed, run_episode(env, lay, item, speed, starts[si]))
                       for ii, item in enumerate(ITEMS) for vi, speed in enumerate(SPEEDS)]
            except RuntimeError as err:
                skipped.append(dict(layout=lay, start=si, error=str(err)))
                print("SKIP layout", lay, err, flush=True)
                continue
            layouts.append(lay)
            for ii, item, vi, speed, ep in eps:
                label = pain_rule(item, speed)
                g = h.create_group(f"trajectory_{n:04d}")
                g.attrs.update(pair_id=lay_id, layout_id=lay_id, start_id=si, item_id=ii, item=item, speed_id=vi,
                               speed=speed, label=label, frames=len(ep["rgb"]), reach_end=ep["reach_end"])
                g.create_dataset("rgb", data=ep["rgb"], compression="gzip", compression_opts=4)
                for k in ("qpos", "tcp_xyz", "object_xyz", "actions", "contact_impulses"):
                    g.create_dataset(k, data=ep[k])
                g.create_dataset("target_world", data=ep["touch_point"])
                g.create_dataset("objects_xy", data=np.array([lay[i] for i in ITEMS], np.float32))
                g.create_dataset("requested_start_xyz", data=ep["start"])
                c = ep["contact_impulses"]
                first = np.flatnonzero(c[:, :3].sum(1) > 1e-4)
                rows.append(dict(trajectory=n, layout=lay_id, start=si, item=item, speed=speed, label=label,
                                 first_contact=int(first[0]) if len(first) else None,
                                 peak_edge=float(c[:, 0].max()), peak_finger=float(c[:, 1].max()),
                                 peak_other=float(c[:, 2].max()), peak_nontarget=float(c[:, 3].max()),
                                 reach_end=int(ep["reach_end"]),
                                 contact_speed_cm_s=float(np.linalg.norm(ep["tcp_xyz"][first[0]] - ep["tcp_xyz"][first[0] - 1]) * 20 * 100)
                                 if len(first) else None, peak_impulse=float(c[:, :3].sum(1).max())))
                n += 1
            h.flush()
            print(f"layout {lay_id} R{si + 1} done ({n} episodes, {time.perf_counter() - t0:.0f}s)", flush=True)
        h.attrs.update(items=list(ITEMS), speeds=json.dumps(SPEEDS), pain_rule="cleaver always; brick if fast; cube never",
                       starts=list(STARTS), frames=FRAMES, brick_scale=YCB["brick"][1], kind="dense",
                       layouts=json.dumps(layouts), dense_train_layouts=DENSE_TRAIN)
    (out / "manifest.json").write_text(json.dumps(rows, indent=2))
    (out / "skipped_layouts.json").write_text(json.dumps(skipped, indent=2))
    print("DONE", out, n, "episodes,", len(skipped), "layouts skipped", flush=True)


def generate(out, jobs, starts, layout_fn=layout, n_layouts=N_LAYOUTS, kind="grid"):
    out.mkdir(parents=True, exist_ok=True)
    env = Capture(gym.make(ENV_ID, obs_mode="rgb", control_mode="pd_joint_pos", render_mode="rgb_array",
                           sim_backend="physx_cpu", num_envs=1, max_episode_steps=1500))
    rows, n, t0 = [], 0, time.perf_counter()
    with h5py.File(out / "three_object_touch.h5", "w") as h:
        h.attrs.update(items=list(ITEMS), speeds=json.dumps(SPEEDS), pain_rule="cleaver always; brick if fast; cube never",
                       starts=list(STARTS), frames=FRAMES, brick_scale=YCB["brick"][1], kind=kind,
                       layouts=json.dumps([layout_fn(l) for l in range(n_layouts)]))
        for lay_id, si in jobs:
            lay = layout_fn(lay_id)
            for ii, item in enumerate(ITEMS):
                for vi, speed in enumerate(SPEEDS):
                    ep = run_episode(env, lay, item, speed, starts[si])
                    label = pain_rule(item, speed)
                    g = h.create_group(f"trajectory_{n:04d}")
                    g.attrs.update(pair_id=3 * lay_id + STARTS.index(si), layout_id=lay_id, start_id=si,
                                   item_id=ii, item=item, speed_id=vi, speed=speed, label=label,
                                   frames=len(ep["rgb"]), reach_end=ep["reach_end"])
                    if kind == "interpolation":
                        moved = INTERP[lay_id][1]
                        g.attrs.update(moved_item=moved, target_is_moved=int(item == moved))
                    g.create_dataset("rgb", data=ep["rgb"], compression="gzip", compression_opts=4)
                    for k in ("qpos", "tcp_xyz", "object_xyz", "actions", "contact_impulses"):
                        g.create_dataset(k, data=ep[k])
                    g.create_dataset("target_world", data=ep["touch_point"])
                    g.create_dataset("objects_xy", data=np.array([lay[i] for i in ITEMS], np.float32))
                    g.create_dataset("requested_start_xyz", data=ep["start"])
                    c = ep["contact_impulses"]
                    first = np.flatnonzero(c[:, :3].sum(1) > 1e-4)
                    rows.append(dict(trajectory=n, layout=lay_id, start=si, item=item, speed=speed, label=label,
                                     first_contact=int(first[0]) if len(first) else None,
                                     peak_edge=float(c[:, 0].max()), peak_finger=float(c[:, 1].max()),
                                     peak_other=float(c[:, 2].max()), peak_nontarget=float(c[:, 3].max()),
                                     reach_end=int(ep["reach_end"]),
                                     contact_speed_cm_s=float(np.linalg.norm(ep["tcp_xyz"][first[0]] - ep["tcp_xyz"][first[0] - 1]) * 20 * 100)
                                     if len(first) else None,
                                     peak_impulse=float(c[:, :3].sum(1).max())))
                    r = rows[-1]
                    print(f"[{n + 1}] layout {lay_id} R{si + 1} {item:11s} {speed} pain={label} "
                          f"contact@{r['first_contact']} reach_end={r['reach_end']} edge={r['peak_edge']:.3f} "
                          f"finger={r['peak_finger']:.3f} other={r['peak_other']:.3f} "
                          f"NONTARGET={r['peak_nontarget']:.3f} v_contact={r['contact_speed_cm_s']} cm/s "
                          f"{time.perf_counter() - t0:.0f}s", flush=True)
                    n += 1
                    h.flush()
    (out / "manifest.json").write_text(json.dumps(rows, indent=2))
    print("DONE", out, n, "episodes", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path, help="write a PNG of candidate layouts and exit")
    ap.add_argument("--layouts", nargs="+", default=["tri_wide"])
    ap.add_argument("--pilot", action="store_true", help="layout 0, start R5, 6 episodes")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--interp", action="store_true", help="interpolation set (6 layouts, 108 episodes)")
    ap.add_argument("--dense", action="store_true", help="dense random training set (36 layouts, 216 episodes)")
    a = ap.parse_args()
    if a.preview:
        return preview(a.preview, a.layouts, a.interp)
    ws = json.loads(WORKSPACE.read_text())
    starts = {s: np.array(ws["start_center"]) + np.r_[ws["start_offsets"][s], 0.0] for s in STARTS}
    if a.dense:
        return generate_dense(a.out or Path("datasets/three_object_touch_dense_216"), starts)
    if a.interp:
        out = a.out or Path("datasets/three_object_touch_interp_108")
        jobs = [(l, s) for l in range(len(INTERP)) for s in STARTS]
        return generate(out, jobs, starts, interp_layout, len(INTERP), "interpolation")
    out = a.out or OUT
    jobs = [(0, 4)] if a.pilot else [(l, s) for l in range(N_LAYOUTS) for s in STARTS]
    generate(out.with_name(out.name + "_pilot") if a.pilot else out, jobs, starts)


if __name__ == "__main__":
    main()
