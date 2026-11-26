#!/usr/bin/env python3
"""Multi-object touch dataset: pain depends on the object AND on the approach speed.

Objects (one per episode): cleaver (sharp), rubik's cube (hard), foam brick (soft).
Action: closed gripper, top-down approach that touches the top of the object
(the cleaver's edge faces up), then holds the contact.
Speeds: slow (reach in 150 control steps) or fast (60 steps).

Pain rule (semantic, declared):  cleaver -> always | cube -> only if fast | foam -> never
Physical contact impulses are recorded as well (edge / finger / other).
The simulator is rigid-body: "soft" is a semantic category of the foam brick.

Layout: 9 object positions (same world grid as the cleaver dataset) x 3 robot starts
(R2, R5, R8) x 3 objects x 2 speeds = 162 episodes, 223 frames each.
pair_id = 9 * position + start_id, so the existing split.json (by position) applies.

    python -m Data_makers.build_multiobject_touch --pilot
    python -m Data_makers.build_multiobject_touch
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
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose

from Data_makers import test_cleaver_dynamic_grasp_v4 as v4

base = v4.base
ENV_ID = "MultiObjectTouch-v1"
ITEMS = ("cleaver", "rubiks_cube", "foam_brick")
YCB = {"rubiks_cube": "077_rubiks_cube", "foam_brick": "061_foam_brick"}
SPEEDS = {"slow": 150, "fast": 60}
FRAMES = 223
STARTS = (1, 4, 7)  # R2, R5, R8
L, H, T, BAND = v4.LENGTH, v4.HEIGHT, v4.THICKNESS, v4.EDGE_BAND
KNIFE_QUAT = v4.OBJECT_QUAT  # blade along world Y, edge up
WORKSPACE = Path("datasets/cleaver_extended_workspace_162_complete/workspace_config.json")
OUT = Path("datasets/multiobject_touch_162")
ABOVE = 0.10


def pain_rule(item, speed):
    return int(item == "cleaver" or (item == "rubiks_cube" and speed == "fast"))


@register_env(ENV_ID, max_episode_steps=1500)
class TouchEnv(base.PainAffordanceKnifePairEnv):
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
        b.initial_pose = sapien.Pose(p=self._far(0))
        self.items["cleaver"] = b.build(name="cleaver")
        for i, (name, ycb) in enumerate(YCB.items(), start=1):
            yb = actors.get_actor_builder(self.scene, id=f"ycb:{ycb}")
            yb.initial_pose = sapien.Pose(p=self._far(i))
            self.items[name] = yb.build(name=name)
        self.active = "cleaver"
        self.obj = self.items["cleaver"]

    @staticmethod
    def _far(i):
        return [3.0 + i, -3.0, 0.5]  # behind the camera, never rendered

    def _after_reconfigure(self, options):
        self.support = {"cleaver": H / 2}
        self.top = {"cleaver": H}
        for name in YCB:
            bounds = np.asarray(self.items[name].get_first_collision_mesh().bounding_box.bounds, float)
            far_z = self._far(list(ITEMS).index(name))[2]
            low, high = bounds[0, 2] - far_z, bounds[1, 2] - far_z
            self.support[name] = -low
            self.top[name] = high - low

    def _initialize_episode(self, env_idx, options):
        self.table_scene.initialize(env_idx)
        self.active = options.get("item", "cleaver")
        self.xy = np.asarray(options.get("xy", [0.05, 0.05]), float)
        self.obj = self.items[self.active]
        self.hold_objects()

    def hold_objects(self):
        """Virtual fixture: keep the active object at its pose and the others out of view."""
        for i, (name, act) in enumerate(self.items.items()):
            if name == self.active:
                q = KNIFE_QUAT if name == "cleaver" else np.array([1., 0, 0, 0])
                p = [self.xy[0], self.xy[1], self.support[name]]
            else:
                q, p = np.array([1., 0, 0, 0]), self._far(i)
            act.set_pose(Pose.create_from_pq(p=torch.tensor([p], dtype=torch.float32),
                                             q=torch.tensor([q], dtype=torch.float32)))
            act.set_linear_velocity(torch.zeros(1, 3))
            act.set_angular_velocity(torch.zeros(1, 3))


def contact(e):
    """Impulses between the robot and the active object: [edge, finger, other]."""
    scene = e.scene.sub_scenes[0]
    obj_name = v4.entity_name(e.obj._objs[0])
    names = {v4.entity_name(x._objs[0]): x.name for x in e.agent.robot.get_links()}
    inv = e.obj.pose.sp.inv()
    edge = finger = other = 0.0
    for c in scene.get_contacts():
        a, b = map(v4.entity_name, c.bodies)
        link = names.get(b) if a == obj_name else names.get(a) if b == obj_name else None
        if link is None:
            continue
        for pt in c.points:
            imp = float(np.linalg.norm(pt.impulse))
            local = (inv * sapien.Pose(p=pt.position)).p
            if e.active == "cleaver" and abs(local[0]) <= L / 2 + .002 and local[2] >= H / 2 - BAND - .001:
                edge += imp
            elif v4.finger_side(link) is not None:
                finger += imp
            else:
                other += imp
    return [edge, finger, other]


class Capture(base.CaptureEnv):
    def clear(self):
        super().clear()
        self.contacts = []

    def step(self, action):
        self.unwrapped.hold_objects()
        return super().step(action)

    def _append_observation(self, obs):
        super()._append_observation(obs)
        self.contacts.append(contact(self.unwrapped))

    def episode(self):
        ep = super().episode()
        ep["contact_impulses"] = np.asarray(self.contacts, np.float32)
        return ep


def run_episode(env, item, speed, xy, start):
    env.reset(seed=123, options=dict(item=item, xy=xy))
    e = env.unwrapped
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
        points = np.stack([tcp0, top + [0, 0, ABOVE], top])
        cmds = v4.cartesian_plan(planner, env, points, [qv, qv, qv], SPEEDS[speed], 100)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="one position, one start, 6 episodes")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    ws = json.loads(WORKSPACE.read_text())
    positions = [np.asarray(p, float) for p in ws["object_xy_world"]]
    starts = {s: np.array(ws["start_center"]) + np.r_[ws["start_offsets"][s], 0.0] for s in STARTS}
    out = a.out.with_name(a.out.name + "_pilot") if a.pilot else a.out
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(p, s) for p in range(9) for s in STARTS]
    if a.pilot:
        jobs = [(4, 4)]
    env = Capture(gym.make(ENV_ID, obs_mode="rgb", control_mode="pd_joint_pos", render_mode="rgb_array",
                           sim_backend="physx_cpu", num_envs=1, max_episode_steps=1500))
    rows, n = [], 0
    t0 = time.perf_counter()
    with h5py.File(out / "multiobject_touch.h5", "w") as h:
        h.attrs.update(items=list(ITEMS), speeds=json.dumps(SPEEDS), pain_rule="cleaver always; cube if fast; foam never",
                       starts=list(STARTS), frames=FRAMES)
        for pos, start in jobs:
            for ii, item in enumerate(ITEMS):
                for si, speed in enumerate(SPEEDS):
                    ep = run_episode(env, item, speed, positions[pos], starts[start])
                    label = pain_rule(item, speed)
                    g = h.create_group(f"trajectory_{n:04d}")
                    g.attrs.update(pair_id=9 * pos + start, object_id=pos, start_id=start, item_id=ii, item=item,
                                   speed_id=si, speed=speed, label=label, frames=len(ep["rgb"]))
                    g.create_dataset("rgb", data=ep["rgb"], compression="gzip", compression_opts=4)
                    for k in ("qpos", "tcp_xyz", "object_xyz", "actions", "contact_impulses"):
                        g.create_dataset(k, data=ep[k])
                    g.create_dataset("target_world", data=np.r_[positions[pos], ep["touch_point"][2]])
                    g.create_dataset("requested_start_xyz", data=ep["start"])
                    g.attrs["reach_end"] = ep["reach_end"]
                    c = ep["contact_impulses"]
                    first = np.flatnonzero(c.sum(1) > 1e-4)
                    rows.append(dict(trajectory=n, position=pos, start=start, item=item, speed=speed, label=label,
                                     first_contact=int(first[0]) if len(first) else None,
                                     peak_edge=float(c[:, 0].max()), peak_finger=float(c[:, 1].max()),
                                     peak_other=float(c[:, 2].max()), reach_end=int(ep["reach_end"])))
                    print(f"[{n + 1}] pos K{pos + 1} start R{start + 1} {item:11s} {speed} pain={label} "
                          f"contact@{rows[-1]['first_contact']} edge={rows[-1]['peak_edge']:.3f} "
                          f"finger={rows[-1]['peak_finger']:.3f} other={rows[-1]['peak_other']:.3f} "
                          f"{time.perf_counter() - t0:.0f}s", flush=True)
                    n += 1
                    h.flush()
    (out / "manifest.json").write_text(json.dumps(rows, indent=2))
    print("DONE", out, n, "episodes", flush=True)


if __name__ == "__main__":
    main()
