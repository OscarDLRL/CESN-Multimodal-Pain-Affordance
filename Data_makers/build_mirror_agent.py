#!/usr/bin/env python3
"""Mirror-agent dataset (DMBN-style observation of another robot): a SECOND Panda on the opposite side of
the table performs the recorded touches, while the observer's own Panda stays still at its start pose.

For each recorded episode of the three-object task (dense / interp):
  * TCP world pose of the recorded episode at every frame (forward kinematics of the recorded joints);
  * the other Panda (base at x=+0.615, rotated 180 deg about z) puts its TCP on the SAME world position at
    every frame (same target, same speed profile, same contact frame), with the gripper rotated 180 deg
    about the vertical (closed parallel gripper, visually equivalent). Its joints come from IK. Because the
    other base is the own base rotated by 180 deg about the world z axis, the other robot's IK for pose
    (p, Rz(pi) q) equals the own robot's IK for ((-px, -py, pz), q): the own planner is reused unchanged;
  * the observer Panda stays still in a folded posture (OBSERVER_Q, gripper closed as in its episodes),
    out of the other robot's workspace: it only watches.
Kinematic rendering (no physics): labels, contact frame, objects and timing are those of the source
episode. The source episode's OWN joint trajectory (qpos) is kept: it is the "mirror" ground truth, i.e.
what the observer would execute to produce the same effect. The other robot's joints are stored as
qpos_other (never used as an input by the CESN).

Run in the maniskill-data env, from the repository root:
    python -m Data_makers.build_mirror_agent --preview mirror_preview.png
    python -m Data_makers.build_mirror_agent --src interp --shard 0 4
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import gymnasium as gym
import h5py
import numpy as np
import sapien
import torch
from mani_skill.agents.robots.panda.panda import Panda
from mani_skill.utils.registration import register_env
from PIL import Image

from Data_makers import build_three_object_touch as three

base = three.base
ENV_ID = "ThreeObjectMirror-v1"
SOURCES = {"dense": Path("datasets/three_object_touch_dense_216/three_object_touch.h5"),
           "interp": Path("datasets/three_object_touch_interp_108/three_object_touch.h5")}
OUT = Path("datasets/mirror_panda")
# Placement of the other Panda (base position, yaw): DMBN case 1 = opposite side, case 2 = left side.
PLACEMENTS = {"opposite": ([0.615, 0.0, 0.0], np.pi), "left": ([0.0, 0.615, 0.0], -np.pi / 2),
              # "beside": same orientation as the observer, only translated (towards the camera side of the table)
              "beside": ([-0.45, -0.25, 0.0], 0.0)}
OWN_BASE = np.array([-0.615, 0.0, 0.0])
AGENT = "opposite"  # "self" = own robot re-rendered (no other robot): own data for another camera
# Cameras: "side" = the dataset camera; "ego" = DMBN-like view from the observer robot's point of view
# (behind and above its base, looking across the table).
CAMERAS = {"side": (base.CAMERA_EYE, base.CAMERA_TARGET), "ego": ([-0.32, -0.02, 0.82], [0.06, -0.05, 0.03]),
           # "center": side view centred between the two bases, so opposite robots appear mirror-symmetric
           "center": ([0.0, -1.25, 0.85], [0.0, 0.0, 0.15])}
CAMERA = "side"


def yaw_q(yaw):
    return [np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]


def rz(yaw):
    c, s_ = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
# Observer posture: folded back towards its base, out of the other robot's workspace (if it stayed at its
# own start pose its hand would overlap the other robot's hand, which starts at the same world point).
OBSERVER_Q = np.array([0.0, -0.9, 0.0, -2.9, 0.0, 2.1, 0.785, 0.0, 0.0], np.float32)


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


@register_env(ENV_ID, max_episode_steps=100000)
class MirrorEnv(three.ThreeObjectEnv):
    @property
    def _default_sensor_configs(self):
        from mani_skill.sensors.camera import CameraConfig
        from mani_skill.utils import sapien_utils
        eye, tgt = CAMERAS[CAMERA]
        return [CameraConfig("base_camera", pose=sapien_utils.look_at(eye=eye, target=tgt), width=256, height=256,
                             fov=1.0, near=0.01, far=100)]

    def _load_scene(self, options):
        super()._load_scene(options)
        self.other = None
        if AGENT == "self":
            return
        pos, yaw = PLACEMENTS[AGENT]
        loader = self.scene.create_urdf_loader()
        loader.fix_root_link = True
        loader.name = "other"
        parsed = loader.parse(str(Panda.urdf_path))
        b = parsed["articulation_builders"][0]
        b.initial_pose = sapien.Pose(p=pos, q=yaw_q(yaw))
        self.other = b.build(name="other_panda")
        # pedestal: the other base stands just beyond the table edge
        pb = self.scene.create_actor_builder()
        pb.add_box_visual(half_size=[0.09, 0.09, 0.46], material=sapien.render.RenderMaterial(base_color=[.35, .35, .38, 1]))
        pb.initial_pose = sapien.Pose(p=[pos[0], pos[1], -0.465])
        self.pedestal = pb.build_kinematic(name="other_pedestal")


def make_env():
    env = gym.make(ENV_ID, obs_mode="rgb", control_mode="pd_joint_pos", render_mode="rgb_array",
                   sim_backend="physx_cpu", num_envs=1)
    env.reset(seed=0)
    return env


def layout_of(g):
    return {name: np.asarray(xy, float) for name, xy in zip(three.ITEMS, g["objects_xy"][()])}


class Mirror:
    def __init__(self, env):
        self.env = env
        self.e = env.unwrapped
        self.robot = self.e.agent.robot
        self.other = self.e.other
        self.planner = base.new_planner(env, vis=False)
        self.backend = self.planner.planner
        self.idx = np.asarray(self.backend.move_group_joint_indices, dtype=int)

    def reset(self, g):
        item = three.ITEMS[int(g.attrs["item_id"])]
        self.env.reset(seed=123, options=dict(layout=layout_of(g), target=item))
        self.e.hold_objects()

    def tcp_poses(self, qpos):
        out = []
        for q in qpos:
            self.robot.set_qpos(torch.as_tensor(q[None]))
            p = self.e.agent.tcp.pose
            out.append(np.concatenate([base.unbatch(p.p), base.unbatch(p.q)]))
        return np.asarray(out, float)

    def ik(self, pose7, seed_full, mask, first):
        """Own-robot IK of the virtual pose; returns the full padded configuration closest to the seed."""
        # virtual pose for the OWN robot: own_base * inv(other_base) * (p, Rz(yaw) q); the gripper turns with
        # the other robot's body, so the orientation part reduces to the recorded q
        pos, yaw = PLACEMENTS[AGENT]
        p = rz(-yaw) @ (np.asarray(pose7[:3]) - np.asarray(pos)) + OWN_BASE
        pose = self.planner._transform_pose_for_planning(sapien.Pose(p=p, q=pose7[3:]))
        target = self.backend.transform_goal_to_wrt_base(np.r_[pose.p, pose.q])
        best = None
        # fallbacks (more restarts, then 3 mm) are only reached when the 1 mm solve fails, which happened for the
        # left placement only; the recorded-path TCP check (err > 5 mm -> error) still applies downstream
        tries = ((1, .001), (40, .001), (200, .001), (200, .003)) if not first else ((60, .001), (300, .001), (300, .003))
        for attempts, thr in tries:
            if best is not None and (first or best[0] <= .1):
                break
            status, sols = self.backend.IK(target, seed_full.copy(), mask=mask, n_init_qpos=attempts, threshold=thr)
            if status == "Success":
                for v in sols:
                    v = np.asarray(v, float)
                    d = float(np.max(np.abs(v[self.idx] - seed_full[self.idx])))
                    if best is None or d < best[0]:
                        best = (d, v)
            if best is not None and (first or best[0] <= .1):
                break
        if best is None:
            raise RuntimeError(f"IK failed: {status}")
        return best

    def other_path(self, qpos):
        tcp = self.tcp_poses(qpos)
        seed = self.backend.pad_qpos(qpos[0].astype(float))  # posture of the own start as first seed
        mask = np.ones(len(seed), bool)
        mask[self.idx] = False
        path, worst = [], 0.0
        for t in range(len(tcp)):
            jump, q = self.ik(tcp[t], seed, mask.tolist(), first=(t == 0))
            if t:
                worst = max(worst, jump)
            seed = q
            path.append(q[self.idx])
        path = np.asarray(path, np.float32)
        if worst > .15:
            raise RuntimeError(f"IK discontinuity {worst:.3f} rad")
        q_other = np.concatenate([path, qpos[:, 7:9]], 1)  # same finger opening (closed)
        return q_other, worst

    def render(self, qpos, q_other):
        rgb = np.empty((len(qpos), 256, 256, 3), np.uint8)
        for t in range(len(qpos)):
            if self.other is None:  # own robot, re-rendered
                self.robot.set_qpos(torch.as_tensor(qpos[t][None]))
            else:
                obs_q = OBSERVER_Q.copy()
                obs_q[7:] = qpos[0, 7:9]
                self.robot.set_qpos(torch.as_tensor(obs_q[None]))  # observer: still, folded
                self.other.set_qpos(torch.as_tensor(q_other[t][None]))
            self.e.hold_objects()
            rgb[t] = base.observation_rgb(self.e.get_obs())
        return rgb

    def check_tcp(self, q_other, qpos, every=20):
        """Max distance between the other TCP and the recorded TCP (must be ~0)."""
        links = {l.name: l for l in self.other.get_links()}
        tcp_link = next(l for n, l in links.items() if n.endswith("panda_hand_tcp"))
        ref = self.tcp_poses(qpos[::every])[:, :3]
        err = []
        for i, t in enumerate(range(0, len(qpos), every)):
            self.other.set_qpos(torch.as_tensor(q_other[t][None]))
            err.append(np.linalg.norm(base.unbatch(tcp_link.pose.p) - ref[i]))
        return float(max(err))


def episode(mir, qpos):
    """-> (q_other or None, max joint step, max TCP error); the own robot re-rendered has no other robot."""
    if mir.other is None:
        return None, 0.0, 0.0
    q_other, worst = mir.other_path(qpos)
    return q_other, worst, mir.check_tcp(q_other, qpos)


def preview(out, n=4):
    env = make_env()
    mir = Mirror(env)
    tiles = []
    with h5py.File(SOURCES["interp"], "r") as src:
        keys = sorted(k for k in src if k.startswith("trajectory_"))[1:n * 25:25]
        for k in keys:
            g = src[k]
            mir.reset(g)
            qpos = g["qpos"][()]
            q_other, worst, err = episode(mir, qpos)
            print(k, g.attrs["item"], g.attrs["speed"], f"max joint step {worst:.3f} rad, TCP error {1000 * err:.2f} mm")
            rgb = mir.render(qpos, q_other)
            orig = g["rgb"]
            tiles.append(np.concatenate([np.concatenate([orig[t], rgb[t]], 0) for t in (1, 60, 120, 180)], 1))
    Image.fromarray(np.concatenate(tiles, 0)).save(out)
    print("saved", out, "(per episode: top = own episode, bottom = mirror; frames 1, 60, 120, 180)")


def generate(src_name, shard):
    src_path = SOURCES[src_name]
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"{src_name}_part{shard[0]}of{shard[1]}.h5"
    env = make_env()
    mir = Mirror(env)
    t0, done = time.perf_counter(), 0
    with h5py.File(src_path, "r") as src, h5py.File(out, "a") as dst:
        dst.attrs.update(agent=AGENT, camera=CAMERA, source=str(src_path))
        keys = sorted(k for k in src if k.startswith("trajectory_"))[shard[0]::shard[1]]
        for k in keys:
            if k in dst:
                continue
            g = src[k]
            mir.reset(g)
            qpos = g["qpos"][()]
            q_other, worst, err = episode(mir, qpos)
            if err > .005:
                raise RuntimeError(f"{k}: other TCP off the recorded path by {1000 * err:.1f} mm")
            rgb = mir.render(qpos, q_other)
            grp = dst.create_group("_pending_" + k)
            for n_, v in g.attrs.items():
                grp.attrs[n_] = v
            grp.attrs.update(mirror_max_joint_step=worst, mirror_tcp_error_m=err)
            grp.create_dataset("rgb", data=rgb, compression="gzip", compression_opts=4)
            for name in g:
                if name != "rgb":
                    grp.create_dataset(name, data=g[name][()])
            if q_other is not None:
                grp.create_dataset("qpos_other", data=q_other)
            dst.move("_pending_" + k, k)
            dst.flush()
            done += 1
            print(f"{k} {done}/{len(keys)} {(time.perf_counter() - t0) / done:.1f}s/traj step {worst:.3f} tcp {1000 * err:.2f}mm", flush=True)
    mir.planner.close()
    env.close()


def merge(src_name):
    parts = sorted(OUT.glob(f"{src_name}_part*of*.h5"))
    dst_path = OUT / f"{src_name}.h5"
    with h5py.File(dst_path, "w") as dst:
        for p in parts:
            with h5py.File(p, "r") as f:
                dst.attrs.update(dict(f.attrs))
                for k in f:
                    f.copy(f[k], dst, name=k)
    with h5py.File(dst_path, "r") as f, h5py.File(SOURCES[src_name], "r") as s:
        n, m = len([k for k in f if k.startswith("trajectory_")]), len([k for k in s if k.startswith("trajectory_")])
    assert n == m, f"{dst_path}: {n} of {m} episodes"
    for p in parts:
        p.unlink()
    print("merged", dst_path, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", type=Path)
    ap.add_argument("--src", choices=list(SOURCES))
    ap.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("I", "N"))
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--agent", choices=["opposite", "left", "beside", "self"], default="opposite")
    ap.add_argument("--camera", choices=list(CAMERAS), default="side")
    ap.add_argument("--out", type=Path, default=None, help="default: datasets/mirror_panda (side camera, opposite)")
    a = ap.parse_args()
    global AGENT, CAMERA, OUT
    AGENT, CAMERA = a.agent, a.camera
    if a.out is not None:
        OUT = a.out
    if a.preview:
        preview(a.preview)
    elif a.merge:
        merge(a.src)
    else:
        generate(a.src, a.shard)


if __name__ == "__main__":
    main()
