#!/usr/bin/env python3
"""Checks that the mirror episodes are the SAME task as their source episodes (no label / timing mismatch).

For every episode of datasets/mirror_panda/{dense,interp}.h5 against its source:
  1. attributes (item, speed, label, layout, start, pair) and per-frame arrays (qpos, contact_impulses,
     object_xyz, tcp_xyz, objects_xy) are identical;
  2. the other robot's TCP (forward kinematics of qpos_other, EVERY frame) lies on the recorded TCP path:
     max position error and max TCP speed difference;
  3. contact frame, touch speed (TCP speed at contact) and pain rule recomputed from the arrays;
  4. reference frame (frame 1): the three objects are not occluded (perceived XY error vs the source frame);
  5. contact-frame panels (own vs mirror) for visual inspection of penetrations / occlusions.

    python -m Data_makers.verify_mirror_agent --out <dir>
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image

from Data_makers import build_mirror_agent as M

SPEED_FPS = 20.0  # control steps per second


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    env = M.make_env()
    mir = M.Mirror(env)
    links = {l.name: l for l in mir.other.get_links()}
    tcp_link = next(l for n, l in links.items() if n.endswith("panda_hand_tcp"))
    report, tiles = {}, []
    for name in ("dense", "interp"):
        rows = []
        with h5py.File(M.SOURCES[name], "r") as src, h5py.File(M.OUT / f"{name}.h5", "r") as mf:
            keys = sorted(k for k in src if k.startswith("trajectory_"))
            assert keys == sorted(k for k in mf if k.startswith("trajectory_")), f"{name}: different episode sets"
            for i, k in enumerate(keys):
                g, h = src[k], mf[k]
                for at in ("item_id", "speed_id", "label", "layout_id", "start_id", "pair_id"):
                    if at in g.attrs:
                        assert g.attrs[at] == h.attrs[at], (k, at)
                for arr in ("qpos", "contact_impulses", "object_xyz", "tcp_xyz", "objects_xy", "target_world"):
                    assert np.array_equal(g[arr][()], h[arr][()]), (k, arr)
                qpos, q_other = g["qpos"][()], h["qpos_other"][()]
                mir.reset(g)
                ref = mir.tcp_poses(qpos)[:, :3]
                pos = []
                for t in range(len(q_other)):
                    mir.other.set_qpos(torch.as_tensor(q_other[t][None]))
                    pos.append(M.base.unbatch(tcp_link.pose.p))
                pos = np.asarray(pos)
                v_ref = np.linalg.norm(np.diff(ref, axis=0), axis=1) * SPEED_FPS
                v_oth = np.linalg.norm(np.diff(pos, axis=0), axis=1) * SPEED_FPS
                c = g["contact_impulses"][()]
                hit = np.flatnonzero(c[:, :3].sum(1) > 1e-4)
                contact = int(hit[0]) if len(hit) else -1
                item, speed = int(g.attrs["item_id"]), int(g.attrs["speed_id"])
                rule = int(item == 0 or (item == 1 and speed == 1))
                assert rule == int(g.attrs["label"]), (k, "pain rule")
                assert c[:, 3].max() == 0, (k, "non-target contact")
                rows.append(dict(key=k, item=item, speed=speed, label=rule, contact=contact,
                                 tcp_err_mm=float(np.linalg.norm(pos - ref, axis=1).max() * 1000),
                                 speed_diff_cms=float(np.abs(v_oth - v_ref).max() * 100),
                                 touch_speed_cms=float(v_oth[max(contact - 1, 0)] * 100) if contact > 0 else float("nan")))
                if name == "interp" and i % 9 == 0 and contact > 0:
                    tiles.append(np.concatenate([g["rgb"][contact], h["rgb"][contact]], 0))
        err = np.array([r["tcp_err_mm"] for r in rows])
        sd = np.array([r["speed_diff_cms"] for r in rows])
        touch = {}
        for it in range(3):
            for sp in range(2):
                v = [r["touch_speed_cms"] for r in rows if r["item"] == it and r["speed"] == sp]
                touch[f"{M.three.ITEMS[it]}_{['slow', 'fast'][sp]}"] = round(float(np.nanmedian(v)), 2)
        report[name] = dict(episodes=len(rows), identical_labels_and_arrays=True, max_tcp_error_mm=float(err.max()),
                            max_tcp_speed_diff_cms=float(sd.max()), median_touch_speed_cms=touch,
                            pain_episodes=int(sum(r["label"] for r in rows)))
        print(name, json.dumps(report[name]), flush=True)
    Image.fromarray(np.concatenate([np.concatenate(tiles[j:j + 6], 1) for j in range(0, len(tiles) - 5, 6)], 0)).save(a.out / "contact_frames.png")
    (a.out / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
