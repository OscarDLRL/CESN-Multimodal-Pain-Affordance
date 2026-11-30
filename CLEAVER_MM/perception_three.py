"""Static vision on the reference frame for the three-object task: WHERE is each object.

All three objects are always on the table, so static vision says nothing about which one will be
touched; it only gives the XY of each object (the candidate targets).

templates  : one crop per object, cut once from the training reference frame where its projected
             3-D box (pinhole model of the dataset camera) overlaps the other objects the least
locate     : normalised cross-correlation of each template over the frame
XY         : geometric inversion: the table XY whose projected template box is centred on the match
             (known camera, no fitted parameters -> no extrapolation problem outside train positions)
"""
import cv2
import h5py
import numpy as np

from CLEAVER_MM import config as cfg

EYE, TARGET, FOV = np.array(cfg.CAMERA_EYE), np.array(cfg.CAMERA_TARGET), 1.0  # Data_makers camera (per task)
# half extents (x, y) and height of each object on the table (cleaver blade along world Y, handle +Y)
BOXES = {"cleaver": ((0.012, -0.09, 0.09), 0.09),  # blade only (the handle is a poor template)
         "cleaver_full": ((0.012, -0.09, 0.21), 0.09), "brick": ((0.040, -0.059, 0.059), 0.078),
         "rubiks_cube": ((0.030, -0.030, 0.030), 0.058)}
PAD = 3


def project(p):
    """World points [N, 3] -> pixels [N, 2] (u right, v down) for the 256x256 dataset camera."""
    fwd = (TARGET - EYE) / np.linalg.norm(TARGET - EYE)
    left = np.cross([0, 0, 1.0], fwd)
    left /= np.linalg.norm(left)
    up = np.cross(fwd, left)
    d = np.asarray(p, float) - EYE
    x, y, z = d @ fwd, d @ left, d @ up
    f = (cfg.IMAGE_SIZE / 2) / np.tan(FOV / 2)
    c = cfg.IMAGE_SIZE / 2
    return np.stack([c - f * y / x, c - f * z / x], 1)


def box_uv(name, xy):
    (hx, y0, y1), h = BOXES[name]
    corners = np.array([[xy[0] + sx, xy[1] + sy, z] for sx in (-hx, hx) for sy in (y0, y1) for z in (0, h)])
    return project(corners)


def box_center(name, xy):
    uv = box_uv(name, xy)
    return (uv.min(0) + uv.max(0)) / 2


def pixel_to_xy(name, p, xy0, iters=10):
    """Gauss-Newton: XY such that box_center(name, XY) = p (pixels)."""
    xy = np.asarray(xy0, float).copy()
    for _ in range(iters):
        r = box_center(name, xy) - p
        J = np.stack([(box_center(name, xy + e) - box_center(name, xy - e)) / 2e-4 for e in np.eye(2) * 1e-4], 1)
        xy -= np.linalg.solve(J, r)
    return xy


def box_pixels(name, xy):
    uv = box_uv(name, xy)
    (u0, v0), (u1, v1) = np.floor(uv.min(0)).astype(int) - PAD, np.ceil(uv.max(0)).astype(int) + PAD
    return max(u0, 0), max(v0, 0), u1, v1


def overlap(objects_xy, i):
    """Pixel area of object i's box covered by the other objects' boxes."""
    a = box_pixels(cfg.ITEMS[i], objects_xy[i])
    tot = 0
    for j, name in enumerate(cfg.ITEMS):
        if j != i:
            b = box_pixels("cleaver_full" if name == "cleaver" else name, objects_xy[j])
            tot += max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return tot


def reference_frames(path=cfg.RGB):
    rows = []
    with h5py.File(path, "r") as f:
        for k in sorted(x for x in f if x.startswith("trajectory_")):
            g = f[k]
            rows.append(dict(key=k, pair=int(g.attrs["pair_id"]), layout=int(g.attrs["layout_id"]),
                             objects_xy=np.asarray(g["objects_xy"], float), rgb=g["rgb"][cfg.REFERENCE_FRAME]))
    return rows


def locate(img, tmpl):
    res = cv2.matchTemplate(np.ascontiguousarray(img), tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(res)
    return np.array([x + tmpl.shape[1] / 2, y + tmpl.shape[0] / 2], np.float32), float(score)


class ScenePerception:
    def __init__(self, templates, offsets):
        self.templates, self.offsets = templates, offsets

    @classmethod
    def fit(cls, pairs):
        rows = [r for r in reference_frames() if r["pair"] in set(pairs)]
        templates = {}
        for i, name in enumerate(cfg.ITEMS):
            r0 = min(rows, key=lambda r: overlap(r["objects_xy"], i))
            u0, v0, u1, v1 = box_pixels(name, r0["objects_xy"][i])
            templates[i] = r0["rgb"][v0:v1, u0:u1].copy()
        # crop rounding: match centre minus true box centre, averaged on the training frames
        offsets = {i: np.mean([locate(r["rgb"], t)[0] - box_center(cfg.ITEMS[i], r["objects_xy"][i]) for r in rows], 0)
                   for i, t in templates.items()}
        return cls(templates, offsets)

    def __call__(self, rgb):
        """-> xy [3, 2] (m) of every object in cfg.ITEMS order, NCC scores [3]"""
        xy, sc = [], []
        for i, t in self.templates.items():
            p, s = locate(rgb, t)
            xy.append(pixel_to_xy(cfg.ITEMS[i], p - self.offsets[i], [0.03, -0.03]))
            sc.append(s)
        return np.array(xy, float), np.array(sc)


if __name__ == "__main__":  # quick report on validation (fit on train only)
    perc = ScenePerception.fit(cfg.TRAIN)
    for split in ("train", "validation"):
        ids = set(cfg.TRAIN if split == "train" else cfg.VALIDATION)
        err = np.array([np.linalg.norm(perc(r["rgb"])[0] - r["objects_xy"], axis=1)
                        for r in reference_frames() if r["pair"] in ids]) * 1000
        print(split, "XY error mm per object", dict(zip(cfg.ITEMS, err.mean(0).round(1))), "max", err.max(0).round(1))
