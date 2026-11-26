"""Static vision on the reference frame: WHICH object and WHERE (multi-object dataset).

background : per robot start, median of training reference frames (objects at
             different places cancel out) -> no extra data needed
templates  : one crop per object, cut once from a training reference frame
item       : object whose template correlates best (normalised cross-correlation)
XY         : per-object homography pixel -> table, fitted on training positions
"""
import cv2
import h5py
import numpy as np

from CLEAVER_MM import config as cfg

PAD = 4


def reference_frames(path=cfg.RGB):
    rows = []
    with h5py.File(path, "r") as f:
        for k in sorted(x for x in f if x.startswith("trajectory_")):
            g = f[k]
            rows.append(dict(key=k, pair=int(g.attrs["pair_id"]), start=int(g.attrs["start_id"]),
                             item=int(g.attrs["item_id"]), xy=np.asarray(g["target_world"][:2], float),
                             rgb=g["rgb"][cfg.REFERENCE_FRAME]))
    return rows


def blob_box(img, bg):
    diff = (np.abs(img.astype(np.float32) - bg).mean(-1) > 12).astype(np.uint8)
    diff = cv2.morphologyEx(diff, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, cent = cv2.connectedComponentsWithStats(diff)
    cands = [i for i in range(1, n) if stats[i, cv2.CC_STAT_TOP] > 60 and stats[i, cv2.CC_STAT_AREA] > 20]
    i = max(cands, key=lambda i: stats[i, cv2.CC_STAT_AREA])
    return stats[i, :4]


def locate(img, tmpl):
    res = cv2.matchTemplate(np.ascontiguousarray(img), tmpl, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(res)
    return np.array([x + tmpl.shape[1] / 2, y + tmpl.shape[0] / 2], np.float32), float(score)


class ItemPerception:
    def __init__(self, templates, H):
        self.templates, self.H = templates, H

    @classmethod
    def fit(cls, pairs):
        rows = [r for r in reference_frames() if r["pair"] in set(pairs)]
        bg = {s: np.median(np.stack([r["rgb"] for r in rows if r["start"] == s]).astype(np.float32), 0)
              for s in {r["start"] for r in rows}}
        templates = {}
        for item in range(len(cfg.ITEMS)):
            r = next(r for r in rows if r["item"] == item)
            x0, y0, w, h = blob_box(r["rgb"], bg[r["start"]])
            templates[item] = r["rgb"][y0 - PAD:y0 + h + PAD, x0 - PAD:x0 + w + PAD].copy()
        H = {}
        for item, tmpl in templates.items():
            rr = [r for r in rows if r["item"] == item]
            src = np.array([locate(r["rgb"], tmpl)[0] for r in rr], np.float32)
            H[item] = cv2.findHomography(src, np.array([r["xy"] for r in rr], np.float32), 0)[0]
        return cls(templates, H)

    def __call__(self, rgb):
        """-> (item_id, xy [m], scores per item)"""
        found = {i: locate(rgb, t) for i, t in self.templates.items()}
        item = max(found, key=lambda i: found[i][1])
        xy = cv2.perspectiveTransform(found[item][0].reshape(1, 1, 2), self.H[item]).reshape(2)
        return item, xy.astype(float), {i: s for i, (_, s) in found.items()}
