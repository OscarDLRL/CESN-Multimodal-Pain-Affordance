"""Three-object task: select leak / proprioceptive gain of the two-modality CESN on VALIDATION only.

Fit on train (layouts 0-5), evaluate on validation (layout 6) with the PERCEIVED object positions
(static perception fitted on train). The CESN inverts 6 hypotheses (target object x speed).
Score = joint accuracy (target AND speed right) averaged over frames 2..20 and the three observed
modalities; ties broken by the late accuracy. Nearest-neighbour references per modality.
Writes <MM_RESULTS>/selection.{csv,json}.

    python -m CLEAVER_MM.experiments.three_selection
"""
import itertools
import json

import h5py
import numpy as np
import torch

from CLEAVER_MM import config as cfg
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.cesn.model import csv_write
from CLEAVER_MM.perception_three import ScenePerception

OUT = cfg.MM_RESULTS
EARLY = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
LATE = [30, 60, 120]


def perceived(d, perc, info, device, path=cfg.RGB):
    if cfg.TRUE_XY:  # simulator object positions (see config.TRUE_XY)
        xy = np.asarray(d["objects_xy"], np.float64)
    else:
        with h5py.File(path, "r") as f:
            xy = np.stack([perc(f[k]["rgb"][cfg.REFERENCE_FRAME])[0] for k in d["keys"]])
    xyn = torch.as_tensor(2 * (xy - info["lo"]) / (info["hi"] - info["lo"]) - 1, dtype=torch.float32, device=device)
    return xy, xyn


def nn_decide(tr, te, key, n, te_objects_xy):
    """Nearest training prefix -> its speed, and the test object closest to its target XY."""
    d = torch.cdist(te[key][:, :n].reshape(len(te["keys"]), -1), tr[key][:, :n].reshape(len(tr["keys"]), -1))
    j = d.argmin(1).cpu().numpy()
    item = np.linalg.norm(te_objects_xy - tr["xy"][j][:, None], axis=2).argmin(1)
    return item, tr["speed"][j]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5")
    tr, va = mm.split(rows, ["train"]), mm.split(rows, ["validation"])
    info = mm.normalize(tr, [tr, va], device)
    xy_p, xyn_p = perceived(va, ScenePerception.fit(cfg.TRAIN), info, device)
    print(f"validation perception XY error {np.linalg.norm(xy_p - va['objects_xy'], axis=2).mean() * 1000:.1f} mm", flush=True)
    out = []
    for mode, key in (("vision", "zn"), ("proprio", "qn")):
        accs = []
        for n in EARLY + LATE:
            it, sp = nn_decide(tr, va, key, n, xy_p)
            accs.append(100 * float(((it == va["item"]) & (sp == va["speed"])).mean()))
        out.append(dict(config="nearest-neighbour", mode=mode, **{f"f{n}": a for n, a in zip(EARLY + LATE, accs)}))
        print("NN", mode, accs, flush=True)
    best = None
    for leak, gp in itertools.product([0.015, 0.05, 0.15, 0.3], [1.0, 3.0]):
        m = mm.MMCESN(device, leak=leak, gain_p=gp, gain_v=1.0)
        m.fit(tr)
        score, late = [], []
        for mode in mm.MODES:
            accs = []
            for n in EARLY + LATE:
                it, sp, _, _ = mm.decide(mm.hypothesis_losses(m, va, xyn_p, n, mode))
                accs.append(100 * float(((it == va["item"]) & (sp == va["speed"])).mean()))
            out.append(dict(config=f"leak={leak} gain_p={gp}", mode=mode, **{f"f{n}": a for n, a in zip(EARLY + LATE, accs)}))
            score.append(np.mean(accs[:len(EARLY)]))
            late.append(np.mean(accs[len(EARLY):]))
        s = (float(np.mean(score)), float(np.mean(late)))
        print(f"leak={leak:<5} gain_p={gp:<3} early {s[0]:5.1f} late {s[1]:5.1f} | per mode early {np.round(score, 1)} "
              f"late {np.round(late, 1)}", flush=True)
        if best is None or s > best[0]:
            best = (s, dict(leak=leak, gain_p=gp, gain_v=1.0))
    csv_write(OUT / "selection.csv", out)
    (OUT / "selection.json").write_text(json.dumps(dict(
        selected=best[1], score_early=best[0][0], score_late=best[0][1],
        criterion="validation only: mean early joint (target, speed) accuracy over modes"), indent=2))
    print("SELECTED", best, flush=True)


if __name__ == "__main__":
    main()
