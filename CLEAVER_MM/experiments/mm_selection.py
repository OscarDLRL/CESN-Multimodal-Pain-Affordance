"""Select leak / proprioceptive feedback gain for the two-modality CESN on VALIDATION only.

Fit on train (6 positions), evaluate speed accuracy on validation (position K2) for
each observed modality; score = mean early accuracy (frames 2..20) averaged over the
three modes, ties broken by the late accuracy. Also a nearest-neighbour reference
per modality, to show how much speed information each modality carries.
Writes outputs/final/multimodal/results/selection.{csv,json}.

    python -m CLEAVER_MM.experiments.mm_selection
"""
import itertools
import json

import numpy as np
import torch

from CLEAVER_MM import config as cfg
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.cesn.model import csv_write

OUT = cfg.OUT / "final" / "multimodal" / "results"
EARLY = [2, 3, 4, 5, 6, 8, 10, 12, 15, 20]
LATE = [30, 60, 120]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5")
    tr, va = mm.split(rows, ["train"]), mm.split(rows, ["validation"])
    mm.normalize(tr, [tr, va], device)
    item = torch.as_tensor(va["item"], device=device)  # perception is 100% on validation
    xyn = va["xyn"]
    out = []
    # nearest-neighbour reference on the raw prefix of each modality
    for mode, key in (("vision", "zn"), ("proprio", "qn")):
        accs = []
        for n in EARLY + LATE:
            d = torch.cdist(va[key][:, :n].reshape(len(va["keys"]), -1), tr[key][:, :n].reshape(len(tr["keys"]), -1))
            accs.append(100 * float((tr["speed"][d.argmin(1).cpu().numpy()] == va["speed"]).mean()))
        out.append(dict(config="nearest-neighbour", mode=mode, **{f"f{n}": a for n, a in zip(EARLY + LATE, accs)}))
        print("NN", mode, accs, flush=True)
    best = None
    for leak, gp, gv in itertools.product([0.015, 0.05, 0.15, 0.3], [1.0, 3.0], [1.0]):
        m = mm.MMCESN(device, leak=leak, gain_p=gp, gain_v=gv)
        m.fit(tr)
        score, late = [], []
        for mode in mm.MODES:
            accs = []
            for n in EARLY + LATE:
                L = mm.speed_losses(m, va, item, xyn, n, mode)
                accs.append(100 * float((L.argmin(1).cpu().numpy() == va["speed"]).mean()))
            out.append(dict(config=f"leak={leak} gain_p={gp}", mode=mode, **{f"f{n}": a for n, a in zip(EARLY + LATE, accs)}))
            score.append(np.mean(accs[:len(EARLY)]))
            late.append(np.mean(accs[len(EARLY):]))
        s = (float(np.mean(score)), float(np.mean(late)))
        print(f"leak={leak:<5} gain_p={gp:<3} early {s[0]:5.1f} late {s[1]:5.1f} | per mode early {np.round(score, 1)}", flush=True)
        if best is None or s > best[0]:
            best = (s, dict(leak=leak, gain_p=gp, gain_v=gv))
    csv_write(OUT / "selection.csv", out)
    (OUT / "selection.json").write_text(json.dumps(dict(selected=best[1], score_early=best[0][0], score_late=best[0][1],
                                                        criterion="validation only: mean early speed accuracy over modes"), indent=2))
    print("SELECTED", best, flush=True)


if __name__ == "__main__":
    main()
