"""Reproduce the two-modality (vision + proprioception) pain-affordance study.

Run from the repository root (conda env `esn`, CUDA):
    python -m CLEAVER_MM.reproduce              # skip stages whose outputs exist
    python -m CLEAVER_MM.reproduce --force      # recompute everything
    python -m CLEAVER_MM.reproduce --only evaluation figures

Stages:
  dataset      ManiSkill: 3 objects x 2 speeds x 9 positions x 3 robot starts = 162 episodes   ~3 min
  autoencoder  V6 dual encoder on the new scenes (reference frame 1) + latents (z, joints)   ~8 min
  selection    leak / proprioceptive gain of the two-modality CESN, VALIDATION only         ~3 min
  evaluation   test positions K5, K6: modalities, cross-modal prediction, online stop       ~2 min
  figures      outputs/final/multimodal/{dataset,experiments}/*.png                         <1 min
The single-modality cleaver study (held-out grid, off-grid, closed loop) lives in the
original repository (CESN_Context_Inversion_Pain_Affordance, CLEAVER_OPTIMIZED.reproduce).
"""
import argparse
import shutil
import subprocess
import sys
import time

from CLEAVER_MM import config as cfg

AE = cfg.OUT / "autoencoder" / cfg.AE_RUN
RES = cfg.OUT / "final" / "multimodal" / "results"


def py(module, *args):
    cmd = [sys.executable, "-m", module, *map(str, args)]
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cfg.ROOT, check=True)


STAGES = {
    "dataset": (lambda: py("Data_makers.build_multiobject_touch"), [cfg.RGB]),
    "autoencoder": (lambda: (py("CLEAVER_MM.autoencoder.train", "--run", cfg.AE_RUN),
                             py("CLEAVER_MM.autoencoder.extract_latents", "--run", cfg.AE_RUN),
                             py("CLEAVER_MM.analysis.reconstruction", "--checkpoint", AE / "autoencoder.pt")),
                    [AE / "latents.h5"]),
    "selection": (lambda: py("CLEAVER_MM.experiments.mm_selection"), [RES / "selection.json"]),
    "evaluation": (lambda: py("CLEAVER_MM.experiments.mm_evaluation"), [RES / "online.csv"]),
    "figures": (lambda: py("CLEAVER_MM.analysis.mm_figures"),
                [cfg.OUT / "final" / "multimodal" / "experiments" / "03_online_stop.png"]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="+", choices=list(STAGES), default=list(STAGES))
    a = ap.parse_args()
    for name, (fn, outputs) in STAGES.items():
        if name not in a.only:
            continue
        if not a.force and all(p.exists() for p in outputs):
            print(f"[skip] {name}: outputs exist", flush=True)
            continue
        if a.force and name == "autoencoder" and AE.exists():
            shutil.rmtree(AE)
        if a.force and name == "dataset" and cfg.RGB.parent.exists():
            shutil.rmtree(cfg.RGB.parent)
        t0 = time.perf_counter()
        print(f"[run ] {name}", flush=True)
        fn()
        print(f"[done] {name} in {time.perf_counter() - t0:.0f}s", flush=True)
    print("FINAL OUTPUTS:", cfg.OUT / "final" / "multimodal")


if __name__ == "__main__":
    main()
