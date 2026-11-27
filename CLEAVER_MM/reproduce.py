"""Reproduce every experiment and figure of a task, end to end.

Run from the repository root (conda env `esn`, CUDA). The task is chosen with CLEAVER_MM_TASK:

    CLEAVER_MM_TASK=dense  python -m CLEAVER_MM.reproduce      # main study: random layouts + interpolation test
    CLEAVER_MM_TASK=speed  python -m CLEAVER_MM.reproduce      # continuous approach speed (novel speeds too)
    CLEAVER_MM_TASK=three  python -m CLEAVER_MM.reproduce      # triangle layouts, test layouts 7-8
    CLEAVER_MM_TASK=single python -m CLEAVER_MM.reproduce      # one object per episode (commit 8fa12b7)
    ... --force                      recompute stages whose outputs exist
    ... --only evaluation figures    run some stages only
    ... --gifs                       also write the AE reconstruction GIFs (~150 MB, not versioned)

Stages for three / dense (approximate time on an RTX 3090):
  dataset         ManiSkill episodes (dense also builds the interpolation test set)        ~5 min
  autoencoder     V6 dual encoder + latents (+ interpolation latents)                       ~10-25 min
  diagnostics     AE stability on validation (static-region error, gripper shift)           ~3 min
  selection       CESN leak / proprioceptive gain, VALIDATION only                          ~3 min
  early_decision  whitened inversion + detector tau/K by layout cross-validation            ~5-10 min
  evaluation      test once: accuracy vs frames, cross-modal, online stop                  ~3 min
  baseline_mlp    MLP on the same inputs, same CV selection protocol, test once            ~5 min
  training_cost   CESN vs MLP: operations, CPU-seconds, GPU energy (NVML), memory           ~10 min
  inversion_optimizers  (speed task) enumeration vs golden/L-BFGS/Adam vs simple methods  ~10 min
  closed_loop     (dense, speed) the detector stops the robot in ManiSkill, 108 episodes   ~5 min
  seeds           4 more reservoir seeds + bootstrap confidence intervals                  ~20-40 min
  shared_state    (dense, speed) one shared state? cross-modal transfer + leakage check      <1 min
  noise           (dense, speed) sensor noise on test, CESNs trained on noisy copies        ~30 min
  noise_eps       (dense, speed) normalised feedback noise eps, training on noisy copies    ~15 min
  real_sensors    (dense, speed) velocity estimate + training over a range of encoder noise ~15 min
  figures         <MM_OUT>/{dataset,experiments}/*.png and <MM_OUT>/RESULTS.md              <1 min
Nothing is ever selected on test: every choice is made on validation or layout cross-validation.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

from CLEAVER_MM import config as cfg

AE = cfg.OUT / "autoencoder" / cfg.AE_RUN
RES = cfg.MM_RESULTS


def py(module, *args, env=None):
    cmd = [sys.executable, "-m", module, *map(str, args)]
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cfg.ROOT, check=True, env=None if env is None else {**os.environ, **env})


EXTRA_SEEDS = (1, 2, 3, 4)


def seeds():
    """Detector re-selection by layout CV + one test evaluation for each extra reservoir seed (leak/gain
    kept from seed 42), then the summary with bootstrap confidence intervals."""
    for seed in EXTRA_SEEDS:
        d = RES / "seeds" / f"seed{seed}"
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(RES / "selection.json", d / "selection.json")
        env = {"CLEAVER_MM_SEED": str(seed)}
        py("CLEAVER_MM.experiments.early_decision_cv", env=env)
        py("CLEAVER_MM.experiments.three_evaluation", env=env)
    py("CLEAVER_MM.experiments.seed_summary")


def single_stages():
    return {
        "dataset": (lambda: py("Data_makers.build_multiobject_touch"), [cfg.RGB]),
        "autoencoder": (lambda: (py("CLEAVER_MM.autoencoder.train", "--run", cfg.AE_RUN),
                                 py("CLEAVER_MM.autoencoder.extract_latents", "--run", cfg.AE_RUN),
                                 py("CLEAVER_MM.analysis.reconstruction", "--checkpoint", AE / "autoencoder.pt")),
                        [AE / "latents.h5"]),
        "selection": (lambda: py("CLEAVER_MM.experiments.mm_selection"), [RES / "selection.json"]),
        "evaluation": (lambda: py("CLEAVER_MM.experiments.mm_evaluation"), [RES / "online.csv"]),
        "figures": (lambda: py("CLEAVER_MM.analysis.mm_figures"), [cfg.MM_OUT / "experiments" / "03_online_stop.png"]),
    }


def three_stages(gifs):
    builder = "Data_makers.build_three_object_touch"

    def dataset():
        if cfg.TASK == "speed":
            py("Data_makers.build_speed_touch", "--dense")
            py("Data_makers.build_speed_touch", "--interp")
            return
        py(builder, *(["--dense"] if cfg.TASK == "dense" else []))
        if cfg.TEST_RGB:
            py(builder, "--interp")

    def autoencoder():
        py("CLEAVER_MM.autoencoder.train", "--run", cfg.AE_RUN)
        py("CLEAVER_MM.autoencoder.extract_latents", "--run", cfg.AE_RUN)
        if cfg.TEST_RGB:
            py("CLEAVER_MM.autoencoder.extract_latents", "--run", cfg.AE_RUN, "--dataset", cfg.TEST_RGB, "--name", "latents_interp.h5")

    def diagnostics():
        py("CLEAVER_MM.analysis.reconstruction", "--checkpoint", AE / "autoencoder.pt")
        py("CLEAVER_MM.analysis.gripper_offset", "--run", cfg.AE_RUN)
        if gifs:
            py("CLEAVER_MM.analysis.reconstruction_gifs", "--split", "validation")

    data_out = [cfg.RGB] + ([cfg.TEST_RGB] if cfg.TEST_RGB else [])
    ae_out = [AE / "latents.h5"] + ([AE / "latents_interp.h5"] if cfg.TEST_RGB else [])
    stages = {
        "dataset": (dataset, data_out),
        "autoencoder": (autoencoder, ae_out),
        "diagnostics": (diagnostics, [cfg.MM_OUT / "dataset" / "ae_reconstruction" / cfg.AE_RUN / "gripper_offset_validation.csv"]),
        "selection": (lambda: py("CLEAVER_MM.experiments.three_selection"), [RES / "selection.json"]),
        "early_decision": (lambda: py("CLEAVER_MM.experiments.early_decision_cv"), [RES / "early_decision" / "detector_selected.json"]),
        "evaluation": (lambda: py("CLEAVER_MM.experiments.three_evaluation"), [RES / "online.csv"]),
        "baseline_mlp": (lambda: py("CLEAVER_MM.experiments.baseline_mlp"), [RES / "baseline_mlp" / "online.csv"]),
        "training_cost": (lambda: py("CLEAVER_MM.experiments.training_cost"), [RES / "training_cost.json"]),
        "figures": (lambda: py("CLEAVER_MM.analysis.three_figures"), [cfg.MM_OUT / "RESULTS.md"]),
    }
    figures = stages.pop("figures")  # figures come last
    if cfg.TASK == "speed":  # the optimiser comparison needs a continuous context
        stages["inversion_optimizers"] = (lambda: py("CLEAVER_MM.experiments.inversion_optimizers"),
                                          [RES / "inversion_optimizers" / "results.csv"])
    if cfg.TASK in ("dense", "speed"):
        stages["closed_loop"] = (lambda: py("CLEAVER_MM.sim.closed_loop_mm"), [RES / "closed_loop_summary.json"])
        stages["seeds"] = (seeds, [RES / "seeds_summary.json"])
        stages["shared_state"] = (lambda: py("CLEAVER_MM.experiments.shared_state"), [RES / "shared_state.json"])
        stages["noise"] = (lambda: py("CLEAVER_MM.experiments.noise_robustness"), [RES / "noise" / "results.csv"])
        stages["noise_eps"] = (lambda: py("CLEAVER_MM.experiments.noise_eps"), [RES / "noise_eps" / "results.csv"])
        stages["real_sensors"] = (lambda: py("CLEAVER_MM.experiments.real_sensors"), [RES / "real_sensors" / "results.csv"])
        stages["baseline_cnp"] = (lambda: py("CLEAVER_MM.experiments.baseline_cnp"), [RES / "baseline_cnp" / "summary.json"])
        stages["adaptive_detector"] = (lambda: py("CLEAVER_MM.experiments.adaptive_detector"),
                                       [RES / "real_sensors" / "adaptive_results.csv"])
    stages["figures"] = figures
    return stages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--gifs", action="store_true")
    a = ap.parse_args()
    stages = single_stages() if cfg.TASK == "single" else three_stages(a.gifs)
    only = a.only or list(stages)
    unknown = set(only) - set(stages)
    assert not unknown, f"unknown stages {unknown}; task {cfg.TASK} has {list(stages)}"
    print(f"TASK {cfg.TASK} | dataset {cfg.RGB.parent.name} | AE {cfg.AE_RUN} | outputs {cfg.MM_OUT}", flush=True)
    for name, (fn, outputs) in stages.items():
        if name not in only:
            continue
        if not a.force and all(p.exists() for p in outputs):
            print(f"[skip] {name}: outputs exist", flush=True)
            continue
        if a.force and name == "autoencoder" and AE.exists():
            shutil.rmtree(AE)
        t0 = time.perf_counter()
        print(f"[run ] {name}", flush=True)
        fn()
        print(f"[done] {name} in {time.perf_counter() - t0:.0f}s", flush=True)
    print("FINAL OUTPUTS:", cfg.MM_OUT)


if __name__ == "__main__":
    main()
