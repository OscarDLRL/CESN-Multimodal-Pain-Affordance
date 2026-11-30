"""Run the unchanged CESN study on the latents of another AE (e.g. the DMBN-style shared AE).

cfg.AE_RUN and cfg.MM_RESULTS are redirected BEFORE the study modules are imported, so their module-level
paths follow; nothing is written into the results of the reported model.
Stages: selection (leak/gain on validation), detector (layout CV), evaluation (own test set), mirror.

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.experiments.shared_pipeline shared_dense selection detector evaluation mirror
-> CLEAVER_MM/outputs/final/multimodal_dense_vel_<run>/results/
"""
import sys

from CLEAVER_MM import config as cfg

RUN, STAGES = sys.argv[1], sys.argv[2:]
cfg.AE_RUN = RUN
cfg.MM_RESULTS = cfg.OUT / "final" / f"{cfg.MM_OUT.name}_{RUN}" / "results"
cfg.MM_RESULTS.mkdir(parents=True, exist_ok=True)

from CLEAVER_MM.experiments import early_decision_cv, mirror_agent, three_evaluation, three_selection  # noqa: E402

STEPS = {"selection": three_selection.main, "detector": early_decision_cv.main,
         "evaluation": three_evaluation.main, "mirror": mirror_agent.main}
for s in STAGES:
    print(f"===== {s} ({RUN}) -> {cfg.MM_RESULTS}", flush=True)
    STEPS[s]()
