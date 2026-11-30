"""How many camera frames does the inversion need before its answer is right and stays right?

Fit on train+validation with the validation-selected leak / gain and the CV-selected detector (as
three_evaluation), test set, the whitened inversion over the (target, speed) hypotheses, per observed mode.
For every test episode and two answers, the full context (target AND speed) and pain = rule(target, speed):
    frames_to_stable  smallest camera frame m (camera every 5 steps; frame m = step 5 (m - 1)) such that the
                      answer is correct at every decision from step 5 (m - 1) on (decisions every step when joints
                      are observed, every 5 steps with vision alone); None if not stable by step DECISION_HORIZON
    seconds, pct_to_contact   that step at 20 Hz, and as % of the steps before this episode's touch
Summary per mode, answer and speed: median / 90th percentile / max frames; "max" = frames after which every test
episode is answered correctly.

    CLEAVER_MM_TASK=dense python -m CLEAVER_MM.experiments.frames_needed
    (single shared latent: python -m CLEAVER_MM.experiments.single_latent <run> frames)
-> <MM_RESULTS>/frames_needed/{episodes.csv, summary.json}
"""
import json

import numpy as np
import torch

from CLEAVER_MM import config as cfg
from CLEAVER_MM.cesn import multimodal as mm
from CLEAVER_MM.cesn.model import csv_write
from CLEAVER_MM.experiments.three_evaluation import whitened
from CLEAVER_MM.experiments.three_selection import perceived
from CLEAVER_MM.perception_three import ScenePerception

HZ, K = 20.0, cfg.OBS_EVERY


def stable_step(correct, every):
    """correct [T] over decision steps 1..T (index n-1); decisions only every `every` steps.
    -> first decision step n from which every later decision is correct, or None."""
    n = np.arange(1, len(correct) + 1)
    use = n % every == 0 if every > 1 else np.ones(len(n), bool)
    c, n = correct[use], n[use]
    bad = np.flatnonzero(~c)
    if len(bad) == 0:
        return int(n[0])
    return int(n[bad[-1] + 1]) if bad[-1] + 1 < len(c) else None


@torch.no_grad()
def main():
    out = cfg.MM_RESULTS / "frames_needed"
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.manual_seed(cfg.SEED)
    sel = json.loads((cfg.MM_RESULTS / "selection.json").read_text())["selected"]
    det = json.loads((cfg.MM_RESULTS / "early_decision" / "detector_selected.json").read_text())
    rows = mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents.h5")
    tr = mm.split(rows, ["train", "validation"])
    te = mm.stack(mm.load(cfg.OUT / "autoencoder" / cfg.AE_RUN / "latents_interp.h5")) if cfg.TEST_RGB else mm.split(rows, ["test"])
    info = mm.normalize(tr, [tr, te], device)
    m = mm.MMCESN(device, leak=sel["leak"], gain_p=sel["gain_p"], gain_v=sel["gain_v"])
    m.fit(tr)
    perc = ScenePerception.fit(cfg.TRAIN + cfg.VALIDATION)
    _, xyn = perceived(te, perc, info, device, cfg.TEST_RGB or cfg.RGB)
    _, xyn_fit = perceived(tr, perc, info, device)
    true_cls = te["item"] * 2 + te["speed"]
    true_pain = te["label"]
    ep, summ = [], {}
    for mode in mm.MODES:
        pm = det["per_mode"][mode]
        cls, _, _ = whitened(m, tr, xyn_fit, te, xyn, mode, pm.get("w_v", 0.5), pm.get("temp"))   # [B, T_MAX]
        pain = np.vectorize(lambda c: cfg.pain_rule(int(c) // 2, int(c) % 2))(cls)
        every = K if mode == "vision" else 1
        for i in range(len(te["keys"])):
            contact = int(te["contact"][i])
            for ans, ok in (("context", cls[i] == true_cls[i]), ("pain", pain[i] == true_pain[i])):
                n = stable_step(ok, every)
                step = None if n is None else n - 1
                ep.append(dict(mode=mode, answer=ans, trajectory=te["keys"][i], item=int(te["item"][i]), speed=int(te["speed"][i]),
                               pain=int(true_pain[i]), contact=contact, stable_step=step,
                               frames_to_stable=None if step is None else step // K + 1,
                               seconds=None if step is None else step / HZ,
                               pct_to_contact=None if step is None else 100 * step / contact))
        for ans in ("context", "pain"):
            for sp, name in ((None, "all"), (0, "slow"), (1, "fast")):
                rr = [r for r in ep if r["mode"] == mode and r["answer"] == ans and (sp is None or r["speed"] == sp)]
                ok = [r for r in rr if r["frames_to_stable"] is not None]
                f = [r["frames_to_stable"] for r in ok]
                p = [r["pct_to_contact"] for r in ok]
                summ[f"{mode}|{ans}|{name}"] = dict(
                    episodes=len(rr), never_stable=len(rr) - len(ok),
                    frames_median=float(np.median(f)) if f else None, frames_p90=float(np.percentile(f, 90)) if f else None,
                    frames_max=int(max(f)) if f else None,
                    seconds_max=float(max(r["seconds"] for r in ok)) if ok else None,
                    pct_to_contact_median=float(np.median(p)) if p else None, pct_to_contact_max=float(max(p)) if p else None)
                print(mode, ans, name, summ[f"{mode}|{ans}|{name}"], flush=True)
    csv_write(out / "episodes.csv", ep)
    (out / "summary.json").write_text(json.dumps(dict(run=cfg.AE_RUN, selection=sel, summary=summ), indent=2))
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
