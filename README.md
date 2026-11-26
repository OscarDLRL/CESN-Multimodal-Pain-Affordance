# CESN Multimodal Pain Affordance

Continuation of `CESN_Context_Inversion_Pain_Affordance` (commit 79bb7bd, package
`CLEAVER_OPTIMIZED` -> `CLEAVER_MM`). Same task, simulator and dataset; the goal is a
**DMBN-like, two-modality** model around the cleaver:

- **vision**: z_dynamic from the V6 dual-encoder autoencoder (reference frame 1)
- **pain**: nociceptive signal from the cleaver edge contact impulse

The CESN context (intention, scene, grasp XY) is the shared representation. Context
inversion can be conditioned on either modality and the model predicts the other.

## Planned capabilities
1. Anticipate pain as a signal (how much, when, time to contact) from vision
2. Counterfactual imagination: predicted future images + pain under SAFE vs PAIN
3. Action selection by inversion: require pain = 0 and switch to the safe plan in the simulator
4. Recognition from either modality (vision-only / pain-only / both)

## Starting point (inherited, see CLEAVER_MM/README.md)
- V6-128 AE `outputs/autoencoder/v6_ref1` (copied), perception homography (copied)
- CESN B, online detector, ManiSkill closed loop, held-out grid and off-grid protocols
- `python -m CLEAVER_MM.reproduce` regenerates all inherited experiments

Run from the repository root in the conda env `esn` (CUDA). `datasets/` is a symlink.
