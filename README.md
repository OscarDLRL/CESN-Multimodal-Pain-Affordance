# CESN Multimodal Pain Affordance

Continuation of `CESN_Context_Inversion_Pain_Affordance` (commit 79bb7bd). Package
`CLEAVER_MM`. Two modalities - **vision** and **proprioception** - and a pain
affordance that depends on the **object** and on **how the robot approaches it**.

## Task (`Data_makers/build_multiobject_touch.py`)
Top-down approach with a closed gripper that touches the top of one object
(virtual fixture holds it). 3 objects x 2 speeds x 9 positions x 3 robot starts = 162 episodes.

| object | slow (150 steps) | fast (60 steps) |
|---|---|---|
| cleaver (edge up) | pain | pain |
| Rubik's cube (hard) | no pain | pain |
| foam brick (soft) | no pain | no pain |

The rule is semantic (declared): PhysX is rigid, "soft" is a category. Physically,
contact impulses are larger when fast (cube 0.34 vs 0.22, cleaver 0.28 vs 0.16).
Split by position (same split.json): train 6 positions, validation K2, test K5 + K6.

## Model
- **Static vision (frame 1)**: which object (template matching) and where (per-object
  homography). Test: 100% object, 4.6 mm XY.
- **Two-modality CESN** (`cesn/multimodal.py`): context [object, speed, z_static, XY];
  outputs and feedback for vision (z_dynamic, every 5 frames) and proprioception
  (7 joints, every frame). Context inversion over the speed; pain = rule(object, speed).
  Leak 0.15 and proprioceptive gain 3 chosen on validation only.

## Results (test, 36 episodes) - `outputs/final/multimodal/`
| observed | speed 100% from | online stop before contact (pain) | false stops | lead on fast cube |
|---|---|---|---|---|
| vision only (every 5 frames) | frame 6 | 100% | 0% | 43 frames |
| proprioception only | frame 12 | 100% | 11% | 49 frames |
| **vision + proprioception** | frame 6 | **100%** | **0%** | **51 frames** |

Cross-modal (DMBN-like): from 30 frames of vision the CESN predicts the joints
(future NRMSE 0.37 vs 0.50 context-free) and from joints it imagines the camera view
(0.50 vs 0.83), decoded to images by the AE.

Honest notes: a nearest-neighbour on either raw prefix already gets the speed from
frame 2, so the CESN's value is the generative / cross-modal / closed-loop part, not
raw classification. Faster leak (needed early) degrades long-horizon prediction.

## Reproduce
`python -m CLEAVER_MM.reproduce` (env `esn`, CUDA) - dataset, AE, selection,
evaluation, figures. `datasets/` holds the new data plus links to the original datasets.
