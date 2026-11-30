"""Single source of truth for CLEAVER_MM. Nothing here imports from CLEAVER."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "CLEAVER_MM"
OUT = BASE / "outputs"

# Task switch (environment variable CLEAVER_MM_TASK):
#   speed  like dense, but the approach speed is CONTINUOUS (cruise speed, cm/s) and inverted on a grid;
#          test = novel positions AND held-out speeds (Data_makers/build_speed_touch.py)
#   dense  train on random layouts, test on the interpolation set (unseen positions inside the range)
#   three  (default) all three objects on the table in every episode; the TARGET and the speed must be
#          inferred (Data_makers/build_three_object_touch.py, 9 layouts x 3 targets x 2 speeds x 3 starts)
#   single one object per episode (Data_makers/build_multiobject_touch.py, commit 8fa12b7 results)
import os

TASK = os.environ.get("CLEAVER_MM_TASK", "three")
assert TASK in ("speed", "dense", "dense_ego", "dense_center", "three", "single"), TASK
# Dataset camera (used by perception_three to project object boxes). dense_ego: DMBN-like egocentric view
# (Data_makers/build_mirror_agent.py --camera ego); every other task: the original side camera.
CAMERA_EYE, CAMERA_TARGET = (0.60, -0.70, 0.60), (0.0, 0.0, 0.12)
TEST_RGB = None  # separate test dataset (dense / speed tasks)
# CLEAVER_MM_TRUE_XY=1: object XY from the simulator instead of static perception (egocentric-camera study,
# where the observer's own arm occludes the objects in the reference image). Off by default.
TRUE_XY = os.environ.get("CLEAVER_MM_TRUE_XY", "0") == "1"
NUM_FRAMES = 223
DECISION_HORIZON = 150  # online decisions are made on steps 1..DECISION_HORIZON
# Continuous speed (task "speed"): speed context = one scalar (cruise speed normalised to [-1, 1] over
# SPEED_RANGE); the inversion enumerates the objects and a grid of SPEED_GRID_N speeds. Pain if the
# (estimated) speed >= PAIN_SPEED for the brick. Values fixed in Data_makers/build_speed_touch.py.
CONTINUOUS_SPEED = False
SPEED_RANGE, PAIN_SPEED, SPEED_GRID_N = (4.5, 13.0), 8.5, 25
LEGACY_RGB = ROOT / "datasets" / "cleaver_extended_workspace_162_complete" / "cleaver_same_goal_162.h5"
SPEEDS = ("slow", "fast")
# Proprioception = 7 arm joint angles; with CLEAVER_MM_PROPRIO_VEL=1 also their backward difference
# q_t - q_{t-1} (0 at the first step): computed only from angles already read, no new information.
PROPRIO_VEL = os.environ.get("CLEAVER_MM_PROPRIO_VEL", "1") == "1"  # chosen by layout CV (on by default)
PROPRIO_DIM = 14 if PROPRIO_VEL else 7
if TASK == "speed":
    RGB = ROOT / "datasets" / "three_object_touch_speed_dense_216" / "three_object_touch.h5"
    TEST_RGB = ROOT / "datasets" / "three_object_touch_speed_interp_108" / "three_object_touch.h5"
    ITEMS = ("cleaver", "brick", "rubiks_cube")
    SPLIT_FILE = BASE / "split_dense.json"  # same 36 layouts: 30 train / 6 validation
    AE_RUN = "v6_speed"
    MM_OUT = OUT / "final" / "multimodal_speed"
    NUM_FRAMES = 250
    DECISION_HORIZON = 240  # slow reaches touch around step 220
    CONTINUOUS_SPEED = True
elif TASK == "dense":
    # train/validation: 36 random layouts over the workspace; test: interpolation set (unseen positions
    # inside the training range), see Data_makers/build_three_object_touch.py --dense / --interp
    RGB = ROOT / "datasets" / "three_object_touch_dense_216" / "three_object_touch.h5"
    TEST_RGB = ROOT / "datasets" / "three_object_touch_interp_108" / "three_object_touch.h5"
    ITEMS = ("cleaver", "brick", "rubiks_cube")
    SPLIT_FILE = BASE / "split_dense.json"
    AE_RUN = "v6_dense"
    MM_OUT = OUT / "final" / "multimodal_dense"
elif TASK == "dense_ego":
    # same episodes as dense, re-rendered kinematically from the observer robot's point of view
    RGB = ROOT / "datasets" / "ego" / "self" / "dense.h5"
    TEST_RGB = ROOT / "datasets" / "ego" / "self" / "interp.h5"
    ITEMS = ("cleaver", "brick", "rubiks_cube")
    SPLIT_FILE = BASE / "split_dense.json"
    AE_RUN = "v6_dense_ego"
    MM_OUT = OUT / "final" / "multimodal_dense_ego"
    CAMERA_EYE, CAMERA_TARGET = (-0.32, -0.02, 0.82), (0.06, -0.05, 0.03)
elif TASK == "dense_center":
    # same episodes as dense, re-rendered from a side camera centred between the observer and a robot opposite
    RGB = ROOT / "datasets" / "ego" / "center_self" / "dense.h5"
    TEST_RGB = ROOT / "datasets" / "ego" / "center_self" / "interp.h5"
    ITEMS = ("cleaver", "brick", "rubiks_cube")
    SPLIT_FILE = BASE / "split_dense.json"
    AE_RUN = "v6_dense_center"
    MM_OUT = OUT / "final" / "multimodal_dense_center"
    CAMERA_EYE, CAMERA_TARGET = (0.0, -1.25, 0.85), (0.0, 0.0, 0.15)
elif TASK == "three":
    RGB = ROOT / "datasets" / "three_object_touch_162" / "three_object_touch.h5"
    ITEMS = ("cleaver", "brick", "rubiks_cube")  # brick = YCB foam brick x1.5
    SPLIT_FILE = BASE / "split_three.json"       # by layout, fixed before any result
    AE_RUN = "v6_mm3"
    MM_OUT = OUT / "final" / "multimodal_three"
else:
    RGB = ROOT / "datasets" / "multiobject_touch_162" / "multiobject_touch.h5"
    ITEMS = ("cleaver", "rubiks_cube", "foam_brick")
    SPLIT_FILE = BASE / "split.json"
    AE_RUN = "v6_mm"
    MM_OUT = OUT / "final" / "multimodal"
if PROPRIO_VEL:
    MM_OUT = MM_OUT.with_name(MM_OUT.name + "_vel")
# Reservoir size (CLEAVER_MM_NEURONS). The main studies (dense / speed with joint velocities) use 3000:
# among 1500 / 3000 / 5000 it gave the best early accuracy on validation and the best layout-CV detection
# on dense; 5000 won on speed by a small margin at 3x the cost, so one size serves both
# (multimodal_<task>_vel_n1500 / _n5000 keep the sweep). The older tasks keep the 1500 inherited from the
# single-modality study, with which their outputs were computed. Any other size writes to <MM_OUT>_n<N>
# and repeats the whole selection.
DEFAULT_RESERVOIR_SIZE = 3000 if TASK in ("dense", "dense_ego", "dense_center", "speed") and PROPRIO_VEL else 1500
RESERVOIR_SIZE = int(os.environ.get("CLEAVER_MM_NEURONS", str(DEFAULT_RESERVOIR_SIZE)))
if RESERVOIR_SIZE != DEFAULT_RESERVOIR_SIZE:
    MM_OUT = MM_OUT.with_name(MM_OUT.name + f"_n{RESERVOIR_SIZE}")
MM_RESULTS = MM_OUT / "results"
# Reservoir seed (CLEAVER_MM_SEED). 42 is the reported configuration; other seeds re-select only the
# detector by layout CV (leak/gain stay as selected with seed 42) and write to results/seeds/seed<N>/.
SEED = int(os.environ.get("CLEAVER_MM_SEED", "42"))
if SEED != 42:
    MM_RESULTS = MM_OUT / "results" / "seeds" / f"seed{SEED}"


def pain_rule(item_id, speed_id):
    """three: cleaver always | brick only if fast | cube never.
    single: cleaver always | cube only if fast | foam never.  (Same function of the item index.)"""
    return int(item_id == 0 or (item_id == 1 and speed_id == 1))


OFFGRID = ROOT / "datasets" / "cleaver_offgrid_48" / "cleaver_same_goal_162.h5"
OFFGRID_PLAN = OFFGRID.parent / "plan.json"  # 4 off-grid cleaver positions x 6 robot starts

SPLIT = json.loads(SPLIT_FILE.read_text())
TRAIN = sorted(map(int, SPLIT["train"]))
VALIDATION = sorted(map(int, SPLIT["validation"]))
TEST = sorted(map(int, SPLIT["test"]))

# ---------------------------------------------------------------- data
IMAGE_SIZE = 256
# Frame 0 is captured before the physics settles: the cleaver drops ~14.7 mm
# between frame 0 and 1 and stays static afterwards until it is grasped.
# Using frame 0 as reference puts that drop into every delta (moving knife
# edges). Every reference image and every sequence starts here.
REFERENCE_FRAME = 1
SEQ_LEN = NUM_FRAMES - REFERENCE_FRAME  # e.g. 222 steps: frames 1..222

# ---------------------------------------------------------------- autoencoder (V6 dual encoder)
STATIC_LATENT_DIM = 128
DYNAMIC_LATENT_DIM = 128
DETAIL_SIZE = 64  # 0 disables the global linear detail branch

# ---------------------------------------------------------------- CESN (configuration B = C161 + ridge 30)
# Context = [pain one-hot (2), z_static (128, globally scaled), grasp XY (2)].
# No explicit time. Output feedback = previous z_dynamic (observed when a camera
# frame exists, own prediction otherwise).
# Selected by leave-one-location-out CV on train+validation (forward_sweep_cv_dyn):
# best grasp-XY identifiability during/after the interaction, 94% label at 10 frames.
SPECTRAL_RADIUS = 0.6
LEAK_RATE = 0.015
FEEDBACK_GAIN = 1.0
RIDGE = 30.0

# ---------------------------------------------------------------- online detector (frozen before test)
OBS_EVERY = 5        # camera/AE observation every 5 control steps (4 Hz at 20 Hz control)
DETECT_TAU = 0.1     # PAIN score threshold, chosen on CV (100% detection, 0% false alarms)
DETECT_CONSECUTIVE = 2

INVERSION_FRAMES = [1, 2, 3, 5, 10, 12, 23, 45, 67, 112, 157, SEQ_LEN]
INVERSION_RESTARTS = 9
INVERSION_MAX_ITER = 40
