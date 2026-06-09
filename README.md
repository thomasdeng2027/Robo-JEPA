# Robo-JEPA

Object-centric world model for LIBERO-100 robot manipulation using C-JEPA's masked slot prediction.

**Pipeline:**  
LIBERO-100 expert demos → VideoSAUR/DINO object slots → C-JEPA masked slot predictor → future slot prediction

**Data:** 100 LIBERO manipulation tasks, ~50 expert demos each (~5 000 trajectories), read directly from the LIBERO-100 HDF5 dataset — no simulation collection step.

---

## Repo layout

```
Robo-JEPA/
├── configs/
│   ├── data/libero_collect.yaml       # Dataset config
│   ├── model/cjepa_slots.yaml         # Model config
│   └── train/train_cjepa_libero.yaml  # Training config
├── docs/
│   └── integration_note.md            # Which C-JEPA files are used and how
├── scripts/
│   ├── setup_env.sh                   # Create conda env
│   ├── sanity_check.py                # Verify environment
│   ├── visualize_libero_rollout.py    # Visualize LIBERO-100 demos
│   └── train_cjepa_libero.py          # Training entry point
└── src/
    ├── data/
    │   ├── libero100_dataset.py        # PyTorch Dataset over LIBERO-100 HDF5
    │   └── slot_dataset.py             # Dataset over pre-extracted slots
    └── models/
        ├── slot_encoder_interface.py   # VideoSAUR / DINO / placeholder wrappers
        └── cjepa_predictor_adapter.py  # Wraps C-JEPA MaskedSlotPredictor + loss
```

Sibling repo required: `../cjepa` (C-JEPA) — imported in-place, nothing copied.

---

## 1. Environment setup

```bash
# Create conda env (detects CUDA version automatically)
bash scripts/setup_env.sh

conda activate robo-jepa

# Verify everything is installed
python scripts/sanity_check.py
```

Detected environment: **RTX 4090, CUDA 11.8** → installs `torch==2.1.2+cu118`.

---

## 2. LIBERO-100 dataset

LIBERO-100 ships with expert demonstration HDF5 files.  
Point the code to them via environment variable (recommended):

```bash
export LIBERO_DATASETS_DIR=/path/to/libero/datasets
# Directory should contain:  libero_100/*.hdf5
```

Or set `libero_root` in `configs/data/libero_collect.yaml`.

---

## 3. Visualize a demo

```bash
# List all available tasks
python scripts/visualize_libero_rollout.py --list

# Visualize first demo of a task as MP4
python scripts/visualize_libero_rollout.py \
    --task KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet \
    --demo_id 0 \
    --output viz/demo.mp4

# GIF with action overlay
python scripts/visualize_libero_rollout.py \
    --task KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet \
    --output viz/demo.gif \
    --overlay \
    --fps 8

# Both cameras side-by-side
python scripts/visualize_libero_rollout.py \
    --task KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet \
    --camera both \
    --output viz/both_cams.mp4

# Plot action trajectory (no video)
python scripts/visualize_libero_rollout.py \
    --task KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet \
    --plot_actions \
    --output viz/actions.png

# Frame grid overview
python scripts/visualize_libero_rollout.py \
    --task KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet \
    --frame_grid \
    --output viz/grid.png

# Explicit HDF5 path
python scripts/visualize_libero_rollout.py \
    --file /data/libero_100/KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_demo.hdf5 \
    --demo_id 3 \
    --output viz/demo3.mp4

# Specific frame range
python scripts/visualize_libero_rollout.py \
    --task KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet \
    --start_frame 10 --end_frame 60 \
    --output viz/clip.mp4
```

---

## 4. Dummy training step (no data)

```bash
# Verifies model forward/backward without any data
python scripts/train_cjepa_libero.py --dummy
```

---

## 5. Training — online mode (slot encoder runs each step)

```bash
# Edit configs/train/train_cjepa_libero.yaml first (set libero_root or env var)
python scripts/train_cjepa_libero.py \
    --config configs/train/train_cjepa_libero.yaml \
    --mode online
```

Online mode:
- Slot encoder extracts object slots from raw RGB each step
- Default slot encoder: `placeholder` (random) — change to `videosaur` or `dino_patch` in config

---

## 6. Training — offline mode (pre-extracted slots)

Pre-extract slots once, then train much faster:

```bash
# Step 1: extract slots (once)
# (slot extraction script to be added — currently uses placeholder)
# python scripts/extract_slots.py \
#     --libero_root /data/libero_100 \
#     --out_dir slot_cache/libero100 \
#     --encoder videosaur \
#     --checkpoint /path/to/videosaur.ckpt

# Step 2: train on cached slots
python scripts/train_cjepa_libero.py \
    --config configs/train/train_cjepa_libero.yaml \
    --mode offline \
    --slot_cache_dir slot_cache/libero100
```

---

## 7. Configuration

### Model: `configs/model/cjepa_slots.yaml`

```yaml
slot_encoder:
  type: videosaur        # videosaur | dino_patch | placeholder
  num_slots: 7
  slot_dim: 128
  checkpoint_path: /path/to/videosaur.ckpt

predictor:
  history_frames: 5      # T_h context frames
  pred_frames: 3         # T_p future frames to predict
  num_masked_slots: 2    # M slots masked per step
  action_dim: 7          # LIBERO delta-EEF action dim
  loss_type: hungarian_mse
```

### Data: `configs/data/libero_collect.yaml`

```yaml
libero_root: null        # or /path/to/libero/datasets
camera: agentview        # agentview | hand | frontview | both
image_size: 128
history_frames: 5
pred_frames: 3
```

---

## C-JEPA integration

See `docs/integration_note.md` for a full breakdown.

Files imported from `../cjepa` (not copied):
- `src/cjepa_predictor.py` → `MaskedSlotPredictor`
- `src/custom_codes/hungarian.py` → `hungarian_matching_loss_AP`, `reorder_slots_to_match`

No `stable_worldmodel` / `stable_pretraining` dependencies.

---

## Action space

LIBERO actions are 7-dimensional delta end-effector commands:

| Index | Dimension | Unit |
|-------|-----------|------|
| 0 | dx | m/step |
| 1 | dy | m/step |
| 2 | dz | m/step |
| 3 | droll | rad/step |
| 4 | dpitch | rad/step |
| 5 | dyaw | rad/step |
| 6 | gripper | −1=close, +1=open |

Proprio stored as: `eef_pos(3) + eef_quat(4) + gripper_qpos(2)` = 9-dim.


### Generative AI Statement
The authors used Claude for codebase exploration, implementation support, documentation assistance, and brainstorming during the development of this project. Claude was used to help understand relevant repositories, review implementation details, compare design alternatives, identify potential issues, and suggest directions for further investigation. The authors independently evaluated all suggestions and retained full responsibility for all technical decisions, experimental design, model architecture choices, training procedures, evaluation protocols, analyses, and interpretation of results. AI-generated content was reviewed and modified by the authors as necessary, and AI-assisted artifacts were documented in accordance with course policy.