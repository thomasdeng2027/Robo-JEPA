# C-JEPA Integration Note

Repo location: `/juno/u/jingyuny/projects/p_vla/cjepa`

## Files Imported (via sys.path, not copied)

| C-JEPA path | How used | Purpose |
|---|---|---|
| `src/cjepa_predictor.py` | `import` via sys.path | `MaskedSlotPredictor`, `MaskedSlot_AP_Predictor` |
| `src/custom_codes/hungarian.py` | `import` via sys.path | `hungarian_matching_loss_AP`, `reorder_slots_to_match` |
| `src/world_models/dinowm_causal.py` | reference only | Architecture reference for `CausalWM` |
| `src/third_party/videosaur/` | optional install | VideoSAUR slot encoder |

## Files NOT used

- `src/aloe_train.py` — VQA downstream task, not needed
- `src/plan/` — planning/MPPI solver, not needed for training
- `src/train/train_causal*.py` — we write our own training loop
- `dataset/clevrer/`, `dataset/pusht/`, `dataset/phyre/` — different envs
- `src/custom_codes/custom_dataset.py` — uses `stable_worldmodel` which we don't install;
  we write `libero100_dataset.py` and `slot_dataset.py` from scratch without that dependency

## Data source

**LIBERO-100** expert demo HDF5 files are read directly (no simulation collection step).
`src/data/libero100_dataset.py` → `LIBERO100Dataset` wraps them as a PyTorch Dataset.
Discovery: `LIBERO_DATASETS_DIR` env var → LIBERO package path → common default paths.

## Key API Contracts

### MaskedSlotPredictor (cjepa/src/cjepa_predictor.py)

```python
predictor = MaskedSlotPredictor(
    num_slots=N,          # e.g. 7
    slot_dim=D,           # e.g. 128
    history_frames=T_h,   # e.g. 5
    pred_frames=T_p,      # e.g. 3
    num_masked_slots=M,   # e.g. 2
    depth=6, heads=16, dim_head=64, mlp_dim=2048,
)

# Training
out, masked_indices = predictor(x)      # x: (B, T_h, N, D) -> out: (B, T_h+T_p, N, D)

# Inference
future = predictor.inference(x)         # x: (B, T_h, N, D) -> future: (B, T_p, N, D)
```

### Hungarian Loss (cjepa/src/custom_codes/hungarian.py)

```python
loss_dict = hungarian_matching_loss_AP(pred, target)
# pred, target: (B, T, N, D) -> {"pixels_loss": scalar}
```

## Masking Logic (in MaskedSlotPredictor.prepare_input)

- t=0: always visible (identity anchor)
- Masked slots: visible at t=0, replaced with mask token at t=1..T_hist+T_pred
- Unmasked slots: visible at t=0..T_hist, replaced with mask token at t=T_hist..T_hist+T_pred
- Loss computed only on masked slot positions

## Dependencies NOT pulled from stable_worldmodel / stable_pretraining

`ClevrerVideoDataset` and `PushTSlotDataset` in C-JEPA require `stable_worldmodel` (SWM) and
`stable_pretraining` (SPT) which are private Galil-AI packages. We do NOT depend on those.
Our `slot_dataset.py` replaces `PushTSlotDataset` without that dependency.
