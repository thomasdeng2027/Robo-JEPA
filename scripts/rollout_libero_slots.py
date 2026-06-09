#!/usr/bin/env python3
"""
rollout_libero_slots.py — Extend LIBERO slot trajectories using the C-JEPA predictor.

Takes the slot cache written by scripts/extract_slots.py (one .npy per trajectory)
and creates a parallel cache with additional predicted frames appended.

This lets eval_libero_vqa.py test whether the world model predicts task-relevant
slot dynamics from partial observations (key for predictive VQA evaluation).

Input layout (slot_cache_dir):
    {task_name}/{demo_key}_slots.npy   (T, N, D) float32

Output layout (output_dir):
    {task_name}/{demo_key}_slots.npy   (T + pred_frames * n_rollout_steps, N, D)

Usage:
    python scripts/rollout_libero_slots.py \
        --slots      slot_cache/libero100_videosaur \
        --checkpoint checkpoints/cjepa_libero_v2/ckpt_step0050000.pt \
        --config     configs/train/train_cjepa_libero.yaml \
        --output     slot_cache/libero100_videosaur_rollout \
        --obs_frac   0.5    # use first 50% of frames as context, predict rest

The --obs_frac flag controls the evaluation scenario:
    0.5  → predict the second half of each trajectory from the first half
    0.25 → extreme: only show first quarter, predict remaining 75%
    1.0  → GT slots only (no rollout — same as original cache, for ablation)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

_REPO_ROOT = str(Path(__file__).parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.models.cjepa_predictor_adapter import RoboJEPAPredictor


@torch.no_grad()
def rollout_trajectory(
    predictor:     RoboJEPAPredictor,
    obs_slots:     np.ndarray,   # (T_obs, N, D) — context frames
    target_len:    int,          # desired total frames after rollout
    device:        str,
) -> np.ndarray:
    """
    Autoregressively extend obs_slots to target_len total frames.

    Returns:
        ndarray (target_len, N, D) float32
    """
    history_frames = predictor.history_frames
    pred_frames    = predictor.pred_frames
    action_dim     = predictor.action_encoder.action_dim \
                     if predictor.condition_on_actions else None

    # Start from observed slots
    all_slots = [obs_slots.astype(np.float32)]
    current_len = obs_slots.shape[0]

    while current_len < target_len:
        # Build context: last history_frames from what we have so far
        context_np = np.concatenate(all_slots, axis=0)[-history_frames:]  # (T_h, N, D)
        context    = torch.from_numpy(context_np).unsqueeze(0).to(device)  # (1, T_h, N, D)

        if predictor.condition_on_actions:
            # Zero actions for world-model-only prediction (no robot action input)
            actions = torch.zeros(1, history_frames, action_dim, device=device)
            pred = predictor.predict(context, actions)
        else:
            pred = predictor.predict(context)

        n_to_add = min(pred_frames, target_len - current_len)
        all_slots.append(pred[0, :n_to_add].cpu().numpy())
        current_len += n_to_add

    full = np.concatenate(all_slots, axis=0)
    return full[:target_len].astype(np.float32)


def main():
    parser = argparse.ArgumentParser(
        description="Rollout LIBERO slot trajectories using C-JEPA predictor")
    parser.add_argument("--slots",      required=True,
                        help="Input slot cache dir (from scripts/extract_slots.py)")
    parser.add_argument("--checkpoint", required=True,
                        help="C-JEPA predictor checkpoint (.pt)")
    parser.add_argument("--config",     required=True,
                        help="C-JEPA predictor training config YAML")
    parser.add_argument("--output",     required=True,
                        help="Output slot cache dir for rollout slots")
    parser.add_argument("--obs_frac",   type=float, default=0.5,
                        help="Fraction of trajectory used as context (default 0.5)")
    parser.add_argument("--device",     default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load predictor
    cfg = OmegaConf.load(args.config)
    pred_cfg = OmegaConf.to_container(cfg.predictor, resolve=True)
    predictor = RoboJEPAPredictor(**pred_cfg).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    predictor.load_state_dict(ckpt.get("predictor", ckpt))
    predictor.eval()
    print(f"Loaded predictor: history_frames={predictor.history_frames}, "
          f"pred_frames={predictor.pred_frames}")

    in_root  = Path(args.slots)
    out_root = Path(args.output)
    obs_frac = args.obs_frac

    # Walk all task dirs
    task_dirs = sorted(d for d in in_root.iterdir() if d.is_dir())
    print(f"Found {len(task_dirs)} task dirs in {in_root}")

    n_done = n_skip = n_fail = 0
    t0 = time.time()

    for task_dir in task_dirs:
        task_name = task_dir.name
        out_task  = out_root / task_name
        out_task.mkdir(parents=True, exist_ok=True)

        npy_files = sorted(task_dir.glob("*_slots.npy"))
        for npy_path in npy_files:
            out_path = out_task / npy_path.name
            if out_path.exists():
                n_skip += 1
                continue
            try:
                slots = np.load(str(npy_path))   # (T, N, D)
                T     = slots.shape[0]

                if obs_frac >= 1.0:
                    # No rollout — just copy as-is
                    np.save(str(out_path), slots)
                else:
                    T_obs    = max(predictor.history_frames, int(T * obs_frac))
                    obs      = slots[:T_obs, :predictor.num_slots]
                    rolled   = rollout_trajectory(predictor, obs, T, device)
                    np.save(str(out_path), rolled)

                n_done += 1
            except Exception as e:
                print(f"  [WARN] {task_name}/{npy_path.name}: {e}")
                n_fail += 1

    elapsed = time.time() - t0
    print(f"\nDone: {n_done} written, {n_skip} skipped, {n_fail} failed  "
          f"({elapsed:.0f}s)")
    print(f"Rollout slot cache → {out_root}")


if __name__ == "__main__":
    main()
