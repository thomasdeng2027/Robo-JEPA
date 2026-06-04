#!/usr/bin/env python3
"""
rollout_clevrer_slots.py — Extend CLEVRER slot trajectories using the C-JEPA predictor.

Takes pre-extracted 128-frame slot trajectories and uses the trained C-JEPA predictor
to auto-regressively predict 32 future frames, producing 160-frame trajectories.

The 160-frame trajectories are used by CLEVRERSlotsVQADataset to answer predictive
questions (q_subtype == 2) using future frames beyond the observed video.

Input pickle format:  {split: {video_fn: ndarray(128, N, C)}}
Output pickle format: {split: {video_fn: ndarray(160, N, C)}}

Usage:
    python scripts/rollout_clevrer_slots.py \
        --slots      clevrer_slots.pkl \
        --checkpoint checkpoints/cjepa_clevrer/ckpt.pt \
        --config     configs/train/train_cjepa_clevrer.yaml \
        --output     clevrer_slots_rollout.pkl

Notes:
    - The C-JEPA predictor must be trained on CLEVRER slots (not LIBERO).
    - pred_frames in config determines how many frames are predicted at once.
    - We autoregressively chain predictions to reach 160 total frames.
    - frame_offset=1 (no striding) — we predict at full frame resolution.
"""

from __future__ import annotations

import argparse
import pickle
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


OBS_FRAMES    = 128
TARGET_FRAMES = 160
EXTRA_FRAMES  = TARGET_FRAMES - OBS_FRAMES   # 32


@torch.no_grad()
def rollout_single(
    predictor:     RoboJEPAPredictor,
    obs_slots:     torch.Tensor,   # (T_obs=128, N, D)
    history_frames: int,
    pred_frames:    int,
    device:        str,
) -> np.ndarray:
    """
    Autoregressively extend obs_slots from 128 to 160 frames.

    Returns:
        ndarray (160, N, D) float32
    """
    slots = obs_slots.float().to(device)   # (128, N, D)

    # Accumulate predicted frames beyond OBS_FRAMES
    extended = [slots]  # we'll cat along dim 0

    remaining = EXTRA_FRAMES
    while remaining > 0:
        n_predict  = min(pred_frames, remaining)
        # Use the last history_frames slots as context
        context    = extended[-1] if len(extended) == 1 else torch.cat(extended, dim=0)
        context    = context[-history_frames:]      # (T_h, N, D)
        context    = context.unsqueeze(0)           # (1, T_h, N, D)

        # No action conditioning for CLEVRER (physics world, not robot)
        # Pass zeros as dummy actions if the model requires them
        if predictor.condition_on_actions:
            A       = predictor.action_encoder.action_dim
            actions = torch.zeros(1, history_frames, A, device=device)
            pred    = predictor.predict(context, actions)  # (1, pred_frames, N, D)
        else:
            pred    = predictor.predict(context)            # (1, pred_frames, N, D)

        pred = pred[0, :n_predict]      # (n_predict, N, D)
        extended.append(pred)
        remaining -= n_predict

    all_slots = torch.cat(extended, dim=0)          # (128+32, N, D) = (160, N, D)
    return all_slots[:TARGET_FRAMES].cpu().numpy().astype(np.float32)


def main():
    parser = argparse.ArgumentParser(
        description="Rollout CLEVRER slots using C-JEPA predictor")
    parser.add_argument("--slots",      required=True,
                        help="Input slots pickle {split: {fn: arr(128, N, C)}}")
    parser.add_argument("--checkpoint", required=True,
                        help="C-JEPA predictor checkpoint .pt file")
    parser.add_argument("--config",     required=True,
                        help="C-JEPA predictor training config YAML")
    parser.add_argument("--output",     default="clevrer_slots_rollout.pkl",
                        help="Output pickle path")
    parser.add_argument("--splits",     nargs="+", default=["train", "val", "test"],
                        help="Splits to rollout (default: train val test)")
    parser.add_argument("--device",     default=None)
    parser.add_argument("--no_actions", action="store_true",
                        help="Force zero-action conditioning (use for CLEVRER)")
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
    print(f"Loaded predictor from {args.checkpoint}")
    print(f"  history_frames={predictor.history_frames}, pred_frames={predictor.pred_frames}")

    history_frames = predictor.history_frames
    pred_frames    = predictor.pred_frames

    # Load input slots
    print(f"Loading slots from {args.slots} …")
    with open(args.slots, "rb") as f:
        all_slots = pickle.load(f)

    all_rollout = {}
    for split in args.splits:
        if split not in all_slots:
            print(f"[WARNING] Split {split!r} not in slots pickle, skipping.")
            continue

        split_slots = all_slots[split]
        print(f"\n[{split}] Rolling out {len(split_slots)} videos …")
        t0 = time.time()

        rollout_slots: dict[str, np.ndarray] = {}
        for i, (video_fn, obs) in enumerate(split_slots.items()):
            # obs: (T, N, C) — could be less than 128 for very short videos
            T = obs.shape[0]
            if T < history_frames:
                # Pad if too short
                pad  = np.zeros((history_frames - T, obs.shape[1], obs.shape[2]),
                                dtype=obs.dtype)
                obs  = np.concatenate([obs, pad], axis=0)

            obs_tensor = torch.from_numpy(obs[:OBS_FRAMES])

            rolled = rollout_single(
                predictor      = predictor,
                obs_slots      = obs_tensor,
                history_frames = history_frames,
                pred_frames    = pred_frames,
                device         = device,
            )
            rollout_slots[video_fn] = rolled

            if (i + 1) % 500 == 0 or (i + 1) == len(split_slots):
                elapsed = time.time() - t0
                print(f"  [{i+1}/{len(split_slots)}]  "
                      f"{(i+1)/max(elapsed,1e-6):.1f} vid/s  "
                      f"last: {video_fn} → {rolled.shape}")

        all_rollout[split] = rollout_slots
        print(f"[{split}] Done: {len(rollout_slots)} videos, "
              f"{time.time()-t0:.0f}s")

    print(f"\nSaving to {args.output} …")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(all_rollout, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved. Sizes: { {k: len(v) for k, v in all_rollout.items()} }")


if __name__ == "__main__":
    main()
