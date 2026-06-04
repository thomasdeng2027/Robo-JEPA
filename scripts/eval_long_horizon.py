#!/usr/bin/env python3
"""
eval_long_horizon.py — run LongHorizonEvaluator on a saved checkpoint.

Usage:
    python scripts/eval_long_horizon.py \
        --ckpt checkpoints/videosaur_libero/step_0100000.pt \
        --cfg  configs/train/videosaur_libero.yaml \
        --libero_root /path/to/libero_datasets
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
from omegaconf import OmegaConf

from src.data.libero100_dataset import find_libero100_demos
from src.data.trajectory_split import load_or_create_split
from src.eval.long_horizon_eval import LongHorizonEvaluator
from src.models.videosaur_world_model import VideoSAURWorldModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt",        required=True,  help="Checkpoint .pt path")
    parser.add_argument("--cfg",         default="configs/train/videosaur_libero.yaml")
    parser.add_argument("--libero_root", default=None)
    parser.add_argument("--max_trajs",   type=int, default=50)
    parser.add_argument("--max_T",       type=int, default=300)
    parser.add_argument("--out",         default=None,   help="Output JSON path")
    parser.add_argument("--device",      default="cuda")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.cfg)

    device = args.device
    if not torch.cuda.is_available():
        device = "cpu"

    # ── Model ──
    model = VideoSAURWorldModel.from_config(cfg).to(device)
    ckpt  = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(VideoSAURWorldModel.remap_state_dict(ckpt["model"]))
    model.eval()
    print(f"Loaded checkpoint from {args.ckpt} (step {ckpt.get('step', '?')})")

    # ── Data ──
    libero_root = (
        args.libero_root
        or cfg.data.get("libero_root")
        or os.environ.get("LIBERO_DATASETS_DIR")
    )
    if libero_root is None:
        raise ValueError("Provide --libero_root or set LIBERO_DATASETS_DIR")

    demo_files = find_libero100_demos(libero_root)
    split = load_or_create_split(
        demo_files,
        split_json = cfg.data.split_json,
        train_frac = cfg.data.train_frac,
        val_frac   = cfg.data.val_frac,
        seed       = cfg.data.seed,
    )
    test_trajs = split["test"]
    print(f"Evaluating on {min(len(test_trajs), args.max_trajs)} test trajectories …")

    # ── Evaluate ──
    evaluator = LongHorizonEvaluator(
        model           = model,
        device          = device,
        max_trajectories = args.max_trajs,
        chunk_size      = 20,
    )
    results = evaluator.evaluate(
        test_trajs,
        image_size = cfg.data.image_size,
        camera     = cfg.data.camera,
        max_T      = args.max_T,
    )

    print("\n=== Long-horizon evaluation results ===")
    for k, v in sorted(results.items()):
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")

    out_path = args.out or Path(args.ckpt).with_suffix(".eval.json")
    scalar_results = {k: v for k, v in results.items() if isinstance(v, float)}
    with open(out_path, "w") as f:
        json.dump(scalar_results, f, indent=2)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
