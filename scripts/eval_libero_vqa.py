#!/usr/bin/env python3
"""
eval_libero_vqa.py — Evaluate the ALOE task-match model on LIBERO-100 held-out slots.

Metrics:
  - Task-match accuracy: given a slot trajectory + K candidate task descriptions,
    what fraction of the time does the model correctly identify the task?
    (Chance = 1/K = 25% for K=4 with n_distractors=3)

Comparison modes:
  - GT slots: VideoSAUR slots from full trajectory (upper bound)
  - Rollout slots: C-JEPA predicted slots from first obs_frac of trajectory

Usage:
    # Evaluate GT slots
    python scripts/eval_libero_vqa.py \
        --slot_cache slot_cache/libero100_videosaur \
        --checkpoint checkpoints/aloe_libero_gt/epoch_0199.pt \
        --label "GT slots"

    # Evaluate rollout slots (compare with GT to see world model quality)
    python scripts/eval_libero_vqa.py \
        --slot_cache slot_cache/libero100_videosaur_rollout \
        --checkpoint checkpoints/aloe_libero_gt/epoch_0199.pt \
        --label "C-JEPA rollout (obs_frac=0.5)"

    # Run both in sequence for quick comparison
    for CACHE in slot_cache/libero100_videosaur slot_cache/libero100_videosaur_rollout; do
        python scripts/eval_libero_vqa.py --slot_cache $CACHE \
            --checkpoint checkpoints/aloe_libero_gt/epoch_0199.pt
    done
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

_REPO_ROOT = str(Path(__file__).parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.models.clevrer_aloe import CLEVRERTransformerModel
from src.data.libero_vqa_dataset import (
    build_libero_vqa_datasets,
    libero_vqa_collate_fn,
    _discover_trajectories,
    build_libero_vocab,
)
from scripts.train_libero_vqa import build_aloe_for_libero


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    total_acc, total_n = 0.0, 0
    per_task_acc   = {}
    per_task_n     = {}

    for batch in tqdm(loader, desc="Evaluating"):
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        out   = model(batch)
        m     = model.calc_eval_metrics(batch, out)
        n     = m.get("multiple_choice_n", 0)
        acc   = m.get("multiple_choice_acc", 0.0)
        total_acc += acc * n
        total_n   += n

    return {
        "task_match_acc": total_acc / max(total_n, 1),
        "n_questions":    total_n,
    }


def main():
    p = argparse.ArgumentParser(description="Evaluate ALOE task-match on LIBERO")
    p.add_argument("--slot_cache",    required=True,
                   help="Slot cache dir (GT or rollout)")
    p.add_argument("--checkpoint",    required=True,
                   help="ALOE checkpoint (.pt)")
    p.add_argument("--label",         default="",
                   help="Description for this evaluation run")
    # Dataset params (must match training)
    p.add_argument("--n_sample_frames", type=int, default=10)
    p.add_argument("--n_distractors",   type=int, default=3)
    p.add_argument("--max_task_len",    type=int, default=20)
    p.add_argument("--val_fraction",    type=float, default=0.1)
    p.add_argument("--slot_size",       type=int, default=128)
    p.add_argument("--num_layers",      type=int, default=6)
    p.add_argument("--num_heads",       type=int, default=8)
    p.add_argument("--ffn_dim",         type=int, default=512)
    p.add_argument("--batch_size",      type=int, default=128)
    p.add_argument("--num_workers",     type=int, default=4)
    p.add_argument("--device",          default=None)
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Rebuild vocab from slot cache (same as training)
    trajs      = _discover_trajectories(args.slot_cache)
    task_names = sorted(set(t["task_name"] for t in trajs))
    vocab      = build_libero_vocab(task_names)
    vocab_size = len(vocab)

    # Load checkpoint (may contain vocab_size override)
    ckpt = torch.load(args.checkpoint, map_location=device)
    saved_vocab_size = ckpt.get("vocab_size", vocab_size)

    # Build model
    model = build_aloe_for_libero(
        vocab_size      = saved_vocab_size,
        slot_size       = args.slot_size,
        n_sample_frames = args.n_sample_frames,
        n_distractors   = args.n_distractors,
        max_task_len    = args.max_task_len,
        num_layers      = args.num_layers,
        num_heads       = args.num_heads,
        ffn_dim         = args.ffn_dim,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"Loaded ALOE from {args.checkpoint}  (vocab_size={saved_vocab_size})")

    # Build val dataset
    _, val_ds = build_libero_vqa_datasets(
        slot_cache_dir  = args.slot_cache,
        n_sample_frames = args.n_sample_frames,
        n_distractors   = args.n_distractors,
        max_task_len    = args.max_task_len,
        val_fraction    = args.val_fraction,
    )
    loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=libero_vqa_collate_fn,
        pin_memory=True, drop_last=False,
    )

    results = evaluate(model, loader, device)

    chance = 1.0 / (args.n_distractors + 1)
    label  = args.label or args.slot_cache
    print(f"\n  === LIBERO Task-Match Accuracy{' — ' + label if label else ''} ===")
    print(f"  Task-match accuracy: {results['task_match_acc']*100:.2f}%  "
          f"(n={results['n_questions']},  chance={chance*100:.1f}%,  "
          f"gain over chance: {(results['task_match_acc'] - chance)*100:+.2f}pp)")


if __name__ == "__main__":
    main()
