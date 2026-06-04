#!/usr/bin/env python3
"""
eval_clevrer_vqa.py — Evaluate the trained ALOE VQA model on CLEVRER val/test.

Prints per-question-type accuracy:
  - Descriptive (factual questions, cls head, cross-entropy)
  - Explanatory (causal MC questions)
  - Predictive  (future-event MC questions — relies on world model rollout)
  - Counterfactual (intervention MC questions)

Usage:
    # Evaluate on val split
    python scripts/eval_clevrer_vqa.py \
        --data_root data/clevrer \
        --slots     clevrer_slots_rollout.pkl \
        --checkpoint checkpoints/aloe_clevrer_rollout/epoch_0399.pt \
        --split     val

    # Compare GT slots vs rollout slots on the same checkpoint
    python scripts/eval_clevrer_vqa.py \
        --data_root  data/clevrer \
        --slots      clevrer_slots.pkl \
        --checkpoint checkpoints/aloe_clevrer/epoch_0399.pt \
        --split val --label "GT slots (upper bound)"

    python scripts/eval_clevrer_vqa.py \
        --data_root  data/clevrer \
        --slots      clevrer_slots_rollout.pkl \
        --checkpoint checkpoints/aloe_clevrer/epoch_0399.pt \
        --split val --label "World-model rollout"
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

from src.models.clevrer_aloe import build_clevrer_aloe
from src.data.clevrer_vqa_dataset import (
    build_clevrer_vqa_datasets,
    CLEVRERSlotsVQADataset,
    clevrer_collate_fn,
)


@torch.no_grad()
def evaluate(
    model:       torch.nn.Module,
    data_loader: DataLoader,
    device:      str,
    split:       str = "val",
) -> dict:
    """Run full evaluation loop, return per-type accuracy dict."""
    model.eval()

    # Accumulators: (sum_weighted_acc, total_count) per metric
    acc_sum   = {}
    acc_count = {}

    for batch in tqdm(data_loader, desc=f"Evaluating [{split}]"):
        batch = {k: v.to(device) if torch.is_tensor(v) else v
                 for k, v in batch.items()}
        out = model(batch)
        m   = model.calc_eval_metrics(batch, out)

        for k, v in m.items():
            if k.endswith("_acc"):
                n_key = k.replace("_acc", "_n")
                n     = m.get(n_key, 0)
                acc_sum[k]   = acc_sum.get(k, 0.0) + v * n
                acc_count[k] = acc_count.get(k, 0) + n

    results = {}
    for k in acc_sum:
        n = acc_count.get(k, 1)
        results[k] = acc_sum[k] / max(n, 1)
        results[k.replace("_acc", "_n")] = acc_count.get(k, 0)

    return results


def print_results(results: dict, label: str = ""):
    header = f"  === Evaluation Results{' — ' + label if label else ''} ==="
    print(header)
    print("  " + "-" * (len(header) - 2))

    def fmt(key):
        acc = results.get(key, 0.0)
        n   = results.get(key.replace("_acc", "_n"), 0)
        return f"{acc*100:.2f}%  (n={n})"

    print(f"  Descriptive:      {fmt('descriptive_acc')}")
    print(f"  Explanatory:      {fmt('explanatory_acc')}")
    print(f"  Predictive:       {fmt('predictive_acc')}")
    print(f"  Counterfactual:   {fmt('counterfactual_acc')}")
    print(f"  Multiple-choice:  {fmt('multiple_choice_acc')}")
    print()


def main():
    p = argparse.ArgumentParser(description="Evaluate ALOE VQA on CLEVRER")
    p.add_argument("--data_root",   required=True,
                   help="CLEVRER data root (contains questions/)")
    p.add_argument("--slots",       required=True,
                   help="Slots pickle: {split: {video_fn: array(T, N, C)}}")
    p.add_argument("--checkpoint",  required=True,
                   help="ALOE model checkpoint (.pt)")
    p.add_argument("--vocab_file",  default=None)
    p.add_argument("--split",       choices=["val", "test"], default="val")
    p.add_argument("--label",       default="", help="Description for this eval")
    p.add_argument("--batch_size",  type=int, default=256)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--slot_size",     type=int, default=128)
    p.add_argument("--max_n_objects", type=int, default=6)
    p.add_argument("--num_layers",    type=int, default=12)
    p.add_argument("--num_heads",     type=int, default=8)
    p.add_argument("--device",      default=None)
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Build model and load checkpoint
    model = build_clevrer_aloe(
        slot_size     = args.slot_size,
        max_n_objects = args.max_n_objects,
        num_layers    = args.num_layers,
        num_heads     = args.num_heads,
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt.get("model", ckpt))
    print(f"Loaded ALOE from {args.checkpoint}")

    # Build dataset
    if args.split == "val":
        _, dataset = build_clevrer_vqa_datasets(
            data_root  = args.data_root,
            slots_pkl  = args.slots,
            vocab_file = args.vocab_file,
        )
    else:
        dataset = build_clevrer_vqa_datasets(
            data_root  = args.data_root,
            slots_pkl  = args.slots,
            vocab_file = args.vocab_file,
            test_only  = True,
        )

    loader = DataLoader(
        dataset,
        batch_size   = args.batch_size,
        shuffle      = False,
        num_workers  = args.num_workers,
        collate_fn   = clevrer_collate_fn,
        pin_memory   = True,
        drop_last    = False,
    )

    results = evaluate(model, loader, device, split=args.split)
    print_results(results, label=args.label or args.checkpoint)


if __name__ == "__main__":
    main()
