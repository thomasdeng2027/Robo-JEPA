#!/usr/bin/env python3
"""
eval_aloe_compare.py — Compare ALOE task-match accuracy across slot sources.

Evaluates a single trained ALOE checkpoint on multiple slot caches (GT, v6a rollout,
v6b rollout, v6c rollout, OC-JEPA rollout) and prints a comparison table.

The recommended workflow:
  Step 1 — extract GT slots once:
      python scripts/extract_slots.py --ckpt checkpoints/videosaur_libero/step_0100000.pt \
          --cfg configs/train/videosaur_libero.yaml --out slot_cache/libero100_gt

  Step 2 — train ALOE on GT slots (upper bound):
      python scripts/train_libero_vqa.py \
          --slot_cache slot_cache/libero100_gt \
          --ckpt_dir   checkpoints/aloe_libero_gt \
          --max_epochs 400

  Step 3 — rollout each C-JEPA variant (run once per variant):
      for VARIANT in v6a v6b v6c; do
          python scripts/rollout_libero_slots.py \
              --slots      slot_cache/libero100_gt \
              --checkpoint checkpoints/cjepa_libero_${VARIANT}/ckpt_last.pt \
              --config     configs/train/train_cjepa_libero_${VARIANT}.yaml \
              --output     slot_cache/libero100_${VARIANT}_rollout
      done

  Step 4 — rollout OC-JEPA baseline (non-masked, trained in cjepa/):
      python /path/to/cjepa/scripts/rollout_ocjepa_libero.py \
          --slots      slot_cache/libero100_gt \
          --checkpoint /path/to/cjepa/checkpoints/ocjepa_libero/best.pt \
          --output     slot_cache/libero100_ocjepa_rollout

  Step 5 — run this comparison script:
      python scripts/eval_aloe_compare.py \
          --checkpoint checkpoints/aloe_libero_gt/epoch_0399.pt \
          --slots "GT:slot_cache/libero100_gt" \
          --slots "OC-JEPA (no mask):slot_cache/libero100_ocjepa_rollout" \
          --slots "v6a (MSE):slot_cache/libero100_v6a_rollout" \
          --slots "v6b (H-MSE):slot_cache/libero100_v6b_rollout" \
          --slots "v6c (H-MSE+nw):slot_cache/libero100_v6c_rollout"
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


# ── Evaluation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_one(model: CLEVRERTransformerModel, loader: DataLoader, device: str) -> dict:
    """Evaluate ALOE on one slot cache. Returns accuracy and question count."""
    model.eval()
    total_acc, total_n = 0.0, 0
    for batch in tqdm(loader, desc="  eval", leave=False):
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        out = model(batch)
        m   = model.calc_eval_metrics(batch, out)
        n   = m.get("multiple_choice_n", 0)
        total_acc += m.get("multiple_choice_acc", 0.0) * n
        total_n   += n
    return {"acc": total_acc / max(total_n, 1), "n": total_n}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Compare ALOE task-match accuracy across slot sources",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--checkpoint", required=True,
        help="Trained ALOE checkpoint (.pt) — typically trained on GT slots",
    )
    p.add_argument(
        "--slots", action="append", default=[], metavar="LABEL:PATH",
        help=(
            "Slot cache to evaluate, as LABEL:PATH. "
            "Repeat for each variant, e.g. "
            "'--slots GT:slot_cache/gt --slots v6b:slot_cache/v6b_rollout'. "
            "Results are printed in the order given."
        ),
    )
    # Dataset params (must match ALOE training)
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

    if not args.slots:
        p.error("Provide at least one --slots LABEL:PATH")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Parse LABEL:PATH pairs
    entries: list[tuple[str, str]] = []
    for s in args.slots:
        if ":" not in s:
            p.error(f"--slots must be LABEL:PATH, got: {s!r}")
        label, path = s.split(":", 1)
        entries.append((label.strip(), path.strip()))

    # Build vocab from first slot cache (GT should have all tasks)
    first_path = entries[0][1]
    trajs_ref  = _discover_trajectories(first_path)
    task_names = sorted(set(t["task_name"] for t in trajs_ref))
    vocab      = build_libero_vocab(task_names)
    vocab_size = len(vocab)
    print(f"Reference slot cache: {first_path}")
    print(f"  tasks={len(task_names)}  vocab_size={vocab_size}")

    # Load ALOE checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device)
    saved_vocab_size = ckpt.get("vocab_size", vocab_size)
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
    trained_epoch = ckpt.get("epoch", "?")
    print(f"Loaded ALOE: {args.checkpoint}  (epoch={trained_epoch}, vocab={saved_vocab_size})")

    chance = 1.0 / (args.n_distractors + 1)
    results: list[tuple[str, float, int]] = []

    # Evaluate on each slot cache
    for label, slot_path in entries:
        print(f"\n[{label}]  {slot_path}")
        if not Path(slot_path).exists():
            print(f"  WARNING: path does not exist, skipping.")
            results.append((label, float("nan"), 0))
            continue

        _, val_ds = build_libero_vqa_datasets(
            slot_cache_dir  = slot_path,
            n_sample_frames = args.n_sample_frames,
            n_distractors   = args.n_distractors,
            max_task_len    = args.max_task_len,
            val_fraction    = args.val_fraction,
        )
        loader = DataLoader(
            val_ds,
            batch_size  = args.batch_size,
            shuffle     = False,
            num_workers = args.num_workers,
            collate_fn  = libero_vqa_collate_fn,
            pin_memory  = True,
            drop_last   = False,
        )
        res = evaluate_one(model, loader, device)
        results.append((label, res["acc"], res["n"]))
        print(f"  task_match_acc={res['acc']*100:.2f}%  (n={res['n']})")

    # Print comparison table
    col_w = max(len(label) for label, *_ in results) + 2
    print(f"\n{'='*60}")
    print(f"  ALOE Task-Match Comparison  (chance={chance*100:.1f}%,  K={args.n_distractors+1})")
    print(f"{'='*60}")
    print(f"  {'Model / Slot Source':<{col_w}}  {'Acc':>7}  {'vs chance':>10}  n")
    print(f"  {'-'*col_w}  {'-------':>7}  {'----------':>10}  ---")
    for label, acc, n in results:
        if acc != acc:  # nan
            print(f"  {label:<{col_w}}  {'N/A':>7}  {'':>10}  (missing)")
        else:
            gain = (acc - chance) * 100
            print(f"  {label:<{col_w}}  {acc*100:>6.2f}%  {gain:>+9.2f}pp  {n}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
