#!/usr/bin/env python3
"""
eval_horizon_sweep.py — Sweep obs_frac and plot ALOE accuracy vs prediction horizon.

Runs rollouts at multiple obs_frac values for each model variant, evaluates with
ALOE, and plots accuracy vs fraction of trajectory predicted.

Usage:
    python scripts/eval_horizon_sweep.py \
        --aloe_ckpt checkpoints/aloe_libero_gt7/epoch_0149.pt \
        --gt_slots  slot_cache/libero100_videosaur
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import json
from pathlib import Path

import torch
import numpy as np
import matplotlib.pyplot as plt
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


MODELS = {
    "v6b (H-MSE)": {
        "checkpoint": "checkpoints/cjepa_libero_v6b/ckpt_step0100000.pt",
        "config":     "configs/train/train_cjepa_libero_v6b.yaml",
    },
    "v6e (35k)": {
        "checkpoint": "checkpoints/cjepa_libero_v6e/ckpt_step0035000.pt",
        "config":     "configs/train/train_cjepa_libero_v6e.yaml",
    },
    "v6f (25k)": {
        "checkpoint": "checkpoints/cjepa_libero_v6f/ckpt_step0025000.pt",
        "config":     "configs/train/train_cjepa_libero_v6f.yaml",
    },
}

OBS_FRACS = [0.5, 0.6, 0.7, 0.8, 0.9]


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_acc, total_n = 0.0, 0
    for batch in tqdm(loader, desc="  eval", leave=False):
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        out = model(batch)
        m   = model.calc_eval_metrics(batch, out)
        n   = m.get("multiple_choice_n", 0)
        total_acc += m.get("multiple_choice_acc", 0.0) * n
        total_n   += n
    return total_acc / max(total_n, 1)


def run_rollout(slots_in, checkpoint, config, slots_out, obs_frac):
    """Run rollout_libero_slots.py as a subprocess."""
    if Path(slots_out).exists() and any(Path(slots_out).iterdir()):
        print(f"  [skip] {slots_out} already exists")
        return
    cmd = [
        sys.executable, "scripts/rollout_libero_slots.py",
        "--slots",      slots_in,
        "--checkpoint", checkpoint,
        "--config",     config,
        "--output",     slots_out,
        "--obs_frac",   str(obs_frac),
    ]
    print(f"  Running: obs_frac={obs_frac}  → {slots_out}")
    result = subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aloe_ckpt", default="checkpoints/aloe_libero_gt7/epoch_0149.pt")
    p.add_argument("--gt_slots",  default="slot_cache/libero100_videosaur")
    p.add_argument("--out_dir",   default="slot_cache/horizon_sweep")
    p.add_argument("--results",   default="results/horizon_sweep.json")
    p.add_argument("--plot",      default="results/horizon_sweep.png")
    p.add_argument("--num_slots", type=int, default=7)
    p.add_argument("--device",    default=None)
    p.add_argument("--eval_only", action="store_true",
                   help="Skip rollouts, just eval existing caches and plot")
    args = p.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # Load ALOE
    print(f"Loading ALOE: {args.aloe_ckpt}")
    ckpt = torch.load(args.aloe_ckpt, map_location=device)
    model = build_aloe_for_libero(
        vocab_size = ckpt.get("vocab_size", 83),
        slot_size  = 128,
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    # GT accuracy (obs_frac=1.0, no rollout)
    print("\n=== Evaluating GT ===")
    _, val_ds = build_libero_vqa_datasets(
        args.gt_slots, num_slots=args.num_slots, val_fraction=0.1)
    loader = DataLoader(val_ds, batch_size=128, shuffle=False,
                        collate_fn=libero_vqa_collate_fn, num_workers=4)
    gt_acc = evaluate(model, loader, device)
    print(f"  GT acc = {gt_acc*100:.2f}%")

    results = {"GT": {1.0: gt_acc}}

    # Sweep each model × each obs_frac
    for model_name, cfg in MODELS.items():
        print(f"\n=== {model_name} ===")
        results[model_name] = {}

        for frac in OBS_FRACS:
            slug = model_name.replace(" ", "_").replace("(", "").replace(")", "").replace("%","")
            cache_dir = f"{args.out_dir}/{slug}_obs{int(frac*100)}"

            # Check if we already have this rollout (e.g. v6b 50% and 90% from earlier)
            existing = {
                "v6b_(H-MSE)_obs50": "slot_cache/libero100_v6b_rollout",
                "v6b_(H-MSE)_obs90": "slot_cache/libero100_v6b_rollout_90",
            }
            key = f"{slug}_obs{int(frac*100)}"
            if key in existing and Path(existing[key]).exists():
                cache_dir = existing[key]
                print(f"  [reuse] {cache_dir}")
            elif not args.eval_only:
                run_rollout(args.gt_slots, cfg["checkpoint"],
                            cfg["config"], cache_dir, frac)

            if not Path(cache_dir).exists():
                print(f"  [missing] {cache_dir}, skipping")
                continue

            _, val_ds = build_libero_vqa_datasets(
                cache_dir, num_slots=args.num_slots, val_fraction=0.1)
            loader = DataLoader(val_ds, batch_size=128, shuffle=False,
                                collate_fn=libero_vqa_collate_fn, num_workers=4)
            acc = evaluate(model, loader, device)
            results[model_name][frac] = acc
            pct_pred = (1 - frac) * 100
            print(f"  obs_frac={frac}  ({pct_pred:.0f}% predicted)  acc={acc*100:.2f}%")

    # Save results
    serializable = {k: {str(f): v for f, v in d.items()} for k, d in results.items()}
    with open(args.results, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved → {args.results}")

    # Plot
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.axhline(gt_acc * 100, color="black", linestyle="--", label="GT (97.2%)")
    ax.axhline(25.0, color="gray", linestyle=":", alpha=0.6, label="Chance (25%)")

    colors = ["#e41a1c", "#377eb8", "#4daf4a"]
    for (model_name, accs), color in zip(
        [(k, v) for k, v in results.items() if k != "GT"], colors
    ):
        fracs = sorted(float(f) for f in accs)
        pct_pred = [(1 - f) * 100 for f in fracs]
        acc_vals = [accs[f] * 100 for f in fracs]
        ax.plot(pct_pred, acc_vals, marker="o", label=model_name, color=color)

    ax.set_xlabel("% of trajectory predicted (← harder)")
    ax.set_ylabel("ALOE task-match accuracy (%)")
    ax.set_title("World model VQA accuracy vs prediction horizon")
    ax.set_xlim(5, 55)
    ax.set_ylim(0, 105)
    ax.invert_xaxis()
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.plot, dpi=150)
    print(f"Plot saved → {args.plot}")
    plt.show()


if __name__ == "__main__":
    main()
