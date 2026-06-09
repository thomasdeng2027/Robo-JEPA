#!/usr/bin/env python3
"""
plot_horizon_sweep.py — Regenerate horizon sweep figure from saved results JSON.

Usage:
    python scripts/plot_horizon_sweep.py \
        --results results/horizon_sweep.json \
        --plot    results/horizon_sweep_final.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

# Map internal JSON keys → display names
DISPLAY_NAMES = {
    "v6b (H-MSE)":          "H-MSE Loss",
    "v6e (35k)":            "Contrastive Loss (Ours)",
    "v6f (25k)":            "Inverse Dynamics Loss",
    "OC-JEPA (No Masking)": "OC-JEPA (No Masking)",
}

COLORS = {
    "H-MSE Loss":                "#377eb8",
    "Contrastive Loss (Ours)":   "#e41a1c",
    "Inverse Dynamics Loss":     "#4daf4a",
    "OC-JEPA (No Masking)":      "#ff7f00",
}

LINE_STYLES = {
    "H-MSE Loss":                "-",
    "Contrastive Loss (Ours)":   "-",
    "Inverse Dynamics Loss":     "--",
    "OC-JEPA (No Masking)":      "--",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/horizon_sweep.json")
    p.add_argument("--plot",    default="results/horizon_sweep_final.png")
    args = p.parse_args()

    with open(args.results) as f:
        raw = json.load(f)

    gt_acc = list(raw["GT"].values())[0]  # single entry at obs_frac=1.0

    fig, ax = plt.subplots(figsize=(7, 4))

    # Reference lines
    ax.axhline(gt_acc * 100, color="black", linestyle="--",
               linewidth=1.5, label=f"GT Slots ({gt_acc*100:.1f}%)")
    ax.axhline(25.0, color="gray", linestyle=":",
               linewidth=1.2, alpha=0.7, label="Chance (25%)")

    # Model curves
    for json_key, display_name in DISPLAY_NAMES.items():
        if json_key not in raw:
            continue
        accs = raw[json_key]
        fracs    = sorted(float(f) for f in accs)
        pct_pred = [(1 - f) * 100 for f in fracs]   # obs_frac → % predicted
        acc_vals = [accs[str(f)] * 100 for f in fracs]
        ax.plot(
            pct_pred, acc_vals,
            marker="o",
            markersize=5,
            linewidth=2,
            label=display_name,
            color=COLORS[display_name],
            linestyle=LINE_STYLES[display_name],
        )

    ax.set_xlabel("% of trajectory predicted (harder →)", fontsize=11)
    ax.set_ylabel("ALOE task-match accuracy (%)", fontsize=11)
    ax.set_title("World model VQA accuracy vs prediction horizon", fontsize=12)
    ax.set_xlim(10, 50)
    ax.set_ylim(0, 105)
    ax.set_xticks([10, 20, 30, 40, 50])
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    Path(args.plot).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.plot, dpi=150)
    print(f"Plot saved → {args.plot}")
    plt.show()


if __name__ == "__main__":
    main()
