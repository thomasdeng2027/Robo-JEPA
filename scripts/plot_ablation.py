#!/usr/bin/env python3
"""
plot_ablation.py — Generate three publication-ready figures from ablation evals.

  Fig 1: GT cosine similarity vs training step  (one line per run)
  Fig 2: GT − Zero action gap vs training step  (one line per run)
  Fig 3: GT − Zero action gap vs eval horizon k  (latest checkpoint per run)

Outputs: plots/fig1_gt_sim_vs_step.png
         plots/fig2_gap_vs_step.png
         plots/fig3_gap_vs_horizon.png

Usage:
    python scripts/plot_ablation.py
    python scripts/plot_ablation.py --eval_dir eval_out --out_dir plots --horizons 1,3,5,10
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ── Configuration ──────────────────────────────────────────────────────────────

RUNS = [
    ("OC-JEPA",             "eval_out/ocjepa_ablation"),
    ("v6b (Hungarian MSE)", "eval_out/v6b_r2_ablation"),
    ("v6d (FAC)",           "eval_out/v6d_ablation"),
    ("v6e (Contrastive)",   "eval_out/v6e_ablation"),
    ("v6f (InvDyn)",        "eval_out/v6f_ablation"),
]

# Color + marker per run, in display order
STYLES = [
    dict(color="#555555", marker="o", linestyle="--"),   # OC-JEPA   (gray, dashed baseline)
    dict(color="#4878CF", marker="s", linestyle="-"),    # v6b       (blue)
    dict(color="#D65F5F", marker="^", linestyle="-"),    # v6d       (red)
    dict(color="#2CA02C", marker="D", linestyle="-"),    # v6e       (green)
    dict(color="#FF7F0E", marker="P", linestyle="-"),    # v6f       (orange)
]

GAP_THRESHOLD = 0.01


# ── Data loading ───────────────────────────────────────────────────────────────

def dir_to_step(name: str) -> int:
    m = re.search(r"(\d+)k$", name)
    if m:
        return int(m.group(1)) * 1000
    m = re.search(r"(\d+)$", name)
    if m:
        return int(m.group(1))
    return -1


def load_all_steps(eval_dir: Path) -> list[tuple[int, dict]]:
    """Return sorted list of (step, aggregates) for all available metrics.json."""
    results = []
    for p in sorted(eval_dir.glob("*/metrics.json")):
        step = dir_to_step(p.parent.name)
        if step < 0:
            continue
        with open(p) as f:
            agg = json.load(f)["aggregates"]
        # Only include if ablation modes are present
        if "gt" in agg and "zero" in agg:
            results.append((step, agg))
    return sorted(results, key=lambda x: x[0])


def load_latest(eval_dir: Path) -> tuple[int, dict] | tuple[None, None]:
    steps = load_all_steps(eval_dir)
    if not steps:
        return None, None
    return steps[-1]


def get_metric(agg: dict, mode: str, k: int, metric: str = "sim_model") -> float | None:
    return agg.get(mode, {}).get(f"k{k}/{metric}/mean")


# ── Plotting helpers ───────────────────────────────────────────────────────────

def apply_style(ax, xlabel: str, ylabel: str, title: str):
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.grid(axis="x", linestyle="--", alpha=0.2)
    ax.legend(fontsize=10, framealpha=0.9)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(
        lambda x, _: f"{int(x/1000)}k" if x >= 1000 else str(int(x))
    ))


# ── Figure 1 & 2: metrics vs training step ────────────────────────────────────

def plot_vs_step(eval_root: Path, runs: list, horizons: list[int],
                 out_dir: Path):
    """
    Two-panel figure per horizon: GT sim (top) and GT-Zero gap (bottom).
    Or, if a single primary_k is given, two separate single-panel figures.
    """
    primary_k = horizons[-1]   # use the longest horizon as the headline

    fig1, ax1 = plt.subplots(figsize=(7, 4))
    fig2, ax2 = plt.subplots(figsize=(7, 4))

    for (name, rel), style in zip(runs, STYLES):
        steps_data = load_all_steps(eval_root / rel)
        if not steps_data:
            continue

        xs = [s for s, _ in steps_data]
        gt_sims = [get_metric(agg, "gt",   primary_k) for _, agg in steps_data]
        zero_sims = [get_metric(agg, "zero", primary_k) for _, agg in steps_data]

        # Drop steps where either metric is missing
        valid = [(x, g, z) for x, g, z in zip(xs, gt_sims, zero_sims)
                 if g is not None and z is not None]
        if not valid:
            continue
        xs_v, gt_v, zero_v = zip(*valid)
        gaps = [g - z for g, z in zip(gt_v, zero_v)]

        ax1.plot(xs_v, gt_v,  label=name, markersize=5, **style)
        ax2.plot(xs_v, gaps, label=name, markersize=5, **style)

    # Persistence reference line on fig1 (rough average ~0.97, just visual)
    # omitted — too run-specific

    # Gap = 0 reference on fig2
    ax2.axhline(0, color="black", linewidth=0.8, linestyle=":")
    ax2.axhline(GAP_THRESHOLD, color="gray", linewidth=0.8, linestyle="--",
                alpha=0.6, label=f"gap={GAP_THRESHOLD} threshold")

    apply_style(ax1,
                xlabel="Training step",
                ylabel="Cosine similarity",
                title=f"GT Cosine Similarity vs Step  (k={primary_k})")

    apply_style(ax2,
                xlabel="Training step",
                ylabel="GT − Zero cosine sim",
                title=f"Action Sensitivity (GT−Zero Gap) vs Step  (k={primary_k})")

    fig1.tight_layout()
    fig2.tight_layout()
    p1 = out_dir / "fig1_gt_sim_vs_step.png"
    p2 = out_dir / "fig2_gap_vs_step.png"
    fig1.savefig(p1, dpi=150)
    fig2.savefig(p2, dpi=150)
    plt.close(fig1)
    plt.close(fig2)
    print(f"Saved {p1}")
    print(f"Saved {p2}")


# ── Figure 3: gap vs horizon at latest checkpoint ─────────────────────────────

def plot_vs_horizon(eval_root: Path, runs: list, horizons: list[int],
                    out_dir: Path):
    fig, ax = plt.subplots(figsize=(7, 4))

    for (name, rel), style in zip(runs, STYLES):
        step, agg = load_latest(eval_root / rel)
        if agg is None:
            continue

        gaps = []
        valid_ks = []
        for k in horizons:
            gt   = get_metric(agg, "gt",   k)
            zero = get_metric(agg, "zero", k)
            if gt is not None and zero is not None:
                gaps.append(gt - zero)
                valid_ks.append(k)

        if not valid_ks:
            continue

        step_str = f"{step // 1000}k" if step % 1000 == 0 else str(step)
        ax.plot(valid_ks, gaps, label=f"{name} ({step_str})",
                markersize=6, **style)

    ax.axhline(0, color="black", linewidth=0.8, linestyle=":")
    ax.axhline(GAP_THRESHOLD, color="gray", linewidth=0.8, linestyle="--",
                alpha=0.6, label=f"gap={GAP_THRESHOLD} threshold")

    ax.set_xticks(horizons)
    ax.set_xticklabels([f"k={k}" for k in horizons])
    apply_style(ax,
                xlabel="Eval horizon k",
                ylabel="GT − Zero cosine sim",
                title="Action Sensitivity vs Horizon  (latest checkpoint)")
    # Override x formatter set by apply_style (horizons are not in steps)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(
        lambda x, _: f"k={int(x)}"
    ))

    fig.tight_layout()
    p3 = out_dir / "fig3_gap_vs_horizon.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    print(f"Saved {p3}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_dir",  default=".", help="Root containing *_ablation dirs")
    p.add_argument("--out_dir",   default="plots", help="Output directory for figures")
    p.add_argument("--horizons",  default="1,3,5,10")
    args = p.parse_args()

    eval_root = Path(args.eval_dir)
    out_dir   = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    horizons  = [int(x) for x in args.horizons.split(",")]

    runs = [(name, rel) for name, rel in RUNS]

    plot_vs_step(eval_root, runs, horizons, out_dir)
    plot_vs_horizon(eval_root, runs, horizons, out_dir)


if __name__ == "__main__":
    main()
