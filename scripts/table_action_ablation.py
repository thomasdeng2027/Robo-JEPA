#!/usr/bin/env python3
"""
table_action_ablation.py — Compare action ablation results across runs.

For each training step, prints one table with all runs side-by-side showing:
  GT sim, GT-Zero gap (Δ), and Persistence for each eval horizon.

Usage:
    python scripts/table_action_ablation.py
    python scripts/table_action_ablation.py --eval_dir eval_out --horizons 1,3,5,10
    python scripts/table_action_ablation.py --steps 10k,50k,100k
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# ── Configuration ──────────────────────────────────────────────────────────────

# Runs to compare, in display order: (display_label, eval_dir_relative_path)
RUNS = [
    ("OC-JEPA",            "eval_out/ocjepa_ablation"),
    ("v6b (Hungarian MSE)","eval_out/v6b_r2_ablation"),
    ("v6d (FAC)",          "eval_out/v6d_ablation"),
    ("v6e (Contrastive)",  "eval_out/v6e_ablation"),
    ("v6f (InvDyn)",       "eval_out/v6f_ablation"),
]

# Canonical step values and their possible directory name variants.
# Each entry: (display_name, [candidate_dir_names])
STEPS = [
    ("5k",    ["step5k",   "step0005000"]),
    ("10k",   ["step10k",  "step0010000"]),
    ("20k",   ["step20k",  "step0020000"]),
    ("30k",   ["step30k",  "step0030000"]),
    ("45k",   ["step45k",  "step0045000"]),
    ("50k",   ["step50k",  "step0050000"]),
    ("75k",   ["step75k",  "step0075000"]),
    ("100k",  ["step100k", "step0100000"]),
]

GAP_THRESHOLD = 0.01   # flag GT-Zero gap above this

# ── Helpers ────────────────────────────────────────────────────────────────────

def load_metrics(eval_dir: Path, step_candidates: list[str]) -> dict | None:
    """Return aggregates dict for the first matching step dir, or None."""
    for cand in step_candidates:
        p = eval_dir / cand / "metrics.json"
        if p.exists():
            with open(p) as f:
                return json.load(f)["aggregates"]
    return None


def fmt(val: float | None, width: int = 6) -> str:
    if val is None:
        return " " * width + "N/A"
    return f"{val:>{width}.4f}"


def fmt_gap(gap: float | None, width: int = 7) -> str:
    """Format gap with sign; flag positive gaps above threshold."""
    if gap is None:
        return " " * width + "N/A"
    marker = "*" if gap > GAP_THRESHOLD else " "
    return f"{gap:>+{width}.4f}{marker}"


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_dir", default=".",
                   help="Root directory containing the *_ablation subdirs")
    p.add_argument("--horizons", default="1,3,5,10",
                   help="Comma-separated eval horizons to show")
    p.add_argument("--steps", default=None,
                   help="Comma-separated step labels to show (e.g. 10k,50k,100k). "
                        "Default: all available.")
    args = p.parse_args()

    eval_root   = Path(args.eval_dir)
    horizons    = [int(x) for x in args.horizons.split(",")]
    step_filter = set(args.steps.split(",")) if args.steps else None

    # Resolve run eval dirs relative to eval_root
    runs = [(name, eval_root / rel) for name, rel in RUNS]
    steps = [(label, cands) for label, cands in STEPS
             if step_filter is None or label in step_filter]

    # ── Column layout ──────────────────────────────────────────────────────────
    # Per horizon: GT(6) + Δ(8) + Persist(7) = 21 chars + 2 spaces between groups
    COL_W   = 6   # GT / Persist
    GAP_W   = 7   # delta (includes sign + marker)
    GRP_W   = COL_W + 1 + GAP_W + 2 + COL_W  # "GT  Δ       Pers" = 22
    RUN_W   = max(len(name) for name, _ in RUNS) + 2  # left label width

    def hrule(char="-"):
        inner = ("  " + char * GRP_W) * len(horizons)
        return char * RUN_W + inner

    def horizon_header():
        parts = "".join(f"  {'k=' + str(k):^{GRP_W}}" for k in horizons)
        return " " * RUN_W + parts

    def col_header():
        parts = "".join(f"  {'GT':>{COL_W}} {'Δ(GT-0)':>{GAP_W+1}} {'Pers':>{COL_W}}"
                        for _ in horizons)
        return " " * RUN_W + parts

    # ── Per-step tables ────────────────────────────────────────────────────────
    for step_label, step_cands in steps:
        # Load data for all runs at this step
        data = {}
        for run_name, run_dir in runs:
            agg = load_metrics(run_dir, step_cands)
            data[run_name] = agg   # may be None if not available

        # Skip step entirely if no run has data
        if all(v is None for v in data.values()):
            continue

        title = f" Step {step_label} "
        total_w = RUN_W + (2 + GRP_W) * len(horizons)
        print("\n" + "=" * total_w)
        print(f"{title:^{total_w}}")
        print("=" * total_w)
        print(horizon_header())
        print(col_header())
        print(hrule())

        for run_name, _ in runs:
            agg = data[run_name]
            row = f"{run_name:<{RUN_W}}"
            for k in horizons:
                if agg is None:
                    gt_sim  = None
                    zero_sim = None
                    persist  = None
                else:
                    gt_sim   = agg.get("gt",   {}).get(f"k{k}/sim_model/mean")
                    zero_sim = agg.get("zero", {}).get(f"k{k}/sim_model/mean")
                    persist  = agg.get("gt",   {}).get(f"k{k}/sim_baseline/mean")

                gap = (gt_sim - zero_sim) if (gt_sim is not None and zero_sim is not None) else None
                row += f"  {fmt(gt_sim, COL_W)} {fmt_gap(gap, GAP_W)} {fmt(persist, COL_W)}"
            print(row)

        print(hrule("="))
        print(f"  GT = cosine sim (GT actions)  "
              f"Δ = GT minus Zero-action sim  "
              f"* = gap > {GAP_THRESHOLD}  "
              f"Pers = persistence baseline")


if __name__ == "__main__":
    main()
