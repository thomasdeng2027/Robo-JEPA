#!/usr/bin/env python3
"""
table_ablation_latest.py — One-shot comparison table using the latest evaluated
checkpoint for each run.

Usage:
    python scripts/table_ablation_latest.py
    python scripts/table_ablation_latest.py --eval_dir eval_out --horizons 1,3,5,10
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

# ── Configuration ──────────────────────────────────────────────────────────────

RUNS = [
    ("OC-JEPA",             "eval_out/ocjepa_ablation"),
    ("v6b (Hungarian MSE)", "eval_out/v6b_r2_ablation"),
    ("v6d (FAC)",           "eval_out/v6d_ablation"),
    ("v6e (Contrastive)",   "eval_out/v6e_ablation"),
    ("v6f (InvDyn)",        "eval_out/v6f_ablation"),
]

GAP_THRESHOLD = 0.01


# ── Helpers ────────────────────────────────────────────────────────────────────

def dir_to_step(name: str) -> int:
    """Extract numeric step from a directory name like step10k, step0010000."""
    m = re.search(r"(\d+)k$", name)
    if m:
        return int(m.group(1)) * 1000
    m = re.search(r"(\d+)$", name)
    if m:
        return int(m.group(1))
    return -1


def find_latest(eval_dir: Path) -> tuple[int, dict] | tuple[None, None]:
    """Return (step, aggregates) for the highest-step metrics.json found."""
    candidates = []
    for p in eval_dir.glob("*/metrics.json"):
        step = dir_to_step(p.parent.name)
        if step >= 0:
            candidates.append((step, p))
    if not candidates:
        return None, None
    step, path = max(candidates, key=lambda x: x[0])
    with open(path) as f:
        return step, json.load(f)["aggregates"]


def fmt(val: float | None, width: int = 6) -> str:
    if val is None:
        return " " * width + "N/A"
    return f"{val:>{width}.4f}"


def fmt_gap(gap: float | None, width: int = 7) -> str:
    if gap is None:
        return " " * (width + 1) + "N/A"
    marker = "*" if gap > GAP_THRESHOLD else " "
    return f"{gap:>+{width}.4f}{marker}"


def step_label(step: int) -> str:
    if step % 1000 == 0:
        return f"{step // 1000}k"
    return str(step)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_dir", default=".",
                   help="Root directory containing the *_ablation subdirs")
    p.add_argument("--horizons", default="1,3,5,10",
                   help="Comma-separated eval horizons to show")
    args = p.parse_args()

    eval_root = Path(args.eval_dir)
    horizons  = [int(x) for x in args.horizons.split(",")]

    # Load latest checkpoint for each run
    rows = []
    for name, rel in RUNS:
        step, agg = find_latest(eval_root / rel)
        rows.append((name, step, agg))

    # ── Layout ────────────────────────────────────────────────────────────────
    COL_W = 6
    GAP_W = 7
    GRP_W = COL_W + 1 + GAP_W + 2 + COL_W   # GT + Δ + Pers per horizon group
    RUN_W = max(len(name) for name, _, _ in rows) + 2
    STEP_W = 6   # "  45k  "

    total_w = RUN_W + STEP_W + (2 + GRP_W) * len(horizons)

    def hrule(char="-"):
        return char * RUN_W + char * STEP_W + ("  " + char * GRP_W) * len(horizons)

    def horizon_header():
        return (" " * (RUN_W + STEP_W) +
                "".join(f"  {'k=' + str(k):^{GRP_W}}" for k in horizons))

    def col_header():
        return (" " * (RUN_W + STEP_W) +
                "".join(f"  {'GT':>{COL_W}} {'Δ(GT-0)':>{GAP_W+1}} {'Pers':>{COL_W}}"
                        for _ in horizons))

    print("\n" + "=" * total_w)
    print(f"{'  Action Ablation — Latest Checkpoint per Run  ':^{total_w}}")
    print("=" * total_w)
    print(horizon_header())
    print(col_header())
    print(hrule())

    for name, step, agg in rows:
        slabel = step_label(step) if step is not None else "N/A"
        row = f"{name:<{RUN_W}}{slabel:>{STEP_W}}"
        for k in horizons:
            if agg is None:
                gt_sim = zero_sim = persist = None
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
