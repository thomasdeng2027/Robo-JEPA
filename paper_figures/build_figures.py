#!/usr/bin/env python3
"""
build_figures.py  —  Generate all three paper figures for the Experiments section.

Outputs (all in the same directory as this script):
    gap_vs_step.png          Fig 1 — GT-Zero gap vs training step
    gap_vs_horizon.png       Fig 2 — GT-Zero gap vs horizon at latest checkpoint
    qualitative_comparison.png  Fig 3 — Slot prediction rows: RGB / GT / v6b / v6e

Run from the repo root:
    python paper_figures/build_figures.py

Source files consumed:
    Fig 1 & 2: eval_out/{ocjepa,v6b_r2,v6d,v6e,v6f}_ablation/*/metrics.json
    Fig 3 (v6b row):  eval_out/v6b_r2_ablation/step100k/...demo_0.gif   (frame 2)
    Fig 3 (v6e row):  eval_out/v6e_ablation/step40k/...demo_0.gif        (frame 2)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ── Paths ──────────────────────────────────────────────────────────────────────

REPO_ROOT  = Path(__file__).parents[1]
OUT_DIR    = Path(__file__).parent          # paper_figures/
EVAL_ROOT  = REPO_ROOT / "eval_out"

TRAJ_NAME  = (
    "STUDY_SCENE2_pick_up_the_book_and_place_it_in_the_right_compartment"
    "_of_the_caddy_demo__demo_0.gif"
)

GIF_V6B = EVAL_ROOT / "v6b_r2_ablation" / "step100k"  / TRAJ_NAME
GIF_V6E = EVAL_ROOT / "v6e_ablation"    / "step40k"   / TRAJ_NAME
GIF_FRAME_IDX = 2          # 3rd prediction window (0-indexed); mid-trajectory

# ── Run definitions ────────────────────────────────────────────────────────────

RUNS = [
    ("OC-JEPA",             EVAL_ROOT / "ocjepa_ablation"),
    ("v6b (Hungarian MSE)", EVAL_ROOT / "v6b_r2_ablation"),
    ("v6d (FAC)",           EVAL_ROOT / "v6d_ablation"),
    ("v6e (Contrastive)",   EVAL_ROOT / "v6e_ablation"),
    ("v6f (InvDyn)",        EVAL_ROOT / "v6f_ablation"),
]

STYLES = [
    dict(color="#666666", marker="o", linestyle="--", zorder=2),   # OC-JEPA  gray dashed
    dict(color="#4878CF", marker="s", linestyle="-",  zorder=3),   # v6b      blue
    dict(color="#D65F5F", marker="^", linestyle="-",  zorder=3),   # v6d      red
    dict(color="#2CA02C", marker="D", linestyle="-",  zorder=5),   # v6e      green (top)
    dict(color="#FF7F0E", marker="P", linestyle="-",  zorder=3),   # v6f      orange
]

GAP_THRESHOLD = 0.01
HORIZONS      = [1, 3, 5, 10]


# ── Data helpers ───────────────────────────────────────────────────────────────

def dir_to_step(name: str) -> int:
    m = re.search(r"(\d+)k$", name)
    if m:
        return int(m.group(1)) * 1000
    m = re.search(r"(\d+)$", name)
    return int(m.group(1)) if m else -1


def load_all_steps(eval_dir: Path) -> list[tuple[int, dict]]:
    rows = []
    for p in eval_dir.glob("*/metrics.json"):
        step = dir_to_step(p.parent.name)
        if step < 0:
            continue
        agg = json.loads(p.read_text())["aggregates"]
        if "gt" in agg and "zero" in agg:
            rows.append((step, agg))
    return sorted(rows)


def load_latest(eval_dir: Path):
    rows = load_all_steps(eval_dir)
    return rows[-1] if rows else (None, None)


def gap(agg: dict, k: int) -> float | None:
    gt   = agg.get("gt",   {}).get(f"k{k}/sim_model/mean")
    zero = agg.get("zero", {}).get(f"k{k}/sim_model/mean")
    return (gt - zero) if gt is not None and zero is not None else None


# ── Shared style helpers ───────────────────────────────────────────────────────

def polish(ax, xlabel: str, ylabel: str, title: str, xtick_fmt="step"):
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.7)
    ax.grid(axis="x", linestyle="--", alpha=0.15, linewidth=0.7)
    if xtick_fmt == "step":
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(
            lambda x, _: f"{int(x / 1000)}k" if x >= 1000 else str(int(x))
        ))
    ax.legend(fontsize=9, framealpha=0.92, edgecolor="#cccccc")


# ── Figure 1: GT-Zero gap vs training step ────────────────────────────────────

def fig1_gap_vs_step():
    """
    Primary figure. k=10 (longest horizon — clearest action-sensitivity signal).
    All five runs plotted. v6e is the standout.
    """
    fig, ax = plt.subplots(figsize=(6.5, 3.8))

    for (name, eval_dir), style in zip(RUNS, STYLES):
        rows = load_all_steps(eval_dir)
        if not rows:
            continue
        xs   = [s for s, _ in rows]
        gaps = [gap(agg, k=10) for _, agg in rows]
        valid = [(x, g) for x, g in zip(xs, gaps) if g is not None]
        if not valid:
            continue
        xs_v, gaps_v = zip(*valid)
        ax.plot(xs_v, gaps_v, label=name, markersize=5, linewidth=1.6, **style)

    ax.axhline(0,             color="black", linewidth=0.8, linestyle=":")
    ax.axhline(GAP_THRESHOLD, color="#aaaaaa", linewidth=0.8, linestyle="--",
               label=f"sensitivity threshold (Δ={GAP_THRESHOLD})")

    polish(ax,
           xlabel="Training step",
           ylabel="GT − Zero cosine similarity",
           title="Action Sensitivity vs. Training Step  (k = 10)")

    fig.tight_layout()
    out = OUT_DIR / "gap_vs_step.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig1] saved → {out}")


# ── Figure 2: GT-Zero gap vs horizon (latest checkpoint) ──────────────────────

def fig2_gap_vs_horizon():
    """
    Compare methods at their latest available checkpoint across all four horizons.
    Line plot — cleaner than grouped bars for 5 methods × 4 horizons.
    """
    fig, ax = plt.subplots(figsize=(5.5, 3.8))

    for (name, eval_dir), style in zip(RUNS, STYLES):
        step, agg = load_latest(eval_dir)
        if agg is None:
            continue
        gaps_h = [gap(agg, k) for k in HORIZONS]
        valid  = [(k, g) for k, g in zip(HORIZONS, gaps_h) if g is not None]
        if not valid:
            continue
        ks, gs = zip(*valid)
        step_str = f"{step // 1000}k" if step % 1000 == 0 else str(step)
        ax.plot(ks, gs, label=f"{name} ({step_str})",
                markersize=6, linewidth=1.6, **style)

    ax.axhline(0,             color="black", linewidth=0.8, linestyle=":")
    ax.axhline(GAP_THRESHOLD, color="#aaaaaa", linewidth=0.8, linestyle="--",
               label=f"threshold (Δ={GAP_THRESHOLD})")

    ax.set_xticks(HORIZONS)
    ax.set_xticklabels([f"k={k}" for k in HORIZONS], fontsize=10)
    polish(ax,
           xlabel="Prediction horizon k",
           ylabel="GT − Zero cosine similarity",
           title="Action Sensitivity vs. Horizon  (latest checkpoint)",
           xtick_fmt="horizon")

    fig.tight_layout()
    out = OUT_DIR / "gap_vs_horizon.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig2] saved → {out}")


# ── Figure 3: Qualitative comparison ──────────────────────────────────────────
#
# GIF layout (produced by eval_cjepa_predictor.py / make_comparison_gif):
#   Each animation frame = one prediction window.  Layout of a single frame:
#     label_w=90px | T_h=5 history cols | 3px sep | viz_horizon=10 future cols
#   Rows (top to bottom), each 196px tall, separated by 2px gray bands:
#     row 0: RGB frames
#     row 1: GT slot overlay
#     row 2: Predicted slot overlay
#     row 3: Persistence baseline
#
# We extract:
#   - row 0 (RGB)       from v6b GIF  (identical for both; same trajectory/window)
#   - row 1 (GT slots)  from v6b GIF  (identical; same VideoSAUR encoder)
#   - row 2 (pred slots) from v6b GIF  (v6b predictions)
#   - row 2 (pred slots) from v6e GIF  (v6e predictions)
#
# Combined figure has 4 rows with row labels on the left.

ROW_H    = 196    # pixel height of each content row in the GIF
HSEP_H   = 2      # horizontal separator between rows
LABEL_W  = 90     # left label column width

def _row_slice(frame: np.ndarray, row_idx: int) -> np.ndarray:
    """Extract one content row (0-3) from a GIF frame, stripping the label column."""
    y0 = row_idx * (ROW_H + HSEP_H)
    y1 = y0 + ROW_H
    return frame[y0:y1, LABEL_W:, :]       # (196, W-90, 3)


def _add_label(strip: np.ndarray, text: str, font_scale: float = 0.55) -> np.ndarray:
    """Prepend a white label column with rotated text to a row strip."""
    import cv2
    h, w = strip.shape[:2]
    lbl_w = 110
    canvas = np.ones((h, lbl_w, 3), dtype=np.uint8) * 248
    # Rotate text 90° — write to a temp image then rotate
    tmp = np.ones((lbl_w, h, 3), dtype=np.uint8) * 248
    text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
    tx = max(0, (h - text_size[0]) // 2)
    ty = lbl_w // 2 + text_size[1] // 2
    cv2.putText(tmp, text, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (40, 40, 40), 1, cv2.LINE_AA)
    canvas = np.rot90(tmp, k=3)    # rotate CCW → text reads bottom-to-top on left side
    return np.concatenate([canvas, strip], axis=1)


def fig3_qualitative():
    """
    4-row comparison panel for a book pick-and-place trajectory.
    Rows: RGB frames | GT slots | v6b (100k) pred | v6e (40k) pred
    Uses GIF animation frame index GIF_FRAME_IDX from demo_0.
    """
    import cv2

    assert GIF_V6B.exists(), f"Missing: {GIF_V6B}"
    assert GIF_V6E.exists(), f"Missing: {GIF_V6E}"

    frames_v6b = imageio.mimread(str(GIF_V6B))
    frames_v6e = imageio.mimread(str(GIF_V6E))

    f_v6b = np.array(frames_v6b[GIF_FRAME_IDX])   # (790, 3033, 3)
    f_v6e = np.array(frames_v6e[GIF_FRAME_IDX])

    row_rgb  = _row_slice(f_v6b, 0)   # RGB frames      — same for both models
    row_gt   = _row_slice(f_v6b, 1)   # GT slot overlay — same VideoSAUR encoder
    row_v6b  = _row_slice(f_v6b, 2)   # v6b predictions
    row_v6e  = _row_slice(f_v6e, 2)   # v6e predictions

    # Add text labels on the left
    row_rgb  = _add_label(row_rgb,  "RGB frames")
    row_gt   = _add_label(row_gt,   "GT slots")
    row_v6b  = _add_label(row_v6b,  "v6b pred")
    row_v6e  = _add_label(row_v6e,  "v6e pred")

    # Thin separator between rows
    W = row_rgb.shape[1]
    sep = np.full((3, W, 3), 180, dtype=np.uint8)

    panel = np.concatenate([row_rgb, sep, row_gt, sep, row_v6b, sep, row_v6e], axis=0)

    # Annotate history / future boundary
    # Boundary is at x = label_col + T_h * frame_w + 3px_sep  (within the strip)
    # label_col added by _add_label = 110px; original label stripped, so boundary
    # falls at 110 + T_h*196 + 3 = 110 + 5*196 + 3 = 1093
    boundary_x = 110 + 5 * ROW_H + 3
    panel_vis = panel.copy()
    cv2.line(panel_vis, (boundary_x, 0), (boundary_x, panel.shape[0]),
             (200, 50, 50), 2)

    # Annotation text above panel
    header_h = 28
    header = np.full((header_h, W, 3), 255, dtype=np.uint8)
    cv2.putText(header, "context (t-4 ... t)",
                (110 + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.putText(header, "predicted future (t+1 ... t+10)",
                (boundary_x + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 60, 60), 1, cv2.LINE_AA)
    panel_vis = np.concatenate([header, panel_vis], axis=0)

    # Scale down to reasonable DPI for the paper (target ~1400px wide)
    target_w = 1400
    scale = target_w / panel_vis.shape[1]
    new_h  = int(panel_vis.shape[0] * scale)
    panel_small = cv2.resize(panel_vis, (target_w, new_h), interpolation=cv2.INTER_AREA)

    out = OUT_DIR / "qualitative_comparison.png"
    imageio.imwrite(str(out), panel_small)
    print(f"[fig3] saved → {out}  ({panel_small.shape[1]}×{panel_small.shape[0]}px)")


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Output directory: {OUT_DIR}")
    fig1_gap_vs_step()
    fig2_gap_vs_horizon()
    fig3_qualitative()
    print("Done.")
