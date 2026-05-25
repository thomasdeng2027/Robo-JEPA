#!/usr/bin/env python3
"""
verify_slot_encoder.py — verify DINOv2SlotEncoder on a real LIBERO-100 demo clip.

Produces a two-row grid PNG:
  Row 0: original frames
  Row 1: smooth segmentation mask (VideoSAUR-style — bilinear upsample then argmax)
  Rows 2+: per-slot attention overlaid on frame in each slot's color

Usage:
    python scripts/verify_slot_encoder.py
    python scripts/verify_slot_encoder.py --demo path/to/task_demo.hdf5
    python scripts/verify_slot_encoder.py --num_frames 12 --start_frame 20
    python scripts/verify_slot_encoder.py --out viz/slot_attn.png
"""

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

REPO_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(REPO_ROOT))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--demo",        type=str, default=None)
    p.add_argument("--demo_key",    type=str, default="demo_0")
    p.add_argument("--num_frames",  type=int, default=8)
    p.add_argument("--start_frame", type=int, default=0)
    p.add_argument("--num_slots",   type=int, default=7)
    p.add_argument("--slot_dim",    type=int, default=128)
    p.add_argument("--image_size",  type=int, default=224)
    p.add_argument("--dino_model",  type=str, default="facebook/dinov2-small")
    p.add_argument("--camera",      type=str, default="agentview",
                   choices=["agentview", "hand"])
    p.add_argument("--alpha",       type=float, default=0.6,
                   help="Mask opacity (0=transparent, 1=opaque)")
    p.add_argument("--out",         type=str, default="viz/slot_attn_temporal.png")
    p.add_argument("--device",      type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


# ── Data loading ──────────────────────────────────────────────────────────────

def load_frames(demo_file: Path, demo_key: str, camera: str,
                start: int, n: int, image_size: int) -> torch.Tensor:
    """Returns (T, 3, H, W) float32 [0,1], flipped right-side up."""
    import h5py

    cam_candidates = {
        "agentview": ["agentview_rgb", "agentview_image"],
        "hand":      ["eye_in_hand_rgb", "robot0_eye_in_hand_image"],
    }
    with h5py.File(demo_file, "r") as f:
        obs = f["data"][demo_key]["obs"]
        cam_key = next(
            (c for c in cam_candidates.get(camera, [camera]) if c in obs), None
        )
        if cam_key is None:
            raise KeyError(f"No camera key for '{camera}'. Available: {list(obs.keys())}")
        end = min(start + n, obs[cam_key].shape[0])
        raw = obs[cam_key][start:end]  # (T, H, W, 3) uint8

    # LIBERO stores OpenGL bottom-up — flip vertically
    raw = raw[:, ::-1].copy()
    t = torch.from_numpy(raw.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    if t.shape[-2:] != (image_size, image_size):
        t = F.interpolate(t, size=(image_size, image_size),
                          mode="bilinear", align_corners=False)
    return t


# ── Visualization helpers ─────────────────────────────────────────────────────

def smooth_seg_mask(attn_grid: np.ndarray, H: int, W: int) -> np.ndarray:
    """
    VideoSAUR approach: bilinear upsample each slot's soft attention to (H, W),
    THEN take argmax. This gives smooth boundaries instead of blocky 16x16 cells.

    attn_grid: (N, H_p, W_p) — raw slot attention weights
    Returns:   (H, W) int — pixel-level slot assignment
    """
    N = attn_grid.shape[0]
    upsampled = np.stack([
        cv2.resize(attn_grid[n], (W, H), interpolation=cv2.INTER_LINEAR)
        for n in range(N)
    ])  # (N, H, W)
    return upsampled.argmax(axis=0)  # (H, W)


def overlay_seg(frame: np.ndarray, seg: np.ndarray,
                colors: np.ndarray, alpha: float) -> np.ndarray:
    """
    frame:  (H, W, 3) float [0,1]
    seg:    (H, W) int — slot index per pixel
    colors: (N, 3) float [0,1]
    """
    color_map = colors[seg]              # (H, W, 3)
    return np.clip((1 - alpha) * frame + alpha * color_map, 0, 1)


def slot_attention_overlay(frame: np.ndarray, attn: np.ndarray,
                           color: np.ndarray, H: int, W: int,
                           alpha: float = 0.75) -> np.ndarray:
    """
    Single-slot soft attention overlaid on frame in that slot's color.
    attn: (H_p, W_p) — upsampled with bilinear before blending
    """
    a = cv2.resize(attn, (W, H), interpolation=cv2.INTER_LINEAR)
    a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    # White-to-color gradient: low attn → dark frame, high attn → solid color
    colored = a[..., None] * color[None, None, :]
    return np.clip((1 - alpha) * frame + alpha * colored, 0, 1)


def cosine_sim_over_time(slots: torch.Tensor) -> np.ndarray:
    """slots: (T, N, D) → (T-1, N) consecutive cosine similarities."""
    sims = [
        F.cosine_similarity(slots[t], slots[t + 1], dim=-1).numpy()
        for t in range(len(slots) - 1)
    ]
    return np.stack(sims) if sims else np.zeros((0, slots.shape[1]))


def hungarian_match_slots(slots: torch.Tensor, attn_grid: np.ndarray):
    """
    Greedily re-order slots at each timestep to maximize cosine similarity
    with the previous frame's slots. This keeps colors temporally consistent
    in the visualization (doesn't change the underlying slot vectors, only
    their display order).

    slots:     (T, N, D)
    attn_grid: (T, N, H_p, W_p)

    Returns:
        slots_matched:     (T, N, D)   — reordered
        attn_grid_matched: (T, N, H_p, W_p) — reordered to match
    """
    from scipy.optimize import linear_sum_assignment

    T, N, D = slots.shape
    slots_np = F.normalize(slots, dim=-1).numpy()  # (T, N, D)

    order = list(range(N))  # identity for t=0
    slots_out = [slots[0]]
    attn_out  = [attn_grid[0]]

    for t in range(1, T):
        # Cost matrix: negative cosine sim between prev (after reorder) and current
        prev = slots_np[t - 1][order]   # (N, D) — already matched prev order
        curr = slots_np[t]               # (N, D)
        cost = -prev @ curr.T            # (N, N)
        row_ind, col_ind = linear_sum_assignment(cost)
        # col_ind[i] = which current slot maps to prev slot i
        new_order = [col_ind[i] for i in range(N)]
        order = new_order
        slots_out.append(slots[t][order])
        attn_out.append(attn_grid[t][order])

    return torch.stack(slots_out), np.stack(attn_out)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # Demo file
    if args.demo:
        demo_file = Path(args.demo)
    else:
        from src.data.libero100_dataset import find_libero100_demos
        demo_file = find_libero100_demos()[0]
        print(f"Auto-selected: {demo_file.name}")

    print(f"Demo:   {demo_file.name}")
    print(f"Camera: {args.camera}  |  frames {args.start_frame}–{args.start_frame + args.num_frames - 1}")

    # Load
    frames = load_frames(demo_file, args.demo_key, args.camera,
                         args.start_frame, args.num_frames, args.image_size)
    T, _, H, W = frames.shape
    frames_np = frames.permute(0, 2, 3, 1).numpy()  # (T, H, W, 3)
    print(f"Frames: {tuple(frames.shape)}")

    # Encoder
    print(f"Loading {args.dino_model} + SlotAttention ...")
    from src.models.slot_encoder_interface import DINOv2SlotEncoder
    encoder = DINOv2SlotEncoder(
        num_slots=args.num_slots, slot_dim=args.slot_dim,
        dino_model=args.dino_model, n_iters=3, freeze_dino=True,
        image_size=args.image_size,
    ).to(args.device).eval()

    # Forward
    with torch.no_grad():
        slots, attn = encoder.forward_with_attn(
            frames.unsqueeze(0).to(args.device)
        )
    slots = slots.squeeze(0).cpu()  # (T, N, D)
    attn  = attn.squeeze(0).cpu()   # (T, N, P)
    N = args.num_slots

    # Infer patch grid size
    P = attn.shape[-1]
    H_p = W_p = int(math.isqrt(P))
    assert H_p * W_p == P, f"Non-square patch grid: P={P}"
    attn_grid = attn.reshape(T, N, H_p, W_p).numpy()  # (T, N, H_p, W_p)

    print(f"Slots: {tuple(slots.shape)}  |  Patch grid: {H_p}×{W_p}")

    # Hungarian-match slots across time so colors stay consistent per object
    slots, attn_grid = hungarian_match_slots(slots, attn_grid)

    # Temporal cosine similarity (after matching, so sim reflects same-identity slots)
    sims = cosine_sim_over_time(slots)  # (T-1, N)
    print("\nSlot cosine similarity (consecutive frames):")
    print(f"  {'':6}  {'mean':>6}  {'min':>6}  {'max':>6}")
    for n in range(N):
        row = sims[:, n] if len(sims) else np.array([float("nan")])
        print(f"  slot {n}   {row.mean():.3f}   {row.min():.3f}   {row.max():.3f}")
    print(f"  overall  {sims.mean():.3f}")

    # Colors — seaborn "deep" like VideoSAUR's overlay_inputs_with_masks
    palette = sns.color_palette("deep", N)
    slot_colors = np.array(palette)  # (N, 3) float [0,1]

    # ── Figure layout ─────────────────────────────────────────────────────────
    # Row 0: original frames
    # Row 1: smooth segmentation mask (paper style)
    # Rows 2..N+1: per-slot attention
    n_rows = 2 + N
    fig, axes = plt.subplots(n_rows, T,
                             figsize=(T * 2.2, n_rows * 2.2),
                             squeeze=False)
    fig.patch.set_facecolor("#1a1a1a")
    title = (f"{demo_file.stem[:60]}\n"
             f"{args.camera} | dinov2-small | {N} slots | "
             f"t={args.start_frame}–{args.start_frame + T - 1}")
    fig.suptitle(title, fontsize=7, color="white", y=1.01)

    def clean_ax(ax, border_color=None, lw=1.5):
        ax.set_xticks([]); ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(border_color is not None)
            if border_color is not None:
                spine.set_edgecolor(border_color)
                spine.set_linewidth(lw)

    # Row 0 — original frames
    for t in range(T):
        axes[0][t].imshow(frames_np[t])
        axes[0][t].set_title(f"t={args.start_frame + t}", fontsize=6, color="white", pad=2)
        clean_ax(axes[0][t])
    axes[0][0].set_ylabel("frame", fontsize=7, color="white", rotation=0,
                           labelpad=38, va="center")

    # Row 1 — smooth segmentation mask
    for t in range(T):
        seg = smooth_seg_mask(attn_grid[t], H, W)
        overlay = overlay_seg(frames_np[t], seg, slot_colors, alpha=args.alpha)
        axes[1][t].imshow(overlay)
        clean_ax(axes[1][t])
    axes[1][0].set_ylabel("seg mask", fontsize=7, color="white", rotation=0,
                           labelpad=38, va="center")
    # Legend on the last column of row 1
    patches = [mpatches.Patch(color=slot_colors[n], label=f"slot {n}") for n in range(N)]
    axes[1][T - 1].legend(handles=patches, fontsize=5, loc="upper right",
                           framealpha=0.5, ncol=1, handlelength=0.8,
                           labelcolor="white", facecolor="#333333", edgecolor="none")

    # Rows 2..N+1 — per-slot attention in slot color
    for n in range(N):
        c = slot_colors[n]
        mean_sim = sims[:, n].mean() if len(sims) else float("nan")
        for t in range(T):
            img = slot_attention_overlay(frames_np[t], attn_grid[t, n], c, H, W,
                                         alpha=args.alpha)
            axes[2 + n][t].imshow(img)
            clean_ax(axes[2 + n][t], border_color=c, lw=1.5)
        axes[2 + n][0].set_ylabel(
            f"slot {n}\ncos={mean_sim:.2f}",
            fontsize=6, rotation=0, labelpad=38, va="center",
            color=c,
        )

    # Dark background on all axes
    for row in axes:
        for ax in row:
            ax.set_facecolor("#1a1a1a")

    plt.tight_layout(pad=0.3)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"\nSaved → {out_path}")


if __name__ == "__main__":
    main()
