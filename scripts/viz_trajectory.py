#!/usr/bin/env python3
"""
viz_trajectory.py — Run VideoSAUR on a full demo trajectory and save a GIF.

Usage:
    python scripts/viz_trajectory.py \
        --checkpoint checkpoints/videosaur_libero/step_0100000.pt \
        --cfg configs/train/videosaur_libero.yaml \
        --hdf5 /path/to/libero_100/task_demo.hdf5 \
        --demo demo_0 \
        --out outputs/traj_viz.gif

    # Auto-pick a random demo from the dataset:
    python scripts/viz_trajectory.py \
        --checkpoint checkpoints/videosaur_libero/step_0100000.pt \
        --cfg configs/train/videosaur_libero.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import imageio
import cv2
from omegaconf import OmegaConf

from src.models.videosaur_world_model import VideoSAURWorldModel
from src.utils.videosaur_visualizer import VideoSAURVisualizer


def load_trajectory(hdf5_path: str, demo_key: str, image_size: int,
                    camera: str = "agentview", max_T: int = 500) -> torch.Tensor:
    """Load full trajectory frames. Returns (T, 3, H, W) float [0,1]."""
    cam_keys = {
        "agentview": ["agentview_rgb", "agentview_image"],
        "hand":      ["eye_in_hand_rgb", "robot0_eye_in_hand_image"],
    }
    candidates = cam_keys.get(camera, [camera])
    with h5py.File(hdf5_path, "r") as f:
        obs = f["data"][demo_key]["obs"]
        cam_key = next((c for c in candidates if c in obs), None)
        if cam_key is None:
            raise KeyError(f"No camera key for '{camera}'. Available: {list(obs.keys())}")
        T = min(obs[cam_key].shape[0], max_T)
        raw = obs[cam_key][:T]  # (T, H, W, 3) uint8

    raw = raw[:, ::-1].copy()  # flip vertical (OpenGL convention)
    frames = torch.from_numpy(raw.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    H, W = frames.shape[-2:]
    if H != image_size or W != image_size:
        frames = F.interpolate(frames, size=(image_size, image_size),
                               mode="bilinear", align_corners=False)
    return frames  # (T, 3, H, W)


def run_trajectory(model: VideoSAURWorldModel, frames: torch.Tensor,
                   device: str, chunk_size: int = 20):
    """Run model recurrently over full trajectory. Returns (T, N, P) attn."""
    T = frames.shape[0]
    all_attn = []
    prev_slots = None

    for start in range(0, T, chunk_size):
        chunk = frames[start: start + chunk_size].unsqueeze(0).to(device)  # (1, t, 3, H, W)
        slots, attn, _ = model.encode_recurrent(chunk, prev_slots)
        prev_slots = slots[:, -1].detach()
        all_attn.append(attn.squeeze(0).cpu())  # (t, N, P)

    return torch.cat(all_attn, dim=0)  # (T, N, P)


def save_trajectory_gif(frames: torch.Tensor, attn: torch.Tensor,
                        out_path: str, viz: VideoSAURVisualizer,
                        fps: int = 10):
    """Save full trajectory as GIF with slot overlay."""
    frames_np = frames.permute(0, 2, 3, 1).numpy()  # (T, H, W, 3)
    attn_np   = attn.numpy()                          # (T, N, P)
    T, H, W, _ = frames_np.shape
    N = attn_np.shape[1]

    gif_frames = []
    prev_attn = None
    for t in range(T):
        a = attn_np[t]  # (N, P)
        # Hungarian match to previous frame for color consistency
        if prev_attn is not None:
            from scipy.optimize import linear_sum_assignment
            cost = -(prev_attn @ a.T)
            _, col = linear_sum_assignment(cost)
            a = a[col]
        prev_attn = a

        # Segmentation overlay
        attn_2d = a.reshape(N, viz.patch_h, viz.patch_w)
        upsampled = np.stack([
            cv2.resize(attn_2d[n], (W, H), interpolation=cv2.INTER_LINEAR)
            for n in range(N)
        ])
        seg = upsampled.argmax(axis=0)  # (H, W)
        color_map = viz.slot_colors[seg]  # (H, W, 3)
        overlay = np.clip(0.45 * frames_np[t] + 0.55 * color_map, 0, 1)

        # Side-by-side: original | segmentation
        side = np.concatenate([frames_np[t], overlay], axis=1)  # (H, 2W, 3)
        gif_frames.append((side * 255).astype(np.uint8))

    imageio.mimsave(out_path, gif_frames, fps=fps, loop=0)
    print(f"Saved → {out_path}  ({T} frames, {fps} fps)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/videosaur_libero/step_0100000.pt")
    p.add_argument("--cfg", default="configs/train/videosaur_libero.yaml")
    p.add_argument("--hdf5", default=None, help="Path to HDF5 demo file")
    p.add_argument("--demo", default="demo_0", help="Demo key inside HDF5")
    p.add_argument("--camera", default="agentview")
    p.add_argument("--max_T", type=int, default=500)
    p.add_argument("--chunk_size", type=int, default=20)
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--out", default=None, help="Output GIF path")
    args = p.parse_args()

    cfg = OmegaConf.load(args.cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    image_size = cfg.data.image_size

    # ── Load model ──
    print(f"Loading checkpoint: {args.checkpoint}")
    model = VideoSAURWorldModel.from_config(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    if missing:
        print(f"  [ckpt] Missing keys (new params, randomly init'd): {missing}")
    if unexpected:
        print(f"  [ckpt] Unexpected keys (ignored): {unexpected}")
    model.eval()
    print(f"Model loaded ({model.trainable_parameter_count():,} trainable params)")

    # ── Find demo if not specified ──
    if args.hdf5 is None:
        from src.data.libero100_dataset import find_libero100_demos
        import os
        libero_root = cfg.data.libero_root or os.environ.get("LIBERO_DATASETS_DIR")
        demo_files = find_libero100_demos(libero_root)
        # Pick first file
        args.hdf5 = str(demo_files[0])
        print(f"Auto-selected: {args.hdf5}  demo={args.demo}")

    # ── Load trajectory ──
    print(f"Loading trajectory: {args.hdf5} / {args.demo}")
    frames = load_trajectory(args.hdf5, args.demo, image_size,
                             camera=args.camera, max_T=args.max_T)
    print(f"Trajectory: {frames.shape[0]} frames at {image_size}px")

    # ── Run model ──
    print("Running model...")
    with torch.no_grad():
        attn = run_trajectory(model, frames, device, chunk_size=args.chunk_size)
    print(f"Attention shape: {attn.shape}")  # (T, N, P)

    # ── Visualize ──
    patch_h = patch_w = image_size // VideoSAURWorldModel.PATCH_SIZE
    out_dir = Path("outputs/traj_viz")
    out_dir.mkdir(parents=True, exist_ok=True)
    viz = VideoSAURVisualizer(
        run_dir=out_dir,
        num_slots=cfg.model.num_slots,
        patch_h=patch_h,
        patch_w=patch_w,
        image_size=image_size,
    )

    stem = Path(args.hdf5).stem
    out_path = args.out or str(out_dir / f"{stem}_{args.demo}.gif")
    save_trajectory_gif(frames, attn, out_path, viz, fps=args.fps)

    # Also save slot masks for a few frames spread across the trajectory
    T = frames.shape[0]
    for t_idx in np.linspace(0, T - 1, 6, dtype=int):
        viz.save_slot_masks(
            frames[t_idx].unsqueeze(0).expand(6, -1, -1, -1),  # fake T=6
            attn[t_idx].unsqueeze(0).expand(6, -1, -1),
            step=t_idx, tag=f"{stem}_{args.demo}",
        )


if __name__ == "__main__":
    main()
