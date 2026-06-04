#!/usr/bin/env python3
"""
viz_trajectory.py — Run VideoSAUR on a full demo trajectory and save a GIF.

Usage (LIBERO):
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

Usage (CLEVRER):
    python scripts/viz_trajectory.py \
        --checkpoint checkpoints/videosaurv2_clevrer/step_0100000.pt \
        --cfg configs/train/videosaur_clevrer.yaml \
        --clevrer data/clevrer \
        --frames  data/clevrer_frames \
        --n_trajs 100 \
        --split   train \
        --out     outputs/clevrer_viz/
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
                    camera: str = "agentview", max_T: int = 500):
    """Load full trajectory frames.

    Returns:
        frames_display: (T, 3, H, W) float [0,1]  — for visualization
        frames_model:   (T, 3, H, W) float, ImageNet-normalized — for model input
    """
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
    frames_display = torch.from_numpy(raw.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    H, W = frames_display.shape[-2:]
    if H != image_size or W != image_size:
        frames_display = F.interpolate(frames_display, size=(image_size, image_size),
                                       mode="bilinear", align_corners=False)
    # ImageNet normalization for model input only
    mean = frames_display.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std  = frames_display.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    frames_model = (frames_display - mean) / std
    return frames_display, frames_model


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


def load_clevrer_frames(
    video_dir: Path,
    image_size: int,
):
    """Load all frames from a pre-extracted CLEVRER frame directory.

    Returns:
        frames_display: (T, 3, H, W) float [0,1]
        frames_model:   (T, 3, H, W) float, ImageNet-normalized
    """
    jpegs = sorted(video_dir.glob("frame_*.jpg"))
    if not jpegs:
        raise FileNotFoundError(f"No frame_*.jpg found in {video_dir}")

    raw_frames = []
    for p in jpegs:
        img = cv2.imread(str(p))
        if img is not None:
            raw_frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    if not raw_frames:
        raise ValueError(f"All frames failed to load in {video_dir}")

    raw = np.stack(raw_frames)  # (T, H, W, 3) uint8
    frames_display = torch.from_numpy(raw.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    H, W = frames_display.shape[-2:]
    if H != image_size or W != image_size:
        frames_display = F.interpolate(frames_display, size=(image_size, image_size),
                                       mode="bilinear", align_corners=False)

    mean = frames_display.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std  = frames_display.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    frames_model = (frames_display - mean) / std
    return frames_display, frames_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/videosaur_libero/step_0100000.pt")
    p.add_argument("--cfg", default="configs/train/videosaur_libero.yaml")
    # LIBERO args
    p.add_argument("--hdf5", default=None, help="Path to HDF5 demo file")
    p.add_argument("--demo", default="demo_0", help="Demo key inside HDF5")
    p.add_argument("--camera", default="agentview")
    p.add_argument("--max_T", type=int, default=500)
    # CLEVRER args
    p.add_argument("--clevrer", default=None,
                   help="CLEVRER root dir (mp4 layout). Used for video name discovery.")
    p.add_argument("--frames", default=None,
                   help="Pre-extracted CLEVRER frames root (data/clevrer_frames)")
    p.add_argument("--split", default="train", choices=["train", "val", "test"],
                   help="CLEVRER split to visualize (default: train)")
    # Shared args
    p.add_argument("--chunk_size", type=int, default=20)
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--out", default=None, help="Output GIF path (single demo) or output directory (--n_trajs mode)")
    p.add_argument("--n_trajs", type=int, default=None,
                   help="Roll out this many trajectories.")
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

    patch_h = patch_w = image_size // VideoSAURWorldModel.PATCH_SIZE
    out_dir = Path(args.out) if args.out else Path("outputs/clevrer_viz" if args.clevrer or args.frames else "outputs/traj_viz")
    out_dir.mkdir(parents=True, exist_ok=True)
    viz = VideoSAURVisualizer(
        run_dir=out_dir,
        num_slots=cfg.model.num_slots,
        patch_h=patch_h,
        patch_w=patch_w,
        image_size=image_size,
    )

    # ── CLEVRER mode ──
    if args.clevrer or args.frames:
        split_subdir = {"train": "video_train", "val": "video_validation", "test": "video_test"}[args.split]
        frames_split_dir = Path(args.frames) / split_subdir if args.frames else None

        if frames_split_dir and frames_split_dir.exists():
            video_dirs = sorted(p for p in frames_split_dir.iterdir() if p.is_dir())
        else:
            raise ValueError(f"Cannot find CLEVRER frames at {frames_split_dir}")

        n = args.n_trajs or len(video_dirs)
        todo_clevrer = video_dirs[:n]
        print(f"CLEVRER mode: {len(todo_clevrer)} videos from {frames_split_dir}")

        for i, vdir in enumerate(todo_clevrer):
            out_path = str(out_dir / f"{vdir.name}.gif")
            if Path(out_path).exists():
                print(f"[{i+1}/{len(todo_clevrer)}] Skipping (exists): {out_path}")
                continue

            print(f"[{i+1}/{len(todo_clevrer)}] {vdir.name}")
            try:
                frames_display, frames_model = load_clevrer_frames(vdir, image_size)
                print(f"  {frames_display.shape[0]} frames")

                with torch.no_grad():
                    attn = run_trajectory(model, frames_model, device, chunk_size=args.chunk_size)

                save_trajectory_gif(frames_display, attn, out_path, viz, fps=args.fps)
            except Exception as e:
                print(f"  [WARN] Failed: {e}")
        return

    # ── LIBERO mode ──
    if args.n_trajs is not None:
        from src.data.libero100_dataset import find_libero100_demos
        import os
        libero_root = cfg.data.libero_root or os.environ.get("LIBERO_DATASETS_DIR")
        demo_files = find_libero100_demos(libero_root)
        todo = [(str(f), "demo_0") for f in demo_files[:args.n_trajs]]
        print(f"Rolling out {len(todo)} trajectories → {out_dir}/")
    else:
        if args.hdf5 is None:
            from src.data.libero100_dataset import find_libero100_demos
            import os
            libero_root = cfg.data.libero_root or os.environ.get("LIBERO_DATASETS_DIR")
            demo_files = find_libero100_demos(libero_root)
            args.hdf5 = str(demo_files[0])
            print(f"Auto-selected: {args.hdf5}  demo={args.demo}")
        todo = [(args.hdf5, args.demo)]

    # ── Process each LIBERO trajectory ──
    for i, (hdf5_path, demo_key) in enumerate(todo):
        stem = Path(hdf5_path).stem
        out_path = str(out_dir / f"{stem}_{demo_key}.gif") if args.n_trajs is not None \
                   else (args.out or str(out_dir / f"{stem}_{demo_key}.gif"))

        # Skip if already done
        if Path(out_path).exists():
            print(f"[{i+1}/{len(todo)}] Skipping (exists): {out_path}")
            continue

        print(f"[{i+1}/{len(todo)}] {stem} / {demo_key}")
        try:
            frames_display, frames_model = load_trajectory(
                hdf5_path, demo_key, image_size,
                camera=args.camera, max_T=args.max_T,
            )
            print(f"  {frames_display.shape[0]} frames")

            with torch.no_grad():
                attn = run_trajectory(model, frames_model, device, chunk_size=args.chunk_size)

            save_trajectory_gif(frames_display, attn, out_path, viz, fps=args.fps)
        except Exception as e:
            print(f"  [WARN] Failed: {e}")


if __name__ == "__main__":
    main()
