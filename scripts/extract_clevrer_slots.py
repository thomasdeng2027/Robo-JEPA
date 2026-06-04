#!/usr/bin/env python3
"""
extract_clevrer_slots.py — Extract VideoSAUR slot embeddings from all CLEVRER videos.

Runs the VideoSAUR slot encoder on every video in train/val/test and saves a pickle:
    {
      "train": {video_fn: ndarray(T, N, C)},
      "val":   {video_fn: ndarray(T, N, C)},
      "test":  {video_fn: ndarray(T, N, C)},
    }

where T = number of frames in the video (≈128 for CLEVRER at 5fps decimated).

Usage:
    python scripts/extract_clevrer_slots.py \
        --clevrer    data/clevrer \
        --checkpoint checkpoints/videosaur_clevrer/ckpt.pt \
        --output     clevrer_slots.pkl \
        --frames     data/clevrer_frames   # optional pre-extracted JPEG frames

Directory layouts accepted:
    data/clevrer/
        video_train/      (mp4 files: video_00001.mp4 … video_10000.mp4)
        video_validation/ (mp4 files: video_10001.mp4 … video_15000.mp4)

    # Test videos (if downloaded):
    data/clevrer/video_test/

CLEVRER download:
    wget http://data.csail.mit.edu/clevrer/videos/train/video_train.zip
    wget http://data.csail.mit.edu/clevrer/videos/validation/video_validation.zip
    unzip video_train.zip -d data/clevrer/
    unzip video_validation.zip -d data/clevrer/
"""

from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

_REPO_ROOT = str(Path(__file__).parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.models.slot_encoder_interface import VideoSAURSlotEncoder, build_slot_encoder


# ── Video loading ─────────────────────────────────────────────────────────────

def load_video_frames(
    video_path: Path,
    frames_dir: Path | None,
    image_size: int = 224,
) -> np.ndarray | None:
    """
    Load all frames from a CLEVRER video.

    Returns:
        ndarray of shape (T, H, W, 3) uint8 RGB, or None if loading fails.
    """
    stem = video_path.stem

    # Fast path: pre-extracted JPEG frames
    if frames_dir is not None:
        for cand in [frames_dir / stem,
                     frames_dir / "video_train" / stem,
                     frames_dir / "video_validation" / stem,
                     frames_dir / "video_test" / stem]:
            if cand.exists():
                jpegs = sorted(cand.glob("frame_*.jpg"))
                if jpegs:
                    frames = []
                    for p in jpegs:
                        img = cv2.imread(str(p))
                        if img is not None:
                            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                    return np.stack(frames) if frames else None
    # Slow path: decode mp4
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ret, frm = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frm, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames) if frames else None


def preprocess_frames(
    frames: np.ndarray,
    image_size: int = 224,
) -> torch.Tensor:
    """
    (T, H, W, 3) uint8 → (1, T, 3, H, W) float32 ImageNet-normalized.
    """
    import torch.nn.functional as F

    t = torch.from_numpy(frames.astype(np.float32) / 255.0)  # (T, H, W, 3)
    t = t.permute(0, 3, 1, 2)                                   # (T, 3, H, W)

    if t.shape[-2] != image_size or t.shape[-1] != image_size:
        t = F.interpolate(t, size=(image_size, image_size),
                          mode="bicubic", align_corners=False)
        t = t.clamp(0.0, 1.0)

    mean = t.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std  = t.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    t = (t - mean) / std
    return t.unsqueeze(0)  # (1, T, 3, H, W)


# ── Per-video slot extraction ─────────────────────────────────────────────────

@torch.no_grad()
def extract_slots(
    model:      VideoSAURSlotEncoder,
    video_path: Path,
    frames_dir: Path | None,
    device:     str,
    image_size: int,
    chunk_size: int = 16,
) -> np.ndarray | None:
    """
    Extract slot embeddings for a single video.

    Args:
        model:      frozen VideoSAURSlotEncoder
        video_path: path to mp4
        frames_dir: root of pre-extracted JPEG frames (optional)
        device:     torch device string
        image_size: resize target
        chunk_size: process this many frames at a time to avoid OOM

    Returns:
        ndarray of shape (T, N, C) float32, or None on error
    """
    raw = load_video_frames(video_path, frames_dir, image_size)
    if raw is None:
        return None

    T = raw.shape[0]
    # Process in chunks to avoid OOM for long videos
    slot_chunks = []
    for start in range(0, T, chunk_size):
        end   = min(start + chunk_size, T)
        chunk = preprocess_frames(raw[start:end], image_size).to(device)
        slots = model(chunk)                   # (1, chunk_T, N, D)
        slot_chunks.append(slots[0].cpu().numpy())

    return np.concatenate(slot_chunks, axis=0)  # (T, N, D)


# ── Main ──────────────────────────────────────────────────────────────────────

def discover_split(clevrer_root: Path, split: str, frames_dir: Path | None = None) -> list[Path]:
    """Return list of video paths for a given split.

    When frames_dir is provided, discovers videos from pre-extracted frame
    subdirectories instead of requiring mp4 files (handles chunked layouts like
    video_00000-01000/, video_01000-02000/, etc.).
    """
    split_map = {
        "train": ["video_train"],
        "val":   ["video_validation", "video_val"],
        "test":  ["video_test"],
    }

    # Fast path: discover from pre-extracted frames directory
    if frames_dir is not None:
        for subdir in split_map.get(split, []):
            d = frames_dir / subdir
            if d.exists():
                # Each subdirectory is one video (named video_XXXXX)
                video_dirs = sorted(p for p in d.iterdir() if p.is_dir())
                if video_dirs:
                    # Return synthetic paths whose .stem matches the frame dir name
                    # load_video_frames() uses path.stem to find frames_dir/<split>/<stem>/
                    return [Path(subdir) / vd.name for vd in video_dirs]

    # Standard mp4 layout: video_train/, video_validation/, video_test/
    for subdir in split_map.get(split, []):
        d = clevrer_root / subdir
        if d.exists():
            paths = sorted(d.glob("*.mp4"))
            if paths:
                return paths

    # Chunked mp4 layout: video_00000-01000/*.mp4, video_01000-02000/*.mp4, ...
    split_range = {"train": range(0, 10000), "val": range(10000, 15000), "test": range(15000, 20000)}
    chunk_dirs = sorted(clevrer_root.glob("video_*-*"))
    paths = []
    for chunk_dir in chunk_dirs:
        paths.extend(sorted(chunk_dir.glob("*.mp4")))
    if paths and split in split_range:
        # Filter by video number
        r = split_range[split]
        paths = [p for p in paths
                 if any(p.stem == f"video_{i:05d}" for i in r)
                 or any(p.stem.startswith(f"video_{i:05d}") for i in r)]
    return paths


def main():
    parser = argparse.ArgumentParser(
        description="Extract VideoSAUR slots from all CLEVRER videos")
    parser.add_argument("--clevrer",    required=True,
                        help="CLEVRER root dir (contains video_train/, video_validation/)")
    parser.add_argument("--checkpoint", required=True,
                        help="VideoSAUR checkpoint .pt file")
    parser.add_argument("--output",     default="clevrer_slots.pkl",
                        help="Output pickle path")
    parser.add_argument("--frames",     default=None,
                        help="Pre-extracted JPEG frames root (faster than mp4 decode)")
    parser.add_argument("--config",     default="configs/train/videosaur_clevrer.yaml",
                        help="VideoSAUR model config (for num_slots, slot_dim, etc.)")
    parser.add_argument("--splits",     nargs="+", default=["train", "val"],
                        help="Which splits to process (default: train val)")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--chunk_size", type=int, default=16,
                        help="Frames per forward pass (reduce if OOM)")
    parser.add_argument("--device",     default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load model config
    cfg = OmegaConf.load(args.config)
    enc_cfg = {
        "type":               "videosaur",
        "checkpoint_path":    args.checkpoint,
        "num_slots":          cfg.model.num_slots,
        "slot_dim":           cfg.model.slot_dim,
        "dino_model":         cfg.model.get("dino_model", "facebook/dinov2-small"),
        "n_iters":            cfg.model.get("n_iters", 2),
        "first_step_n_iters": cfg.model.get("first_step_n_iters", 3),
        "predictor_blocks":   cfg.model.get("predictor_blocks", 1),
        "predictor_heads":    cfg.model.get("predictor_heads", 4),
        "allocator_blocks":   cfg.model.get("allocator_blocks", 3),
        "allocator_heads":    cfg.model.get("allocator_heads", 4),
        "renderer_dim":       cfg.model.get("renderer_dim", 1024),
        "image_size":         cfg.model.get("image_size", args.image_size),
    }
    model = build_slot_encoder(enc_cfg).to(device)
    model.eval()

    clevrer_root = Path(args.clevrer)
    frames_dir   = Path(args.frames) if args.frames else None
    image_size   = cfg.model.get("image_size", args.image_size)

    all_slots = {}
    for split in args.splits:
        video_paths = discover_split(clevrer_root, split, frames_dir=frames_dir)
        if not video_paths:
            print(f"[WARNING] No videos found for split={split!r} under {clevrer_root}")
            all_slots[split] = {}
            continue

        print(f"\n[{split}] Processing {len(video_paths)} videos …")
        split_slots: dict[str, np.ndarray] = {}
        t0 = time.time()

        for i, vp in enumerate(video_paths):
            slots = extract_slots(
                model=model,
                video_path=vp,
                frames_dir=frames_dir,
                device=device,
                image_size=image_size,
                chunk_size=args.chunk_size,
            )
            if slots is None:
                print(f"  [{i+1}/{len(video_paths)}] SKIP: {vp.name} (load failed)")
                continue

            split_slots[vp.name] = slots

            if (i + 1) % 100 == 0 or (i + 1) == len(video_paths):
                elapsed = time.time() - t0
                fps     = (i + 1) / max(elapsed, 1e-6)
                print(f"  [{i+1}/{len(video_paths)}]  {fps:.1f} vid/s  "
                      f"last: {vp.name} → {slots.shape}")

        all_slots[split] = split_slots
        print(f"[{split}] Done: {len(split_slots)} videos in {time.time()-t0:.0f}s")

    print(f"\nSaving to {args.output} …")
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(all_slots, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved. Total splits: {list(all_slots.keys())}, "
          f"sizes: { {k: len(v) for k, v in all_slots.items()} }")


if __name__ == "__main__":
    main()
