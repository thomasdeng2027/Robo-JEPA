"""
clevrer_dataset.py — clip-sampling dataset for CLEVRER videos.

CLEVRER (CLEVer Reasoning about Events and Relations):
  - 20,000 videos total: 10,000 train / 5,000 val / 5,000 test
  - ~5s per video at 25fps (~125 frames)
  - 480×320 resolution, synthetic 3D objects on dark background
  - 2–6 objects per scene (cubes, spheres, cylinders in 8 colors)

Expected directory layout (either works):

  Layout A — flat split dirs (standard download):
    clevrer_root/
      video_train/
        video_00001.mp4
        video_00002.mp4
      video_validation/
        video_10001.mp4

  Layout B — single dir (merged):
    clevrer_root/
      video_00001.mp4
      video_10001.mp4

Download:
    http://clevrer.csail.mit.edu/
    wget http://data.csail.mit.edu/clevrer/videos/train/video_train.zip
    wget http://data.csail.mit.edu/clevrer/videos/validation/video_validation.zip

Usage:
    from src.data.clevrer_dataset import make_clevrer_dataloaders

    train_loader, val_loader = make_clevrer_dataloaders(
        clevrer_root="data/clevrer",
        clip_len=6, frame_stride=3, image_size=224,
        batch_size=16, num_workers=4,
    )
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class CLEVRERClipDataset(Dataset):
    """
    Short-clip dataset sampled from CLEVRER videos.

    Supports two backends:
      - frames_dir: load from pre-extracted JPEG frames (fast, recommended).
                    Run scripts/extract_clevrer_frames.py once to populate.
      - video_paths: decode mp4 on-the-fly with OpenCV (slow, fallback).

    Each video is treated as one trajectory. In random mode (train),
    each __getitem__ samples a fresh random clip start. In fixed mode
    (val), a deterministic sliding-window index covers all videos.

    Args:
        video_paths:  list of mp4 Path objects (used for length scanning and mp4 fallback)
        frames_dir:   root dir containing per-video frame dirs (fast path)
                      e.g. frames_dir/video_train/video_00001/frame_000000.jpg
        clip_len:     number of frames per clip
        frame_stride: step between sampled frames within a clip
        image_size:   resize frames to this square size (only used for mp4 fallback;
                      pre-extracted frames should already be the right size)
        random_clips: True for train (random start), False for val
        seed:         RNG seed for deterministic val sampling
        h_flip_prob:  probability of random horizontal flip (train only)

    Returned sample dict:
        frames:       (clip_len, 3, H, W)  float32 [0, 1]
        video_path:   str
        clip_start:   int
        frame_indices: list[int]
    """

    def __init__(
        self,
        video_paths:  list[Path],
        frames_dir:   Optional[Path] = None,
        clip_len:     int   = 6,
        frame_stride: int   = 3,
        image_size:   int   = 224,
        random_clips: bool  = True,
        seed:         int   = 42,
        h_flip_prob:  float = 0.0,
        cache_frames: bool  = False,   # legacy mp4 path only
    ):
        self.clip_len     = clip_len
        self.frame_stride = frame_stride
        self.image_size   = image_size
        self.random_clips = random_clips
        self.h_flip_prob  = h_flip_prob
        self._rng         = np.random.default_rng(seed)
        self.frames_dir   = Path(frames_dir) if frames_dir else None
        self.cache_frames = cache_frames
        self._frame_cache: dict[str, np.ndarray] = {}

        min_len = (clip_len - 1) * frame_stride + 1

        # Scan video lengths
        self.videos: list[dict] = []
        skipped = 0
        for p in video_paths:
            T = self._video_length(p)
            if T < min_len:
                skipped += 1
                continue
            self.videos.append({"path": str(p), "stem": p.stem, "T": T})

        if skipped:
            print(f"[CLEVRERClipDataset] Skipped {skipped} videos shorter than "
                  f"clip_len={clip_len} × stride={frame_stride}")
        mode_str = "JPEG frames" if self.frames_dir else "mp4 (slow)"
        print(f"[CLEVRERClipDataset] {len(self.videos)} videos loaded ({mode_str})")

        # Fixed val index: one clip per video (random start within each video)
        # Using one sample per video keeps val fast and representative.
        self._fixed_index: list[tuple[int, int]] = []
        if not random_clips:
            rng = np.random.default_rng(seed)
            for vi, v in enumerate(self.videos):
                max_start = v["T"] - min_len
                start = int(rng.integers(0, max_start + 1))
                self._fixed_index.append((vi, start))

    # ── Frame loading ─────────────────────────────────────────────────────────

    def _load_frames_jpeg(self, stem: str, indices: list[int]) -> np.ndarray:
        """Load pre-extracted JPEG frames. Returns (N, H, W, 3) uint8 RGB."""
        # frames_dir may contain the split subdir (video_train/) or be the split dir itself
        # Try: frames_dir/stem/  then  frames_dir/video_train/stem/  etc.
        for candidate in [
            self.frames_dir / stem,
            self.frames_dir / "video_train" / stem,
            self.frames_dir / "video_validation" / stem,
        ]:
            if candidate.exists():
                video_dir = candidate
                break
        else:
            raise FileNotFoundError(f"No extracted frames for {stem} under {self.frames_dir}")

        out = []
        for fi in indices:
            p = video_dir / f"frame_{fi:06d}.jpg"
            img = cv2.imread(str(p))
            if img is None:
                # Clamp to last available frame
                existing = sorted(video_dir.glob("frame_*.jpg"))
                img = cv2.imread(str(existing[-1]))
            out.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        return np.stack(out)

    def _load_frames_mp4(self, path: str, indices: list[int]) -> np.ndarray:
        """Load specific frame indices from an mp4. Returns (N, H, W, 3) uint8 RGB."""
        if self.cache_frames and path in self._frame_cache:
            return self._frame_cache[path][indices]

        cap = cv2.VideoCapture(path)
        sorted_idx = sorted(set(indices))
        idx_set    = {i: None for i in sorted_idx}

        prev_pos = -1
        last_frame = np.zeros((480, 320, 3), np.uint8)
        for fi in sorted_idx:
            if fi != prev_pos + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ret, frame = cap.read()
            if ret:
                last_frame = frame
            idx_set[fi] = cv2.cvtColor(last_frame, cv2.COLOR_BGR2RGB)
            prev_pos = fi
        cap.release()

        if self.cache_frames:
            cap2 = cv2.VideoCapture(path)
            all_f = []
            while True:
                ret, fr = cap2.read()
                if not ret:
                    break
                all_f.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            cap2.release()
            if all_f:
                self._frame_cache[path] = np.stack(all_f)

        return np.stack([idx_set[i] for i in indices])

    @staticmethod
    def _video_length_from_jpeg(video_dir: Path) -> int:
        return len(list(video_dir.glob("frame_*.jpg")))

    @staticmethod
    def _video_length(path: Path) -> int:
        cap = cv2.VideoCapture(str(path))
        T = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return max(T, 0)

    # ── Dataset interface ─────────────────────────────────────────────────────

    def __len__(self) -> int:
        if self.random_clips:
            return len(self.videos)
        return len(self._fixed_index)

    def __getitem__(self, idx: int) -> dict:
        min_len = (self.clip_len - 1) * self.frame_stride + 1

        if self.random_clips:
            v = self.videos[idx]
            max_start = max(0, v["T"] - min_len)
            clip_start = int(self._rng.integers(0, max_start + 1))
        else:
            vi, clip_start = self._fixed_index[idx]
            v = self.videos[vi]

        indices = [clip_start + i * self.frame_stride for i in range(self.clip_len)]

        if self.frames_dir is not None:
            raw = self._load_frames_jpeg(v["stem"], indices)
        else:
            raw = self._load_frames_mp4(v["path"], indices)

        t = torch.from_numpy(raw.astype(np.float32) / 255.0)  # (T, H, W, 3)
        t = t.permute(0, 3, 1, 2)                               # (T, 3, H, W)

        H, W = t.shape[-2:]
        if H != self.image_size or W != self.image_size:
            t = F.interpolate(t, size=(self.image_size, self.image_size),
                              mode="bicubic", align_corners=False)
            t = t.clamp(0.0, 1.0)

        # ImageNet normalization — DINOv2 was pretrained with these stats.
        # Without this the backbone features are completely off-distribution.
        mean = t.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std  = t.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        t = (t - mean) / std

        # Random horizontal flip (consistent across all frames in the clip)
        if self.random_clips and self.h_flip_prob > 0.0:
            if self._rng.random() < self.h_flip_prob:
                t = t.flip(-1)  # flip W dimension: (T, 3, H, W)

        return {
            "frames":        t,
            "video_path":    v["path"],
            "clip_start":    clip_start,
            "frame_indices": indices,
        }

    def summary(self) -> str:
        mode = "random" if self.random_clips else f"fixed ({len(self._fixed_index)} clips)"
        backend = "JPEG" if self.frames_dir else "mp4"
        return (f"CLEVRERClipDataset: {len(self.videos)} videos | "
                f"clip_len={self.clip_len} | stride={self.frame_stride} | "
                f"mode={mode} | backend={backend}")


# ── Discovery ─────────────────────────────────────────────────────────────────

def find_clevrer_videos(clevrer_root: str) -> tuple[list[Path], list[Path]]:
    """
    Discover CLEVRER train and val mp4 files.

    Returns (train_paths, val_paths). Handles both the standard
    video_train/ + video_validation/ layout and a flat merged layout.
    """
    root = Path(clevrer_root)

    train_dir = root / "video_train"
    val_dir   = root / "video_validation"

    if train_dir.exists() and val_dir.exists():
        train_paths = sorted(train_dir.glob("*.mp4"))
        val_paths   = sorted(val_dir.glob("*.mp4"))
    else:
        # Flat layout: infer split from video index
        # CLEVRER convention: 00001–10000 = train, 10001–15000 = val
        all_paths = sorted(root.glob("**/*.mp4"))
        train_paths, val_paths = [], []
        for p in all_paths:
            stem = p.stem  # e.g. "video_00001"
            try:
                vid_id = int(stem.split("_")[-1])
            except ValueError:
                continue
            if vid_id <= 10000:
                train_paths.append(p)
            else:
                val_paths.append(p)

    print(f"[clevrer] Found {len(train_paths)} train / {len(val_paths)} val videos")
    return train_paths, val_paths


# ── Factory ───────────────────────────────────────────────────────────────────

def make_clevrer_dataloaders(
    clevrer_root: str,
    clip_len:     int   = 6,
    frame_stride: int   = 3,
    image_size:   int   = 224,
    batch_size:   int   = 16,
    num_workers:  int   = 4,
    seed:         int   = 42,
    h_flip_prob:  float = 0.0,
    frames_root:  Optional[str] = None,   # pre-extracted JPEG frames root (fast)
) -> tuple[DataLoader, DataLoader]:
    """
    Build (train_loader, val_loader) for CLEVRER.

    Args:
        clevrer_root: path containing video_train/ and video_validation/ dirs
        clip_len:     frames per clip
        frame_stride: stride between frames
        image_size:   resize to this square (only used when frames_root is None)
        batch_size:   clips per batch
        num_workers:  DataLoader workers
        seed:         RNG seed
        h_flip_prob:  horizontal flip probability (train only)
        frames_root:  root of pre-extracted JPEG frames (run extract_clevrer_frames.py).
                      If provided, skips mp4 decoding entirely. Much faster.

    Returns:
        (train_loader, val_loader)
    """
    train_paths, val_paths = find_clevrer_videos(clevrer_root)
    frames_dir = Path(frames_root) if frames_root else None

    train_ds = CLEVRERClipDataset(
        train_paths, frames_dir=frames_dir,
        clip_len=clip_len, frame_stride=frame_stride,
        image_size=image_size, random_clips=True, seed=seed,
        h_flip_prob=h_flip_prob,
    )
    val_ds = CLEVRERClipDataset(
        val_paths, frames_dir=frames_dir,
        clip_len=clip_len, frame_stride=frame_stride,
        image_size=image_size, random_clips=False, seed=seed,
        h_flip_prob=0.0,  # no augmentation at val time
    )

    print(train_ds.summary())
    print(val_ds.summary())

    kw = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
        worker_init_fn=_worker_init_fn,
    )
    train_loader = DataLoader(train_ds, shuffle=True,  **kw)
    val_loader   = DataLoader(val_ds,   shuffle=False, **kw)
    return train_loader, val_loader


def _worker_init_fn(worker_id: int):
    seed = (torch.initial_seed() + worker_id) % (2 ** 32)
    np.random.seed(seed)
