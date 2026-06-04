"""
pusht_dataset.py — clip-sampling dataset for Push-T videos.

Push-T (stable-worldmodel format):
  - Expert demonstration videos of a robot pushing a T-shaped block
  - ~200 train / ~50 val videos, each ~50 frames at 10fps
  - Stored as numbered MP4 files: 0_pixels.mp4, 1_pixels.mp4, ...
  - Resolution: 96×96 original; resized to image_size for VideoSAUR

Expected directory layout (stable-worldmodel default):

    pusht_root/
        pusht_expert_train/
            videos/
                0_pixels.mp4
                1_pixels.mp4
                ...
        pusht_expert_val/
            videos/
                0_pixels.mp4
                1_pixels.mp4
                ...

Download (from C-JEPA DATASET.md):
    Download pusht_expert_train_video and pusht_expert_val_video from the
    Google Drive link in cjepa/DATASET.md, then extract to pusht_root/.

Usage:
    from src.data.pusht_dataset import make_pusht_dataloaders

    train_loader, val_loader = make_pusht_dataloaders(
        pusht_root="~/.stable_worldmodel",
        clip_len=6, frame_stride=1, image_size=224,
        batch_size=32, num_workers=4,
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


class PushTClipDataset(Dataset):
    """
    Short-clip dataset sampled from Push-T expert videos.

    Mirrors CLEVRERClipDataset structure for compatibility with
    train_videosaur_pusht.py.

    Videos are short (~50 frames at 10fps).  We use frame_stride=1 by default
    since a stride of 1 already gives sufficient inter-frame motion.

    Args:
        video_paths:  list of mp4 Path objects
        clip_len:     frames per clip (default 6, same as VideoSAUR CLEVRER config)
        frame_stride: step between sampled frames within a clip
        image_size:   resize to this square size
        random_clips: True → random start each __getitem__ (train)
                      False → deterministic one clip per video (val)
        seed:         RNG seed for deterministic val sampling
        h_flip_prob:  horizontal flip probability (train only)

    Returned sample dict:
        frames:       (clip_len, 3, H, W)  float32 [0, 1]
        video_path:   str
        clip_start:   int
        frame_indices: list[int]
    """

    def __init__(
        self,
        video_paths:  list[Path],
        clip_len:     int   = 6,
        frame_stride: int   = 1,
        image_size:   int   = 224,
        random_clips: bool  = True,
        seed:         int   = 42,
        h_flip_prob:  float = 0.0,
    ):
        self.clip_len     = clip_len
        self.frame_stride = frame_stride
        self.image_size   = image_size
        self.random_clips = random_clips
        self.h_flip_prob  = h_flip_prob
        self._rng         = np.random.default_rng(seed)

        min_len = (clip_len - 1) * frame_stride + 1

        self.videos: list[dict] = []
        skipped = 0
        for p in video_paths:
            T = self._video_length(p)
            if T < min_len:
                skipped += 1
                continue
            self.videos.append({"path": str(p), "stem": p.stem, "T": T})

        if skipped:
            print(f"[PushTClipDataset] Skipped {skipped} videos shorter than "
                  f"clip_len={clip_len} × stride={frame_stride}")
        mode = "train (random)" if random_clips else "val (fixed)"
        print(f"[PushTClipDataset] {len(self.videos)} videos loaded ({mode})")

        # Fixed val index: one clip per video
        self._fixed_index: list[tuple[int, int]] = []
        if not random_clips:
            rng = np.random.default_rng(seed)
            for vi, v in enumerate(self.videos):
                max_start = v["T"] - min_len
                start = int(rng.integers(0, max_start + 1))
                self._fixed_index.append((vi, start))

    # ── Length helpers ─────────────────────────────────────────────────────────

    @staticmethod
    def _video_length(path: Path) -> int:
        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return max(n, 1)

    # ── Frame loading ──────────────────────────────────────────────────────────

    def _load_frames(self, video_path: str, frame_indices: list[int]) -> np.ndarray:
        """Load specific frames from an mp4 using cv2. Returns (T, H, W, 3) uint8."""
        cap = cv2.VideoCapture(video_path)
        frames = []
        prev_pos = -1
        for fi in frame_indices:
            if fi != prev_pos + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ret, frame = cap.read()
            if not ret:
                # pad with last valid frame if seek fails (short video edge case)
                frame = frames[-1] if frames else np.zeros(
                    (self.image_size, self.image_size, 3), dtype=np.uint8)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (self.image_size, self.image_size),
                               interpolation=cv2.INTER_LINEAR)
            frames.append(frame)
            prev_pos = fi
        cap.release()
        return np.stack(frames, axis=0)  # (T, H, W, 3)

    # ── Dataset interface ──────────────────────────────────────────────────────

    def __len__(self) -> int:
        if self.random_clips:
            return len(self.videos)
        return len(self._fixed_index)

    def __getitem__(self, idx: int) -> dict:
        if self.random_clips:
            vi = idx % len(self.videos)
            v  = self.videos[vi]
            min_len   = (self.clip_len - 1) * self.frame_stride + 1
            max_start = v["T"] - min_len
            start = int(self._rng.integers(0, max_start + 1)) if max_start > 0 else 0
        else:
            vi, start = self._fixed_index[idx]
            v = self.videos[vi]

        frame_indices = [start + i * self.frame_stride for i in range(self.clip_len)]
        frames_np = self._load_frames(v["path"], frame_indices)  # (T, H, W, 3)

        # Random horizontal flip (train augmentation)
        if self.h_flip_prob > 0 and self._rng.random() < self.h_flip_prob:
            frames_np = frames_np[:, :, ::-1, :].copy()

        # (T, H, W, 3) uint8 → (T, 3, H, W) float32 [0, 1]
        frames = torch.from_numpy(frames_np).permute(0, 3, 1, 2).float() / 255.0

        return {
            "frames":       frames,
            "video_path":   v["path"],
            "clip_start":   start,
            "frame_indices": frame_indices,
        }


# ── Public factory ─────────────────────────────────────────────────────────────

def _glob_mp4s(d: Path, recursive: bool = False) -> list[Path]:
    """Return all .mp4 files in a directory, sorted numerically by leading digits."""
    if not d.exists():
        raise FileNotFoundError(f"Video directory not found: {d}")
    pattern = "**/*.mp4" if recursive else "*.mp4"
    paths = sorted(d.glob(pattern), key=lambda p: int(''.join(filter(str.isdigit, p.stem)) or '0'))
    return paths


def find_pusht_videos(
    pusht_root: str | Path,
    generated_dir: str | Path | None = None,
) -> tuple[list[Path], list[Path]]:
    """
    Collect train and val MP4 paths from expert + (optionally) generated dirs.

    Expert layout (required):
        pusht_root/pusht_expert_train/videos/*.mp4   — expert demos
        pusht_root/pusht_expert_val/videos/*.mp4     — expert val

    Generated layout (optional, for better object-centric learning):
        generated_dir/train/*.mp4   — synthetic randomly-moving videos
        generated_dir/val/*.mp4     — synthetic val

    All paths are pooled and returned as flat lists. The dataset class
    samples uniformly from the combined pool, so expert and generated
    clips are interleaved automatically.
    """
    root = Path(pusht_root).expanduser()
    expert_train = root / "pusht_expert_train" / "videos"
    expert_val   = root / "pusht_expert_val"   / "videos"

    if not expert_train.exists():
        raise FileNotFoundError(
            f"Push-T expert train dir not found: {expert_train}\n"
            "Download from cjepa/DATASET.md → Push-T Expert Dataset"
        )

    train_paths = _glob_mp4s(expert_train)
    val_paths   = _glob_mp4s(expert_val) if expert_val.exists() else []

    if generated_dir is not None:
        gen = Path(generated_dir).expanduser()
        gen_train = gen / "train"
        gen_val   = gen / "val"
        if gen_train.exists():
            g = _glob_mp4s(gen_train, recursive=True)
            train_paths += g
            print(f"[find_pusht_videos] +{len(g)} generated train videos")
        if gen_val.exists():
            g = _glob_mp4s(gen_val, recursive=True)
            val_paths += g
            print(f"[find_pusht_videos] +{len(g)} generated val videos")

    print(f"[find_pusht_videos] total: {len(train_paths)} train, {len(val_paths)} val")
    return train_paths, val_paths


def make_pusht_dataloaders(
    pusht_root:    str | Path,
    generated_dir: str | Path | None = None,
    clip_len:      int  = 6,
    frame_stride:  int  = 1,
    image_size:    int  = 224,
    batch_size:    int  = 32,
    num_workers:   int  = 4,
    h_flip_prob:   float = 0.5,
    seed:          int  = 42,
    val_fraction:  float = None,   # unused; val set is fixed by pusht_expert_val/
) -> tuple[DataLoader, DataLoader]:
    """
    Build train and val DataLoaders for Push-T VideoSAUR training.

    Args:
        pusht_root:    root dir containing pusht_expert_train/ and pusht_expert_val/
        generated_dir: optional dir with synthetic random-motion videos (train/ and val/)
        clip_len:      frames per sample clip
        frame_stride:  stride between sampled frames
        image_size:    resize videos to this square size
        batch_size:    samples per batch
        num_workers:   dataloader workers
        h_flip_prob:   horizontal flip augmentation probability (train only)
        seed:          RNG seed

    Returns:
        (train_loader, val_loader)
    """
    train_paths, val_paths = find_pusht_videos(pusht_root, generated_dir=generated_dir)

    train_ds = PushTClipDataset(
        video_paths=train_paths,
        clip_len=clip_len,
        frame_stride=frame_stride,
        image_size=image_size,
        random_clips=True,
        seed=seed,
        h_flip_prob=h_flip_prob,
    )
    val_ds = PushTClipDataset(
        video_paths=val_paths,
        clip_len=clip_len,
        frame_stride=frame_stride,
        image_size=image_size,
        random_clips=False,
        seed=seed,
        h_flip_prob=0.0,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=(num_workers > 0),
    )
    return train_loader, val_loader
