"""
videosaur_dataset.py — clip-sampling dataset for VideoSAUR training.

Wraps trajectory-level splits (from trajectory_split.py) and randomly
samples short clips from full trajectories during training.

Key design:
  - Training: __len__ = number of trajectories; each __getitem__ samples
    a fresh random clip from that trajectory (different clip every epoch).
  - Validation/test: builds a fixed sliding-window index over all trajectories
    (deterministic, for reproducible metrics).

Usage:
    from src.data.libero100_dataset import find_libero100_demos
    from src.data.trajectory_split import load_or_create_split
    from src.data.videosaur_dataset import VideoSAURClipDataset, make_videosaur_dataloaders

    split = load_or_create_split(demo_files, "data/splits/libero100.json")
    train_ds = VideoSAURClipDataset(split["train"], clip_len=6, random_clips=True)
    val_ds   = VideoSAURClipDataset(split["val"],   clip_len=6, random_clips=False)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


# Camera key candidates (LIBERO versions differ on naming)
_CAM_KEYS = {
    "agentview": ["agentview_rgb", "agentview_image"],
    "hand":      ["eye_in_hand_rgb", "robot0_eye_in_hand_image"],
    "frontview": ["frontview_rgb", "frontview_image"],
}


class VideoSAURClipDataset(Dataset):
    """
    Short-clip dataset sampled from full robot trajectories.

    Each trajectory is a (hdf5_path, demo_key) pair. In random mode,
    each index maps to one trajectory and the clip start is resampled
    every __getitem__ call (fresh random clip each epoch). In fixed mode
    (val/test), a deterministic sliding-window index covers all trajectories.

    Args:
        trajectories:   list of trajectory dicts from make_trajectory_split()
        clip_len:       number of frames per clip
        frame_stride:   step size between frames within a clip
        image_size:     resize frames to this square size (pixels)
        camera:         camera key ("agentview" | "hand")
        random_clips:   True for training (random start), False for val/test
        seed:           random seed for deterministic val clip sampling

    Returned sample dict:
        frames:          (clip_len, 3, H, W)  float32 [0,1]
        task_name:       str
        trajectory_id:   str  "<hdf5_stem>/<demo_key>"
        clip_start:      int
        frame_indices:   list[int]
        hdf5_path:       str
        demo_key:        str
    """

    def __init__(
        self,
        trajectories:   list[dict],
        clip_len:       int  = 6,
        frame_stride:   int  = 1,
        image_size:     int  = 224,
        camera:         str  = "agentview",
        random_clips:   bool = True,
        seed:           int  = 42,
        clips_per_traj: int  = 1,
    ):
        self.clip_len       = clip_len
        self.frame_stride   = frame_stride
        self.image_size     = image_size
        self.camera         = camera
        self.random_clips   = random_clips
        self.clips_per_traj = max(1, clips_per_traj)
        self._rng           = np.random.default_rng(seed)

        # Filter out trajectories too short for even one clip
        min_len = (clip_len - 1) * frame_stride + 1
        self.trajectories = [t for t in trajectories if t["T_frames"] >= min_len]
        skipped = len(trajectories) - len(self.trajectories)
        if skipped:
            print(f"[VideoSAURClipDataset] Skipped {skipped} trajectories shorter "
                  f"than clip_len={clip_len} × stride={frame_stride}")

        # In fixed mode, build a flat index of (traj_idx, clip_start) pairs,
        # shuffled so clips from different tasks are interleaved (still deterministic).
        self._fixed_index: list[tuple[int, int]] = []
        if not random_clips:
            for ti, traj in enumerate(self.trajectories):
                T = traj["T_frames"]
                n_clips = T - min_len + 1
                for start in range(n_clips):
                    self._fixed_index.append((ti, start))
            rng = np.random.default_rng(seed)
            rng.shuffle(self._fixed_index)

        # Lazy h5py handles — opened per-worker, keyed by path string
        self._file_handles: dict[str, h5py.File] = {}

    # ── H5 file handle management ─────────────────────────────────────────────

    def _get_file(self, path: str, _max_open: int = 8) -> h5py.File:
        """Open (lazily) and cache an h5py.File handle for this worker.
        Evicts the LRU handle once more than _max_open files are held open,
        preventing unbounded RAM growth across workers.
        """
        if path not in self._file_handles:
            if len(self._file_handles) >= _max_open:
                # Evict the oldest entry (insertion-order dict, Python 3.7+)
                old_path, old_f = next(iter(self._file_handles.items()))
                try:
                    old_f.close()
                except Exception:
                    pass
                del self._file_handles[old_path]
            self._file_handles[path] = h5py.File(path, "r")
        return self._file_handles[path]

    def _find_cam_key(self, obs: h5py.Group) -> str:
        candidates = _CAM_KEYS.get(self.camera, [self.camera])
        for c in candidates:
            if c in obs:
                return c
        raise KeyError(
            f"No camera key for '{self.camera}'. "
            f"Available obs keys: {list(obs.keys())}"
        )

    # ── Frame loading ─────────────────────────────────────────────────────────

    def _load_clip(
        self,
        hdf5_path: str,
        demo_key: str,
        frame_indices: list[int],
    ) -> torch.Tensor:
        """
        Load frames at given indices from HDF5.
        Returns (clip_len, 3, H, W) float32 [0,1], flipped right-side up.
        """
        f = self._get_file(hdf5_path)
        obs = f["data"][demo_key]["obs"]
        cam_key = self._find_cam_key(obs)

        raw = obs[cam_key][frame_indices]  # (T, H_raw, W_raw, 3) uint8
        # LIBERO stores frames in OpenGL bottom-up convention — flip vertically
        raw = raw[:, ::-1].copy()

        t = torch.from_numpy(raw.astype(np.float32) / 255.0)  # (T, H, W, 3)
        t = t.permute(0, 3, 1, 2)                              # (T, 3, H, W)

        H, W = t.shape[-2:]
        if H != self.image_size or W != self.image_size:
            t = F.interpolate(
                t, size=(self.image_size, self.image_size),
                mode="bicubic", align_corners=False,
            )
            t = t.clamp(0.0, 1.0)

        # ImageNet normalization — DINOv2 was pretrained with these stats
        mean = t.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std  = t.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        t = (t - mean) / std

        return t

    # ── Dataset interface ─────────────────────────────────────────────────────

    def __len__(self) -> int:
        if self.random_clips:
            return len(self.trajectories) * self.clips_per_traj
        return len(self._fixed_index)

    def __getitem__(self, idx: int) -> dict:
        if self.random_clips:
            traj = self.trajectories[idx % len(self.trajectories)]
            T    = traj["T_frames"]
            min_len = (self.clip_len - 1) * self.frame_stride + 1
            max_start = T - min_len
            clip_start = int(self._rng.integers(0, max_start + 1))
        else:
            ti, clip_start = self._fixed_index[idx]
            traj = self.trajectories[ti]

        frame_indices = [
            clip_start + i * self.frame_stride
            for i in range(self.clip_len)
        ]

        frames = self._load_clip(traj["hdf5_path"], traj["demo_key"], frame_indices)

        return {
            "frames":        frames,                           # (T, 3, H, W)
            "task_name":     traj["task_name"],
            "trajectory_id": (
                f"{Path(traj['hdf5_path']).stem}/{traj['demo_key']}"
            ),
            "clip_start":    clip_start,
            "frame_indices": frame_indices,
            "hdf5_path":     traj["hdf5_path"],
            "demo_key":      traj["demo_key"],
        }

    def __del__(self):
        for f in self._file_handles.values():
            try:
                f.close()
            except Exception:
                pass

    def summary(self) -> str:
        mode = (f"random×{self.clips_per_traj} ({len(self.trajectories) * self.clips_per_traj} clips/epoch)"
                if self.random_clips else f"fixed ({len(self._fixed_index)} clips)")
        tasks = len({t["task_name"] for t in self.trajectories})
        return (f"VideoSAURClipDataset: {len(self.trajectories)} trajectories | "
                f"{tasks} tasks | clip_len={self.clip_len} | "
                f"stride={self.frame_stride} | mode={mode}")


# ── Factory ───────────────────────────────────────────────────────────────────

def make_videosaur_dataloaders(
    split:          dict[str, list[dict]],
    clip_len:       int   = 6,
    frame_stride:   int   = 1,
    image_size:     int   = 224,
    camera:         str   = "agentview",
    batch_size:     int   = 16,
    num_workers:    int   = 4,
    seed:           int   = 42,
    clips_per_traj: int   = 1,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build (train, val, test) DataLoaders from a pre-computed trajectory split.

    Args:
        split:          dict from load_or_create_split() — {"train": [...], "val": [...], "test": [...]}
        clips_per_traj: how many random clips to sample per trajectory per epoch (train only)

    Returns:
        (train_loader, val_loader, test_loader)
    """
    train_ds = VideoSAURClipDataset(
        split["train"], clip_len=clip_len, frame_stride=frame_stride,
        image_size=image_size, camera=camera, random_clips=True, seed=seed,
        clips_per_traj=clips_per_traj,
    )
    val_ds = VideoSAURClipDataset(
        split["val"], clip_len=clip_len, frame_stride=frame_stride,
        image_size=image_size, camera=camera, random_clips=False, seed=seed,
    )
    test_ds = VideoSAURClipDataset(
        split["test"], clip_len=clip_len, frame_stride=frame_stride,
        image_size=image_size, camera=camera, random_clips=False, seed=seed,
    )

    print(train_ds.summary())
    print(val_ds.summary())
    print(test_ds.summary())

    worker_init = _worker_init_fn
    kw = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None,
        worker_init_fn=worker_init,
    )
    train_loader = DataLoader(train_ds, shuffle=True,  **kw)
    val_loader   = DataLoader(val_ds,   shuffle=False, **kw)
    test_loader  = DataLoader(test_ds,  shuffle=False, **kw)
    return train_loader, val_loader, test_loader


def _worker_init_fn(worker_id: int):
    """Re-seed NumPy per worker so random clip starts don't collide."""
    seed = (torch.initial_seed() + worker_id) % (2 ** 32)
    np.random.seed(seed)
