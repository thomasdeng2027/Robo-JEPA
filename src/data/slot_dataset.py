"""
slot_dataset.py — Dataset of pre-extracted object slot representations over LIBERO-100.

Wraps LIBERO100Dataset for two modes:
  1. Online: returns raw RGB frames — slot encoder runs during training.
  2. Offline: returns pre-extracted slots — much faster, use when slots are cached.

Cache format (offline mode):
    slot_cache/<task_name>/<demo_key>_slots.npy   shape (T, N, D)

Pre-extraction script:
    python scripts/extract_slots.py --libero_root /path/to/libero100 --out_dir slot_cache/
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.libero100_dataset import LIBERO100Dataset, find_libero100_demos


# ── Online (raw frames) ───────────────────────────────────────────────────────

class LiberoOnlineDataset(LIBERO100Dataset):
    """
    Returns raw frames for online slot extraction during training.
    Thin subclass of LIBERO100Dataset — no changes needed, exposed here for
    symmetric imports alongside LiberoSlotDataset.
    """
    pass


# ── Offline (pre-extracted slots) ─────────────────────────────────────────────

class LiberoSlotDataset(Dataset):
    """
    Dataset over pre-extracted slot sequences cached as .npy files.

    Expected cache layout (mirrors libero100 structure):
        <slot_cache_dir>/
            <task_name>/
                <demo_key>_slots.npy   (T, N, D)

    Actions, proprio, rewards are still read from the original LIBERO-100 HDF5 files
    so you need to keep those on disk.

    Each sample:
        slots:   (clip_len, N, D)       float32
        actions: (clip_len-1, 7)        float32 (normalized if normalize_actions=True)
        proprio: (clip_len, 9)          float32
        frames (optional):  (clip_len, 3, H, W)  float32  [only if load_frames=True]
        task_name: str
        demo_key: str
    """

    def __init__(
        self,
        slot_cache_dir: str | Path,
        demo_files: list[Path],
        history_frames: int = 5,
        pred_frames: int = 3,
        frameskip: int = 1,
        normalize_actions: bool = True,
        load_frames: bool = False,
        camera: str = "agentview",
        image_size: int = 128,
    ):
        import h5py

        self.clip_len = history_frames + pred_frames
        self.frameskip = frameskip
        self.load_frames = load_frames
        self.camera = camera
        self.image_size = image_size

        slot_root = Path(slot_cache_dir)

        # Load slot arrays
        self._slots: dict[tuple[str, str], np.ndarray] = {}  # (task, demo_key) -> (T, N, D)
        for npy in sorted(slot_root.glob("**/*_slots.npy")):
            task_name = npy.parent.name
            demo_key = npy.stem.replace("_slots", "")
            arr = np.load(npy)
            self._slots[(task_name, demo_key)] = arr

        if not self._slots:
            raise FileNotFoundError(
                f"No *_slots.npy files found under {slot_root}. "
                "Run scripts/extract_slots.py first."
            )

        # Load action / proprio / frames from LIBERO HDF5
        self._actions: dict[tuple[str, str], np.ndarray] = {}
        self._proprios: dict[tuple[str, str], np.ndarray] = {}
        self._rgb_source: dict[tuple[str, str], tuple[Path, str]] = {}

        for demo_file in demo_files:
            task_name = demo_file.stem.replace("_demo", "")
            import h5py
            with h5py.File(demo_file, "r") as f:
                for demo_key in f["data"].keys():
                    if not demo_key.startswith("demo_"):
                        continue
                    if (task_name, demo_key) not in self._slots:
                        continue
                    demo = f["data"][demo_key]
                    obs = demo["obs"]
                    self._actions[(task_name, demo_key)] = demo["actions"][:].astype(np.float32)
                    pp = []
                    for k in ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]:
                        if k in obs:
                            pp.append(obs[k][:])
                    if pp:
                        self._proprios[(task_name, demo_key)] = np.concatenate(pp, axis=-1)
                    self._rgb_source[(task_name, demo_key)] = (demo_file, demo_key)

        # Build index
        self._index: list[tuple[str, str, int]] = []  # (task, demo_key, start)
        for (task_name, demo_key), slots in self._slots.items():
            if (task_name, demo_key) not in self._actions:
                continue
            T = slots.shape[0]
            available = 1 + (T - 1) // frameskip
            n_clips = max(0, available - self.clip_len + 1)
            for s in range(n_clips):
                self._index.append((task_name, demo_key, s))

        # Action normalization
        self._action_mean: Optional[torch.Tensor] = None
        self._action_std: Optional[torch.Tensor] = None
        if normalize_actions and self._actions:
            all_acts = np.concatenate(list(self._actions.values()), axis=0)
            self._action_mean = torch.from_numpy(all_acts.mean(0)).float()
            self._action_std = torch.from_numpy(all_acts.std(0).clip(1e-6)).float()

        self._h5_cache: dict[Path, object] = {}

    def __len__(self):
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        import h5py
        task_name, demo_key, start = self._index[idx]
        frame_ids = [start * self.frameskip + i * self.frameskip
                     for i in range(self.clip_len)]

        # Slots
        raw_slots = self._slots[(task_name, demo_key)][frame_ids]
        slots = torch.from_numpy(raw_slots.astype(np.float32))  # (T, N, D)

        # Actions (T-1, 7)
        act_ids = frame_ids[:-1]
        acts_raw = self._actions[(task_name, demo_key)][act_ids]
        actions = torch.from_numpy(acts_raw.astype(np.float32))
        if self._action_mean is not None:
            actions = (actions - self._action_mean) / self._action_std

        sample = {
            "slots": slots,
            "actions": actions,
            "task_name": task_name,
            "demo_key": demo_key,
        }

        if (task_name, demo_key) in self._proprios:
            pp = self._proprios[(task_name, demo_key)][frame_ids]
            sample["proprio"] = torch.from_numpy(pp.astype(np.float32))

        if self.load_frames and (task_name, demo_key) in self._rgb_source:
            import torch.nn.functional as F
            from src.data.libero100_dataset import CAM_KEYS
            h5_path, dkey = self._rgb_source[(task_name, demo_key)]
            if h5_path not in self._h5_cache:
                self._h5_cache[h5_path] = h5py.File(h5_path, "r")
            cam_key = CAM_KEYS.get(self.camera, f"{self.camera}_image")
            obs = self._h5_cache[h5_path]["data"][dkey]["obs"]
            if cam_key in obs:
                rgb_raw = obs[cam_key][frame_ids]
                frames = torch.from_numpy(rgb_raw).float() / 255.0  # (T,H,W,3)
                frames = frames.permute(0, 3, 1, 2)                  # (T,3,H,W)
                H, W = frames.shape[-2:]
                if H != self.image_size or W != self.image_size:
                    frames = F.interpolate(frames, (self.image_size, self.image_size),
                                           mode="bilinear", align_corners=False)
                sample["frames"] = frames

        return sample

    def __del__(self):
        for f in self._h5_cache.values():
            try:
                f.close()
            except Exception:
                pass


# ── Factory ───────────────────────────────────────────────────────────────────

def make_slot_dataloaders(
    slot_cache_dir: str | Path,
    libero_root: Optional[str | Path] = None,
    demo_files: Optional[list[Path]] = None,
    history_frames: int = 5,
    pred_frames: int = 3,
    frameskip: int = 1,
    batch_size: int = 64,
    num_workers: int = 8,
    val_fraction: float = 0.05,
    seed: int = 42,
    normalize_actions: bool = True,
    load_frames: bool = False,
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    from torch.utils.data import random_split

    if demo_files is None:
        demo_files = find_libero100_demos(libero_root)

    full = LiberoSlotDataset(
        slot_cache_dir=slot_cache_dir,
        demo_files=demo_files,
        history_frames=history_frames,
        pred_frames=pred_frames,
        frameskip=frameskip,
        normalize_actions=normalize_actions,
        load_frames=load_frames,
    )
    print(f"LiberoSlotDataset: {len(full)} clips, {len(full._slots)} slot trajectories")

    n_val = max(1, int(len(full) * val_fraction))
    n_train = len(full) - n_val
    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(full, [n_train, n_val], generator=gen)

    kw = dict(batch_size=batch_size, num_workers=num_workers,
               pin_memory=True, persistent_workers=num_workers > 0)
    return (
        torch.utils.data.DataLoader(train_ds, shuffle=True, **kw),
        torch.utils.data.DataLoader(val_ds, shuffle=False, **kw),
    )
