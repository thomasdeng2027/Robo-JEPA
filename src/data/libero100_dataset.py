"""
libero100_dataset.py — PyTorch Dataset that reads directly from LIBERO-100 expert demo HDF5 files.

No simulation or collection step required.
LIBERO-100 HDF5 structure:
    data/
        demo_0/
            actions        (T, 7)   delta EEF: [dx,dy,dz,droll,dpitch,dyaw,gripper]
            obs/
                agentview_rgb            (T, H, W, 3)
                eye_in_hand_rgb          (T, H, W, 3)
                ee_pos                   (T, 3)
                ee_ori                   (T, 3)   Euler angles
                ee_states                (T, 6)   ee_pos + ee_ori concatenated
                gripper_states           (T, 2)
                joint_states             (T, 7)
            rewards        (T,)
            dones          (T,)
            states         (T, state_dim)
        ...
    attrs: env_args, env_name, ...

Usage:
    from src.data.libero100_dataset import LIBERO100Dataset, find_libero100_demos

    # Auto-discover all LIBERO-100 demo files
    demo_files = find_libero100_demos()

    dataset = LIBERO100Dataset(
        demo_files=demo_files,
        history_frames=5,
        pred_frames=3,
        camera="agentview",
        image_size=128,
    )
    sample = dataset[0]
    # sample["frames"]  (T, 3, H, W) float [0,1]
    # sample["actions"] (T-1, 7)  float32
    # sample["proprio"] (T, 8)    float32  (ee_pos:3 + ee_ori:3 + gripper_states:2)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

ACTION_DIM = 7
# ee_pos(3) + ee_ori(3, Euler) + gripper_states(2) = 8
PROPRIO_KEYS = ["ee_pos", "ee_ori", "gripper_states"]


# ── Discovery ────────────────────────────────────────────────────────────────

def find_libero100_demos(root: Optional[str | Path] = None) -> list[Path]:
    """
    Find all LIBERO-100 demo HDF5 files.

    Search order:
      1. Explicit `root` argument
      2. LIBERO_DATASETS_DIR environment variable
      3. LIBERO Python package datasets path
      4. Common default paths
    """
    candidates = []
    if root is not None:
        candidates.append(Path(root))
    if "LIBERO_DATASETS_DIR" in os.environ:
        candidates.append(Path(os.environ["LIBERO_DATASETS_DIR"]) / "libero_100")
    try:
        from libero.libero import get_libero_path
        candidates.append(Path(get_libero_path("datasets")) / "libero_100")
    except Exception:
        pass
    candidates += [
        Path.home() / ".libero" / "datasets" / "libero_100",
        Path("/data/libero_100"),
    ]

    for base in candidates:
        if base.is_dir():
            demos = sorted(base.glob("*.hdf5"))
            if demos:
                return demos

    raise FileNotFoundError(
        "No LIBERO-100 demo files found. Set LIBERO_DATASETS_DIR env var "
        "or pass `root=` to find_libero100_demos()."
    )


def get_demo_info(demo_file: Path) -> dict:
    """Return summary info for a demo file without loading frames."""
    with h5py.File(demo_file, "r") as f:
        n_demos = len([k for k in f["data"].keys() if k.startswith("demo_")])
        first = f["data"]["demo_0"]
        T = first["actions"].shape[0]
        obs_keys = list(first["obs"].keys())
        env_args = json.loads(f.attrs.get("env_args", "{}"))
    return {
        "file": str(demo_file),
        "task_name": demo_file.stem.replace("_demo", ""),
        "n_demos": n_demos,
        "T": T,
        "obs_keys": obs_keys,
        "env_args": env_args,
    }


# ── Core Dataset ──────────────────────────────────────────────────────────────

class LIBERO100Dataset(Dataset):
    """
    Sliding-window dataset over LIBERO-100 expert demonstrations.

    Each sample is a temporal window of `history_frames + pred_frames` steps,
    sampled from an expert demo trajectory.

    Args:
        demo_files: List of .hdf5 demo files (from find_libero100_demos()).
        history_frames: Number of context frames (T_h). Default 5.
        pred_frames: Number of future frames to predict (T_p). Default 3.
        frameskip: Temporal stride when sampling the clip. Default 1.
        camera: Camera key to use. "agentview" | "robot0_eye_in_hand" | "both".
                If "both", returns a concatenated (side-by-side) frame.
        image_size: Resize frames to this square size (pixels). Default 128.
        normalize_actions: Subtract mean / divide std across the full dataset.
        max_demos_per_task: Cap on demos loaded per task file. None = all.
        image_transform: Optional torchvision transform applied per frame after
                         resizing. Input is (3, H, W) float in [0, 1].
    """

    # Camera key names in the LIBERO HDF5
    _CAM_KEYS = {
        "agentview": "agentview_rgb",
        "hand": "eye_in_hand_rgb",
        "frontview": "frontview_rgb",
    }

    def __init__(
        self,
        demo_files: list[str | Path],
        history_frames: int = 5,
        pred_frames: int = 3,
        frameskip: int = 1,
        camera: str = "agentview",
        image_size: int = 128,
        normalize_actions: bool = True,
        max_demos_per_task: Optional[int] = None,
        image_transform=None,
    ):
        self.history_frames = history_frames
        self.pred_frames = pred_frames
        self.clip_len = history_frames + pred_frames
        self.frameskip = frameskip
        self.camera = camera
        self.image_size = image_size
        self.normalize_actions = normalize_actions
        self.image_transform = image_transform

        # Index: list of (demo_file_path, demo_key, clip_start)
        self._index: list[tuple[Path, str, int]] = []
        # Metadata per (file, demo_key)
        self._demo_meta: dict[tuple[str, str], dict] = {}
        # Open file handles (lazy)
        self._files: dict[Path, h5py.File] = {}

        for f in demo_files:
            self._index_file(Path(f), max_demos_per_task)

        if len(self._index) == 0:
            raise ValueError(f"No valid clips found in {demo_files}")

        # Compute action and proprio normalization stats
        self._action_mean: Optional[torch.Tensor] = None
        self._action_std: Optional[torch.Tensor] = None
        self._proprio_mean: Optional[torch.Tensor] = None
        self._proprio_std: Optional[torch.Tensor] = None
        if normalize_actions:
            self._compute_action_stats()
            self._compute_proprio_stats()

    def _index_file(self, path: Path, max_demos: Optional[int]):
        with h5py.File(path, "r") as f:
            data = f["data"]
            task_name = path.stem.replace("_demo", "")
            demo_keys = sorted([k for k in data.keys() if k.startswith("demo_")])
            if max_demos is not None:
                demo_keys = demo_keys[:max_demos]

            for demo_key in demo_keys:
                demo = data[demo_key]
                T_raw = demo["actions"].shape[0]
                # Number of raw frames = T_raw + 1 (LIBERO saves T actions and T+1 obs)
                # or sometimes T_raw == T_obs. We handle both below during __getitem__.
                # Conservative: assume T_raw usable frames.
                T = T_raw

                available = 1 + (T - 1) // self.frameskip
                n_clips = max(0, available - self.clip_len + 1)
                for start in range(n_clips):
                    self._index.append((path, demo_key, start))

                self._demo_meta[(str(path), demo_key)] = {
                    "task_name": task_name,
                    "T": T,
                }

    def _get_file(self, path: Path) -> h5py.File:
        if path not in self._files:
            self._files[path] = h5py.File(path, "r")
        return self._files[path]

    def _compute_action_stats(self):
        """Compute action mean/std over all demos (from stored arrays, not frames)."""
        all_acts = []
        seen: set[tuple[str, str]] = set()
        unique = [(p, dk) for p, dk, _ in self._index if (str(p), dk) not in seen and not seen.add((str(p), dk))]  # type: ignore[func-returns-value]
        n_total = len(unique)
        seen.clear()
        for i, (path, demo_key, _) in enumerate(self._index):
            key = (str(path), demo_key)
            if key in seen:
                continue
            seen.add(key)
            print(f"\r  action stats: {len(seen)}/{n_total}  {path.name}/{demo_key}", end="", flush=True)
            f = self._get_file(path)
            acts = f["data"][demo_key]["actions"][:].astype(np.float32)
            all_acts.append(acts)
        print()  # newline after progress
        all_acts = np.concatenate(all_acts, axis=0)  # (N_total, 7)
        self._action_mean = torch.from_numpy(all_acts.mean(0)).float()  # (7,)
        self._action_std = torch.from_numpy(
            all_acts.std(0).clip(1e-6)
        ).float()  # (7,)

    def _compute_proprio_stats(self):
        """Compute proprio mean/std over all demos."""
        all_proprios = []
        seen: set[tuple[str, str]] = set()
        for path, demo_key, _ in self._index:
            key = (str(path), demo_key)
            if key in seen:
                continue
            seen.add(key)
            f = self._get_file(path)
            obs = f["data"][demo_key]["obs"]
            parts = [obs[k][:].astype(np.float32) for k in PROPRIO_KEYS if k in obs]
            if parts:
                all_proprios.append(np.concatenate(parts, axis=-1))
        if all_proprios:
            arr = np.concatenate(all_proprios, axis=0)
            self._proprio_mean = torch.from_numpy(arr.mean(0)).float()
            self._proprio_std  = torch.from_numpy(arr.std(0).clip(1e-6)).float()

    def __len__(self):
        return len(self._index)

    def _load_frames(self, demo_obs, frame_ids: list[int]) -> torch.Tensor:
        """Load and resize frames. Returns (T, 3, H, W) float [0,1]."""
        # Resolve camera key
        if self.camera == "both":
            keys = [self._CAM_KEYS.get("agentview", "agentview_image"),
                    self._CAM_KEYS.get("hand", "robot0_eye_in_hand_image")]
        else:
            raw = self._CAM_KEYS.get(self.camera, f"{self.camera}_image")
            # fallback: try the key directly
            keys = [raw if raw in demo_obs else list(demo_obs.keys())[0]]

        parts = []
        for cam_key in keys:
            if cam_key not in demo_obs:
                continue
            raw = demo_obs[cam_key][frame_ids]  # (T, H_raw, W_raw, 3) uint8
            t = torch.from_numpy(raw).float() / 255.0  # (T, H, W, 3)
            t = t.permute(0, 3, 1, 2)  # (T, 3, H, W)
            H, W = t.shape[-2:]
            if H != self.image_size or W != self.image_size:
                t = F.interpolate(t, size=(self.image_size, self.image_size),
                                  mode="bicubic", align_corners=False)
                t = t.clamp(0.0, 1.0)
            # ImageNet normalization — required for DINOv2 which was pretrained with these stats
            mean = t.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std  = t.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            t = (t - mean) / std
            parts.append(t)

        if not parts:
            raise KeyError(f"No camera key found. Available: {list(demo_obs.keys())}")

        if len(parts) == 1:
            frames = parts[0]
        else:
            # Side-by-side concatenation along width
            frames = torch.cat(parts, dim=-1)  # (T, 3, H, 2W)

        if self.image_transform is not None:
            frames = torch.stack([self.image_transform(frames[t]) for t in range(len(frames))])

        return frames

    def __getitem__(self, idx: int) -> dict:
        path, demo_key, clip_start = self._index[idx]
        f = self._get_file(path)
        demo = f["data"][demo_key]
        obs = demo["obs"]

        # Temporal indices
        frame_ids = [clip_start * self.frameskip + i * self.frameskip
                     for i in range(self.clip_len)]

        # RGB frames  (T, 3, H, W)  float [0,1]
        frames = self._load_frames(obs, frame_ids)

        # Actions (T-1, frameskip*7): stack all raw actions between consecutive slot frames.
        # frame_ids[t] to frame_ids[t+1] spans frameskip raw steps; collect all of them.
        # Matches C-JEPA convention: effective_act_dim = frameskip * action_dim.
        max_raw = demo["actions"].shape[0]
        action_chunks = []
        for t in frame_ids[:-1]:
            raw_ids = [min(t + k, max_raw - 1) for k in range(self.frameskip)]
            chunk = demo["actions"][raw_ids].astype(np.float32)  # (frameskip, 7)
            action_chunks.append(chunk.reshape(-1))              # (frameskip*7,)
        actions_raw = np.stack(action_chunks, axis=0)            # (T-1, frameskip*7)
        actions = torch.from_numpy(actions_raw)
        if self.normalize_actions and self._action_mean is not None:
            # _action_mean/std are (7,) — tile to (frameskip*7,) for broadcast
            mean_tiled = self._action_mean.repeat(self.frameskip)
            std_tiled  = self._action_std.repeat(self.frameskip)
            actions = (actions - mean_tiled) / std_tiled

        # Proprio (T, 9)
        proprio_parts = []
        for k in PROPRIO_KEYS:
            if k in obs:
                proprio_parts.append(obs[k][frame_ids])
        proprio = (torch.from_numpy(np.concatenate(proprio_parts, axis=-1).astype(np.float32))
                   if proprio_parts else torch.zeros(self.clip_len, 8))
        if self._proprio_mean is not None:
            proprio = (proprio - self._proprio_mean) / self._proprio_std

        sample = {
            "frames": frames,          # (T, 3, H, W)  float [0,1]
            "actions": actions,        # (T-1, 7)
            "proprio": proprio,        # (T, 9)
            "task_name": self._demo_meta[(str(path), demo_key)]["task_name"],
            "demo_key": demo_key,
        }

        # Object states
        if "object" in obs:
            obj = obs["object"][frame_ids].astype(np.float32)
            sample["object_states"] = torch.from_numpy(obj)

        # Rewards / dones
        if "rewards" in demo:
            sample["rewards"] = torch.from_numpy(demo["rewards"][frame_ids].astype(np.float32))
        if "dones" in demo:
            sample["dones"] = torch.from_numpy(demo["dones"][frame_ids].astype(bool))

        return sample

    def __del__(self):
        for f in self._files.values():
            try:
                f.close()
            except Exception:
                pass

    def summary(self) -> str:
        n_tasks = len({meta["task_name"] for meta in self._demo_meta.values()})
        n_demos = len(self._demo_meta)
        return (f"LIBERO100Dataset: {len(self)} clips | "
                f"{n_demos} demos | {n_tasks} tasks | "
                f"clip_len={self.clip_len} | camera={self.camera} | "
                f"image_size={self.image_size}")


# ── Factory ───────────────────────────────────────────────────────────────────

def make_libero100_dataloaders(
    demo_files: Optional[list[Path]] = None,
    libero_root: Optional[str | Path] = None,
    history_frames: int = 5,
    pred_frames: int = 3,
    frameskip: int = 1,
    camera: str = "agentview",
    image_size: int = 128,
    batch_size: int = 32,
    num_workers: int = 8,
    val_fraction: float = 0.05,
    seed: int = 42,
    max_demos_per_task: Optional[int] = None,
    normalize_actions: bool = True,
    image_transform=None,
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """Return (train_loader, val_loader) over LIBERO-100 demos."""
    from torch.utils.data import random_split

    if demo_files is None:
        demo_files = find_libero100_demos(libero_root)

    full = LIBERO100Dataset(
        demo_files=demo_files,
        history_frames=history_frames,
        pred_frames=pred_frames,
        frameskip=frameskip,
        camera=camera,
        image_size=image_size,
        normalize_actions=normalize_actions,
        max_demos_per_task=max_demos_per_task,
        image_transform=image_transform,
    )
    print(full.summary())

    n_val = max(1, int(len(full) * val_fraction))
    n_train = len(full) - n_val
    gen = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(full, [n_train, n_val], generator=gen)

    kw = dict(batch_size=batch_size, num_workers=num_workers,
               pin_memory=False, persistent_workers=False,
               prefetch_factor=2 if num_workers > 0 else None)
    return (
        torch.utils.data.DataLoader(train_ds, shuffle=True, **kw),
        torch.utils.data.DataLoader(val_ds, shuffle=False, **kw),
    )
