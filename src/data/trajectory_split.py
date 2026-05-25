"""
trajectory_split.py — 80/10/10 split at full-trajectory granularity.

A "trajectory" = one (hdf5_file, demo_key) pair.
Splits are stratified by task so every task appears in all three buckets.
The JSON is the source of truth — re-run always produces the same split.

Usage:
    from src.data.trajectory_split import load_or_create_split, build_trajectory_index
    split = load_or_create_split(demo_files, Path("data/splits/libero100.json"))
    # split["train"] = [{"hdf5_path": ..., "demo_key": ..., "task_name": ..., "T_frames": ...}, ...]
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import h5py


# ── Trajectory discovery ──────────────────────────────────────────────────────

def _index_one_file(path: Path) -> list[dict]:
    """Read demo metadata from a single HDF5 file (runs in a thread)."""
    task_name = path.stem
    if task_name.endswith("_demo"):
        task_name = task_name[:-5]
    rows = []
    try:
        with h5py.File(path, "r") as f:
            data = f["data"]
            demo_keys = sorted(k for k in data.keys() if k.startswith("demo_"))
            for dk in demo_keys:
                T = int(data[dk]["actions"].shape[0])
                rows.append({
                    "hdf5_path": str(path),
                    "demo_key":  dk,
                    "task_name": task_name,
                    "T_frames":  T,
                })
    except Exception as e:
        print(f"[trajectory_split] Warning: could not read {path}: {e}")
    return rows


def build_trajectory_index(
    demo_files: list[Path],
    num_workers: int = 16,
) -> list[dict]:
    """
    Scan HDF5 demo files and enumerate all (file, demo_key) trajectories.
    Only reads actions.shape[0] — does not load frames.

    Uses a thread pool to open files in parallel (NFS latency hides well
    behind concurrency). num_workers=16 is safe for HDF5 read-only access.

    Returns list of dicts:
        hdf5_path:  str
        demo_key:   str  (e.g. "demo_0")
        task_name:  str  (file stem without trailing "_demo")
        T_frames:   int  (number of timesteps)
    """
    results: dict[Path, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        futures = {pool.submit(_index_one_file, p): p for p in demo_files}
        for fut in as_completed(futures):
            path = futures[fut]
            results[path] = fut.result()

    # Preserve the original file ordering for determinism
    index = []
    for path in demo_files:
        index.extend(results.get(path, []))
    return index


# ── Split ─────────────────────────────────────────────────────────────────────

def make_trajectory_split(
    demo_files: list[Path],
    train_frac: float = 0.80,
    val_frac:   float = 0.10,
    seed:       int   = 42,
) -> dict[str, list[dict]]:
    """
    Stratified 80/10/10 split by task.

    For each task:
      - shuffle its trajectories with the given seed
      - assign floor(N * train_frac) to train
      - assign floor(N * val_frac)   to val
      - remainder                    to test
      - guard: if N < 3, everything goes to train

    Returns {"train": [...], "val": [...], "test": [...]}.
    """
    all_trajs = build_trajectory_index(demo_files)
    if not all_trajs:
        raise ValueError("No trajectories found in the provided demo_files.")

    # Group by task
    by_task: dict[str, list[dict]] = defaultdict(list)
    for t in all_trajs:
        by_task[t["task_name"]].append(t)

    rng = random.Random(seed)
    train_bucket, val_bucket, test_bucket = [], [], []

    for task in sorted(by_task):          # sorted for determinism
        trajs = list(by_task[task])
        rng.shuffle(trajs)
        n = len(trajs)

        if n < 3:
            train_bucket.extend(trajs)
            continue

        n_train = max(1, int(n * train_frac))
        n_val   = max(1, int(n * val_frac))
        # ensure at least 1 in test
        n_val   = min(n_val, n - n_train - 1)

        train_bucket.extend(trajs[:n_train])
        val_bucket.extend(trajs[n_train: n_train + n_val])
        test_bucket.extend(trajs[n_train + n_val:])

    split = {"train": train_bucket, "val": val_bucket, "test": test_bucket}
    _print_split_stats(split)
    return split


def _print_split_stats(split: dict):
    for name, trajs in split.items():
        tasks = len({t["task_name"] for t in trajs})
        frames = sum(t["T_frames"] for t in trajs)
        print(f"  {name:5s}: {len(trajs):4d} trajectories | {tasks:3d} tasks | "
              f"{frames:,} frames")


# ── Persistence ───────────────────────────────────────────────────────────────

def save_split(split: dict[str, list[dict]], path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(split, f, indent=2)
    print(f"[trajectory_split] Saved split → {path}")


def load_split(path: Path) -> dict[str, list[dict]]:
    with open(path) as f:
        return json.load(f)


def load_or_create_split(
    demo_files: list[Path],
    split_json: Path,
    train_frac: float = 0.80,
    val_frac:   float = 0.10,
    seed:       int   = 42,
) -> dict[str, list[dict]]:
    """Load split from JSON if it exists; otherwise create, save, and return."""
    split_json = Path(split_json)
    if split_json.exists():
        print(f"[trajectory_split] Loading existing split from {split_json}")
        split = load_split(split_json)
        _print_split_stats(split)
        return split
    print(f"[trajectory_split] Creating new split (seed={seed}) ...")
    split = make_trajectory_split(demo_files, train_frac, val_frac, seed)
    save_split(split, split_json)
    return split
