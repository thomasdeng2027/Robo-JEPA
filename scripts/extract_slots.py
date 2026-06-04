#!/usr/bin/env python3
"""
extract_slots.py — extract slot representations from a trained VideoSAUR checkpoint
and cache them to disk for fast C-JEPA training (offline mode).

Cache layout written:
    <out_dir>/<task_name>/<demo_key>_slots.npy   shape (T, N, D)  float32

This matches what LiberoSlotDataset (src/data/slot_dataset.py) expects.

Usage:
    python scripts/extract_slots.py \
        --ckpt checkpoints/videosaur_libero/step_0100000.pt \
        --cfg  configs/train/videosaur_libero.yaml \
        --out  slot_cache/libero100_videosaur

    # Dry run — print shapes for first 3 trajectories, write nothing
    python scripts/extract_slots.py --ckpt ... --dry_run
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from src.data.libero100_dataset import find_libero100_demos
from src.data.trajectory_split import build_trajectory_index
from src.models.videosaur_world_model import VideoSAURWorldModel

_CAM_KEYS = {
    "agentview": ["agentview_rgb", "agentview_image"],
    "hand":      ["eye_in_hand_rgb", "robot0_eye_in_hand_image"],
}


# ── Frame loading ─────────────────────────────────────────────────────────────

def load_trajectory_frames(
    hdf5_path: str,
    demo_key:  str,
    camera:    str,
    image_size: int,
) -> torch.Tensor:
    """Load all frames for one trajectory. Returns (T, 3, H, W) float [0,1]."""
    cam_candidates = _CAM_KEYS.get(camera, [camera])
    with h5py.File(hdf5_path, "r") as f:
        obs = f["data"][demo_key]["obs"]
        cam_key = next((c for c in cam_candidates if c in obs), None)
        if cam_key is None:
            raise KeyError(
                f"No camera key for '{camera}'. Available: {list(obs.keys())}"
            )
        raw = obs[cam_key][:]  # (T, H, W, 3) uint8

    raw = raw[:, ::-1].copy()  # flip vertical (OpenGL convention)
    t = torch.from_numpy(raw.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    H, W = t.shape[-2:]
    if H != image_size or W != image_size:
        t = F.interpolate(t, size=(image_size, image_size),
                          mode="bilinear", align_corners=False)
    return t  # (T, 3, H, W)


# ── Slot extraction ───────────────────────────────────────────────────────────

@torch.no_grad()
def extract_slots_for_trajectory(
    model:      VideoSAURWorldModel,
    hdf5_path:  str,
    demo_key:   str,
    camera:     str,
    image_size: int,
    chunk_size: int,
    device:     str,
) -> np.ndarray:
    """
    Run the model recurrently over one full trajectory.
    Returns (T, N, D) float32 numpy array.
    """
    frames = load_trajectory_frames(hdf5_path, demo_key, camera, image_size)
    T = frames.shape[0]

    all_slots = []
    prev_slots = None

    for start in range(0, T, chunk_size):
        chunk = frames[start: start + chunk_size]          # (t, 3, H, W)
        x = chunk.unsqueeze(0).to(device)                  # (1, t, 3, H, W)
        slots, _, _ = model.encode_recurrent(x, prev_slots)
        # slots: (1, t, N, D)
        prev_slots = slots[:, -1].detach()
        all_slots.append(slots.squeeze(0).cpu())           # (t, N, D)

    return torch.cat(all_slots, dim=0).numpy().astype(np.float32)  # (T, N, D)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Extract VideoSAUR slots for C-JEPA")
    parser.add_argument("--ckpt",       required=True,  help="VideoSAUR checkpoint .pt")
    parser.add_argument("--cfg",        default="configs/train/videosaur_libero.yaml")
    parser.add_argument("--out",        default="slot_cache/libero100_videosaur",
                        help="Output directory for .npy slot files")
    parser.add_argument("--libero_root", default=None)
    parser.add_argument("--camera",     default=None,   help="Override config camera")
    parser.add_argument("--chunk_size", type=int, default=20,
                        help="Frames per chunk (controls GPU memory)")
    parser.add_argument("--device",     default="cuda")
    parser.add_argument("--dry_run",    action="store_true",
                        help="Print shapes for first 3 trajectories, write nothing")
    parser.add_argument("--skip_existing", action="store_true", default=True,
                        help="Skip trajectories whose .npy already exists (default: True)")
    args = parser.parse_args()

    cfg = OmegaConf.load(args.cfg)
    device = args.device if torch.cuda.is_available() else "cpu"
    camera = args.camera or cfg.data.camera
    image_size = cfg.data.image_size

    # ── Load model ──
    model = VideoSAURWorldModel.from_config(cfg).to(device)
    ckpt  = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(VideoSAURWorldModel.remap_state_dict(ckpt["model"]))
    model.eval()
    step = ckpt.get("step", "?")
    print(f"Loaded VideoSAUR checkpoint: {args.ckpt}  (step {step})")
    print(f"  num_slots={model.num_slots}  slot_dim={model.slot_dim}")

    # ── Discover trajectories ──
    libero_root = (
        args.libero_root
        or cfg.data.get("libero_root")
        or os.environ.get("LIBERO_DATASETS_DIR")
    )
    if libero_root is None:
        raise ValueError("Provide --libero_root or set LIBERO_DATASETS_DIR")

    demo_files = find_libero100_demos(libero_root)
    trajectories = build_trajectory_index(demo_files)
    print(f"Found {len(trajectories)} trajectories across {len(demo_files)} tasks")

    if args.dry_run:
        trajectories = trajectories[:3]

    out_root = Path(args.out)
    n_done = 0
    n_skip = 0
    n_fail = 0

    for i, traj in enumerate(trajectories):
        task_name = traj["task_name"]
        demo_key  = traj["demo_key"]
        hdf5_path = traj["hdf5_path"]

        out_path = out_root / task_name / f"{demo_key}_slots.npy"

        if args.skip_existing and out_path.exists() and not args.dry_run:
            n_skip += 1
            continue

        try:
            slots = extract_slots_for_trajectory(
                model, hdf5_path, demo_key, camera, image_size,
                chunk_size=args.chunk_size, device=device,
            )
            # slots: (T, N, D)

            if args.dry_run:
                print(f"  [{i}] {task_name}/{demo_key}: slots={slots.shape}  "
                      f"T_frames={traj['T_frames']}")
            else:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(out_path, slots)
                n_done += 1

            if (i + 1) % 100 == 0 and not args.dry_run:
                print(f"  [{i+1}/{len(trajectories)}] done={n_done} skip={n_skip} fail={n_fail}")

        except Exception as e:
            print(f"  [WARN] {task_name}/{demo_key}: {e}")
            n_fail += 1

    if not args.dry_run:
        print(f"\nExtraction complete: {n_done} written, {n_skip} skipped, {n_fail} failed")
        print(f"Slot cache → {out_root}")
        print(f"\nTo train C-JEPA with these slots:")
        print(f"  python scripts/train_cjepa_libero.py \\")
        print(f"      --mode offline \\")
        print(f"      --slot_cache_dir {out_root}")


if __name__ == "__main__":
    main()
