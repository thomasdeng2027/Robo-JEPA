#!/usr/bin/env python3
"""
extract_pusht_slots.py — Extract VideoSAUR slot embeddings + action/proprio/state meta
from Push-T expert demonstration videos.

Mirrors cjepa/dataset/pusht/extract_meta_pkl.py + extract_videosaur.py but operates
entirely from the data layout in this repo (HuggingFace arrow files + mp4 videos).

Output directory layout:
    output_dir/
        slots.pkl                        — {'train': {'0_pixels.mp4': (T,N,D)}, 'val': {...}}
        pusht_expert_action_meta.pkl     — {'train': {'0_pixels.mp4': (T,2)}, 'val': {...}}
        pusht_expert_proprio_meta.pkl    — {'train': {'0_pixels.mp4': (T,4)}, 'val': {...}}
        pusht_expert_state_meta.pkl      — {'train': {'0_pixels.mp4': (T,5)}, 'val': {...}}

These four files are exactly what train_causalwm_AP_node_pusht_slot.py expects.

Usage:
    python scripts/extract_pusht_slots.py \\
        --pusht_root  data/pusht \\
        --checkpoint  checkpoints/videosaur_pusht/step_0100000.pt \\
        --config      configs/train/videosaur_pusht.yaml \\
        --output      data/pusht_slots

Optional flags:
    --chunk_size  16      # frames per forward pass (reduce if OOM)
    --device      cuda
    --splits      train val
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


# ── Video loading (same as extract_clevrer_slots.py) ──────────────────────────

def preprocess_frames(frames: np.ndarray, image_size: int) -> torch.Tensor:
    """(T, H, W, 3) uint8 → (1, T, 3, H, W) float32 ImageNet-normalized."""
    import torch.nn.functional as F

    t = torch.from_numpy(frames.astype(np.float32) / 255.0)  # (T, H, W, 3)
    t = t.permute(0, 3, 1, 2)                                  # (T, 3, H, W)
    if t.shape[-2] != image_size or t.shape[-1] != image_size:
        t = F.interpolate(t, size=(image_size, image_size),
                          mode="bicubic", align_corners=False)
        t = t.clamp(0.0, 1.0)
    mean = t.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std  = t.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return ((t - mean) / std).unsqueeze(0)   # (1, T, 3, H, W)


def load_video_frames(video_path: Path, image_size: int) -> np.ndarray | None:
    """Decode all frames from an mp4. Returns (T, H, W, 3) uint8 RGB or None."""
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ret, frm = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frm, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames) if frames else None


@torch.no_grad()
def extract_slots_for_video(
    model:      VideoSAURSlotEncoder,
    video_path: Path,
    device:     str,
    image_size: int,
    chunk_size: int = 16,
) -> np.ndarray | None:
    """Extract slot embeddings for a single video. Returns (T, N, D) or None."""
    raw = load_video_frames(video_path, image_size)
    if raw is None:
        return None
    T = raw.shape[0]
    chunks = []
    for start in range(0, T, chunk_size):
        end   = min(start + chunk_size, T)
        chunk = preprocess_frames(raw[start:end], image_size).to(device)
        slots = model(chunk)          # (1, t, N, D)
        chunks.append(slots[0].cpu().numpy())
    return np.concatenate(chunks, axis=0)   # (T, N, D)


# ── Meta extraction from HuggingFace arrow files ──────────────────────────────

def read_arrow_meta(arrow_path: Path) -> dict:
    """
    Read episode_idx, step_idx, action, proprio, state from a HuggingFace arrow file.
    Returns dict keyed by episode_idx → list-of-rows (sorted by step_idx).

    Uses pyarrow (no HuggingFace `datasets` library required).
    """
    try:
        import pyarrow as pa
        reader = pa.ipc.open_file(str(arrow_path))
        table  = reader.read_all()
    except ImportError:
        raise ImportError(
            "pyarrow is required to read the HuggingFace arrow files.\n"
            "Install it with:  pip install pyarrow"
        )

    episodes: dict[int, list[dict]] = {}
    n_rows = table.num_rows
    ep_col     = table.column("episode_idx").to_pylist()
    step_col   = table.column("step_idx").to_pylist()
    action_col = table.column("action").to_pylist()
    proprio_col = table.column("proprio").to_pylist()
    state_col  = table.column("state").to_pylist()

    for i in range(n_rows):
        ep   = int(ep_col[i])
        step = int(step_col[i])
        row  = {
            "step":    step,
            "action":  np.array(action_col[i], dtype=np.float32),
            "proprio": np.array(proprio_col[i], dtype=np.float32),
            "state":   np.array(state_col[i],   dtype=np.float32),
        }
        episodes.setdefault(ep, []).append(row)

    # Sort each episode by step_idx
    for ep in episodes:
        episodes[ep].sort(key=lambda r: r["step"])

    return episodes


def build_meta_dicts(
    episodes: dict[int, list[dict]],
    slot_keys: list[str],
) -> tuple[dict, dict, dict]:
    """
    Build action/proprio/state dicts matching the slot pkl key format.

    slot_keys: list of keys from the slots dict (e.g. ['0_pixels.mp4', ...])
    Returns: (action_dict, proprio_dict, state_dict)
    Each maps key → ndarray(T, dim).
    """
    action_dict  = {}
    proprio_dict = {}
    state_dict   = {}

    for key in slot_keys:
        # key is like "0_pixels.mp4" — episode index is the leading number
        ep_idx = int(key.split("_pixels")[0])
        rows   = episodes.get(ep_idx, [])
        if not rows:
            # No meta for this episode — emit zeros matching the slot length
            # (will be overwritten if rows exist; zeros are a safe fallback)
            continue
        T = len(rows)
        action_dict[key]  = np.stack([r["action"]  for r in rows])  # (T, action_dim)
        proprio_dict[key] = np.stack([r["proprio"]  for r in rows])  # (T, proprio_dim)
        state_dict[key]   = np.stack([r["state"]    for r in rows])  # (T, state_dim)

    return action_dict, proprio_dict, state_dict


# ── Main ──────────────────────────────────────────────────────────────────────

def process_split(
    split:      str,
    pusht_root: Path,
    model:      VideoSAURSlotEncoder,
    device:     str,
    image_size: int,
    chunk_size: int,
) -> tuple[dict, dict, dict, dict]:
    """
    Process one split (train or val).
    Returns (slots_dict, action_dict, proprio_dict, state_dict) — all keyed by
    "{episode_idx}_pixels.mp4".
    """
    video_dir  = pusht_root / f"pusht_expert_{split}" / "videos"
    arrow_path = pusht_root / f"pusht_expert_{split}" / "data-00000-of-00001.arrow"

    if not video_dir.exists():
        print(f"  [WARN] Video dir not found: {video_dir} — skipping split {split!r}")
        return {}, {}, {}, {}

    video_paths = sorted(
        video_dir.glob("*.mp4"),
        key=lambda p: int("".join(filter(str.isdigit, p.stem)) or "0"),
    )
    print(f"\n[{split}] {len(video_paths)} videos in {video_dir}")

    # ── 1. Extract slots ───────────────────────────────────────────────────────
    slots_dict: dict[str, np.ndarray] = {}
    t0 = time.time()
    for i, vp in enumerate(video_paths):
        slots = extract_slots_for_video(model, vp, device, image_size, chunk_size)
        if slots is None:
            print(f"  [{i+1}/{len(video_paths)}] SKIP: {vp.name} (load failed)")
            continue
        slots_dict[vp.name] = slots
        if (i + 1) % 500 == 0 or (i + 1) == len(video_paths):
            elapsed = time.time() - t0
            fps     = (i + 1) / max(elapsed, 1e-6)
            print(f"  [{i+1}/{len(video_paths)}]  {fps:.1f} vid/s  "
                  f"last: {vp.name} → {slots.shape}")

    print(f"[{split}] Slot extraction done in {time.time()-t0:.0f}s  "
          f"({len(slots_dict)}/{len(video_paths)} videos)")

    # ── 2. Extract action/proprio/state meta ──────────────────────────────────
    if not arrow_path.exists():
        print(f"  [WARN] Arrow file not found: {arrow_path} — meta pkl will be empty")
        return slots_dict, {}, {}, {}

    print(f"[{split}] Reading meta from {arrow_path} …")
    episodes = read_arrow_meta(arrow_path)
    action_dict, proprio_dict, state_dict = build_meta_dicts(
        episodes, list(slots_dict.keys())
    )
    print(f"[{split}] Meta extracted: "
          f"{len(action_dict)} episodes with action/proprio/state")

    return slots_dict, action_dict, proprio_dict, state_dict


def main():
    parser = argparse.ArgumentParser(
        description="Extract VideoSAUR slots + meta pkl from Push-T expert demos")
    parser.add_argument("--pusht_root",  default="data/pusht",
                        help="Root dir containing pusht_expert_train/ and pusht_expert_val/")
    parser.add_argument("--checkpoint",  required=True,
                        help="VideoSAUR checkpoint .pt file")
    parser.add_argument("--config",      default="configs/train/videosaur_pusht.yaml",
                        help="VideoSAUR model config YAML")
    parser.add_argument("--output",      default="data/pusht_slots",
                        help="Output directory for slots.pkl and meta pkl files")
    parser.add_argument("--splits",      nargs="+", default=["train", "val"])
    parser.add_argument("--chunk_size",  type=int, default=16,
                        help="Frames per forward pass (reduce if OOM)")
    parser.add_argument("--device",      default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load VideoSAUR model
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
        "image_size":         cfg.model.get("image_size", 224),
    }
    model = build_slot_encoder(enc_cfg).to(device)
    model.eval()
    print(f"Loaded VideoSAUR: {enc_cfg['num_slots']} slots × {enc_cfg['slot_dim']}d "
          f"@ {enc_cfg['image_size']}px")

    pusht_root = Path(args.pusht_root).expanduser()
    out_dir    = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_slots   = {}
    all_action  = {}
    all_proprio = {}
    all_state   = {}

    for split in args.splits:
        sd, ad, pd, std = process_split(
            split, pusht_root, model, device,
            image_size=enc_cfg["image_size"],
            chunk_size=args.chunk_size,
        )
        all_slots[split]   = sd
        all_action[split]  = ad
        all_proprio[split] = pd
        all_state[split]   = std

    # ── Save ──────────────────────────────────────────────────────────────────
    def _save(obj, path: Path, label: str):
        with open(path, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        total = sum(len(v) for v in obj.values())
        print(f"  Saved {label}: {path}  ({total} episodes total)")

    print(f"\nSaving to {out_dir} …")
    _save(all_slots,   out_dir / "slots.pkl",                    "slots")
    _save(all_action,  out_dir / "pusht_expert_action_meta.pkl", "action meta")
    _save(all_proprio, out_dir / "pusht_expert_proprio_meta.pkl","proprio meta")
    _save(all_state,   out_dir / "pusht_expert_state_meta.pkl",  "state meta")

    print("\nDone. Pass these paths to train_causalwm_AP_node_pusht_slot.py:")
    print(f"  embedding_dir = {out_dir / 'slots.pkl'}")
    print(f"  action_dir    = {out_dir / 'pusht_expert_action_meta.pkl'}")
    print(f"  proprio_dir   = {out_dir / 'pusht_expert_proprio_meta.pkl'}")
    print(f"  state_dir     = {out_dir / 'pusht_expert_state_meta.pkl'}")


if __name__ == "__main__":
    main()
