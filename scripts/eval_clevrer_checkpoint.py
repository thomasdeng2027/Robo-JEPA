#!/usr/bin/env python3
"""
eval_clevrer_checkpoint.py — download a pretrained VideoSAUR checkpoint from
HuggingFace and run it on 10 CLEVRER examples, saving slot-mask PNGs and GIFs.

Usage:
    python scripts/eval_clevrer_checkpoint.py \
        --clevrer data/clevrer \
        --frames  data/clevrer_frames \
        --ckpt    https://huggingface.co/HazelNam/CJEPA/resolve/main/clevrer_videosaur_model.ckpt \
        --out     outputs/clevrer_eval \
        --n       10

The checkpoint is cached locally on first run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import numpy as np

from src.data.clevrer_dataset import find_clevrer_videos, CLEVRERClipDataset
from src.models.videosaur_world_model import VideoSAURWorldModel
from src.utils.videosaur_visualizer import VideoSAURVisualizer


# ── Checkpoint download ───────────────────────────────────────────────────────

def fetch_checkpoint(url_or_path: str, cache_dir: Path) -> Path:
    """
    Return a local Path to the checkpoint.
    If url_or_path is a local file, return it directly.
    If it is an http(s) URL, download to cache_dir and return the cached path.
    """
    p = Path(url_or_path)
    if p.exists():
        return p

    cache_dir.mkdir(parents=True, exist_ok=True)
    filename  = url_or_path.split("/")[-1]
    dest      = cache_dir / filename

    if dest.exists():
        print(f"[ckpt] Using cached checkpoint: {dest}")
        return dest

    print(f"[ckpt] Downloading {url_or_path} → {dest}")
    try:
        import urllib.request
        def _progress(block, block_size, total):
            if total > 0:
                pct = 100 * block * block_size / total
                print(f"\r  {min(pct, 100):.1f}%", end="", flush=True)
        urllib.request.urlretrieve(url_or_path, dest, reporthook=_progress)
        print()
    except Exception as e:
        if dest.exists():
            dest.unlink()
        raise RuntimeError(f"Download failed: {e}") from e

    return dest


# ── Checkpoint key remapping ──────────────────────────────────────────────────

import re

def _remap_transformer_block(rest: str) -> str:
    """
    Map within a blocks.N.* subtree:
      self_attn.qkv.weight  → attn.in_proj_weight   (fused QKV → PyTorch MHA format)
      self_attn.out_proj.*  → attn.out_proj.*
      linear1.*             → ff.0.*
      linear2.*             → ff.2.*
      norm1/norm2.*         → unchanged
    """
    rest = re.sub(r"(blocks\.\d+\.)self_attn\.qkv\.weight$",
                  r"\1attn.in_proj_weight", rest)
    rest = re.sub(r"(blocks\.\d+\.)self_attn\.qkv\.bias$",
                  r"\1attn.in_proj_bias", rest)
    rest = re.sub(r"(blocks\.\d+\.)self_attn\.out_proj\.",
                  r"\1attn.out_proj.", rest)
    rest = re.sub(r"(blocks\.\d+\.)linear1\.",
                  r"\1ff.0.", rest)
    rest = re.sub(r"(blocks\.\d+\.)linear2\.",
                  r"\1ff.2.", rest)
    return rest


def remap_cjepa_state_dict(raw: dict) -> dict:
    """
    Remap the C-JEPA / VideoSAUR PyTorch-Lightning state_dict keys
    to our VideoSAURWorldModel parameter names.

    Checkpoint namespace → our namespace:
      initializer.*                              → initializer.*
      encoder.module.backbone.*                  → dino.*
      encoder.module.output_transform.layers.*   → proj.*
      processor.module.corrector.*               → latent_processor.corrector.*
      processor.module.predictor.blocks.*        → latent_processor.predictor.blocks.*
                                                   (+ transformer block remapping)
      decoder.module.pos_emb                     → decoder.pos_emb
      decoder.module.allocator.blocks.*          → decoder.allocator.blocks.*
                                                   (+ transformer block remapping)
      decoder.module.{rest}                      → decoder.{rest}
    """
    out = {}
    for k, v in raw.items():

        if k.startswith("initializer."):
            out[k] = v

        elif k.startswith("encoder.module.backbone."):
            out["dino." + k[len("encoder.module.backbone."):]] = v

        elif k.startswith("encoder.module.output_transform.layers."):
            # MLP stores in self.layers = nn.Sequential → same indices as our self.proj
            out["proj." + k[len("encoder.module.output_transform.layers."):]] = v

        elif k.startswith("processor.module.corrector."):
            out["latent_processor.corrector." + k[len("processor.module.corrector."):]] = v

        elif k.startswith("processor.module.predictor."):
            rest = k[len("processor.module.predictor."):]
            out["latent_processor.predictor." + _remap_transformer_block(rest)] = v

        elif k.startswith("decoder.module.allocator."):
            rest = k[len("decoder.module.allocator."):]
            out["decoder.allocator." + _remap_transformer_block(rest)] = v

        elif k.startswith("decoder.module."):
            out["decoder." + k[len("decoder.module."):]] = v

        # else: skip (optimizer states, etc. — not model weights)

    return out


# ── Checkpoint loading ────────────────────────────────────────────────────────

def load_model_from_checkpoint(ckpt_path: Path, device: str) -> VideoSAURWorldModel:
    """
    Build a VideoSAURWorldModel with CLEVRER config and load weights from a
    C-JEPA / original VideoSAUR PyTorch-Lightning checkpoint.
    """
    print(f"[model] Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")

    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        raw_sd = ckpt["state_dict"]
        step = ckpt.get("global_step", "?")
        print(f"[model] PyTorch-Lightning checkpoint — global_step={step}")
    elif isinstance(ckpt, dict) and "model" in ckpt:
        raw_sd = ckpt["model"]
        print(f"[model] Found 'model' key — step={ckpt.get('step', '?')}")
    else:
        raw_sd = ckpt
        print("[model] Treating checkpoint as raw state_dict")

    state_dict = remap_cjepa_state_dict(raw_sd)
    print(f"[model] Remapped {len(raw_sd)} → {len(state_dict)} keys")

    # Build model with default CLEVRER paper settings
    model = VideoSAURWorldModel(
        num_slots           = 7,
        slot_dim            = 128,
        dino_model          = "facebook/dinov2-small",
        n_iters             = 2,
        first_step_n_iters  = 3,
        predictor_blocks    = 1,
        predictor_heads     = 4,
        allocator_blocks    = 3,
        allocator_heads     = 4,
        renderer_dim        = 1024,
        renderer_hidden     = [1024, 1024],
        image_size          = 196,
        timesim_weight      = 0.3,
        timesim_temperature = 0.15,
        timesim_threshold   = 0.0,
    )

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    # Filter out expected mismatches (in_proj_bias exists in nn.MHA but not in checkpoint)
    missing_real    = [k for k in missing    if "in_proj_bias" not in k]
    unexpected_real = [k for k in unexpected if "in_proj_bias" not in k]
    if missing_real:
        print(f"[model] Missing keys ({len(missing_real)}): {missing_real[:8]}")
    if unexpected_real:
        print(f"[model] Unexpected keys ({len(unexpected_real)}): {unexpected_real[:8]}")
    n_loaded = len(state_dict) - len(unexpected_real)
    print(f"[model] Loaded {n_loaded}/{len(state_dict)} tensors successfully.")

    model = model.to(device)
    model.eval()
    return model


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Eval VideoSAUR on 10 CLEVRER clips")
    parser.add_argument("--clevrer", default="data/clevrer",
                        help="CLEVRER root dir")
    parser.add_argument("--frames",  default="data/clevrer_frames",
                        help="Pre-extracted JPEG frames root (optional but fast)")
    parser.add_argument("--ckpt",
                        default="https://huggingface.co/HazelNam/CJEPA/resolve/main/clevrer_videosaur_model.ckpt",
                        help="Path or URL to checkpoint")
    parser.add_argument("--out",     default="outputs/clevrer_eval",
                        help="Output directory for visualizations")
    parser.add_argument("--n",       type=int, default=10,
                        help="Number of examples to run")
    parser.add_argument("--clip-len",    type=int, default=6)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument("--device",  default=None,
                        help="cuda / cpu (auto-detect if omitted)")
    parser.add_argument("--split",   default="val", choices=["train", "val"],
                        help="Which split to sample examples from")
    parser.add_argument("--seed",    type=int, default=0)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[eval] device={device}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download / locate checkpoint
    cache_dir = Path(".cache/checkpoints")
    ckpt_path = fetch_checkpoint(args.ckpt, cache_dir)

    # 2. Build + load model
    model = load_model_from_checkpoint(ckpt_path, device)

    # 3. Build dataset (val split by default; fixed clips for reproducibility)
    IMAGE_SIZE = 196
    PATCH_SIZE = 14
    patch_h = IMAGE_SIZE // PATCH_SIZE  # 14
    patch_w = IMAGE_SIZE // PATCH_SIZE  # 14

    frames_dir = Path(args.frames) if Path(args.frames).exists() else None
    if frames_dir is None:
        print(f"[data] frames dir not found ({args.frames}), falling back to mp4 (slow)")

    train_paths, val_paths = find_clevrer_videos(args.clevrer)
    paths = val_paths if args.split == "val" else train_paths

    rng = np.random.default_rng(args.seed)
    chosen = rng.choice(len(paths), size=min(args.n, len(paths)), replace=False)
    chosen_paths = [paths[i] for i in sorted(chosen)]
    print(f"[data] Sampled {len(chosen_paths)} {args.split} videos")

    dataset = CLEVRERClipDataset(
        video_paths  = chosen_paths,
        frames_dir   = frames_dir,
        clip_len     = args.clip_len,
        frame_stride = args.frame_stride,
        image_size   = IMAGE_SIZE,
        random_clips = False,
        seed         = args.seed,
    )

    # 4. Visualizer
    viz = VideoSAURVisualizer(
        run_dir    = out_dir,
        num_slots  = 7,
        patch_h    = patch_h,
        patch_w    = patch_w,
        image_size = IMAGE_SIZE,
    )

    # 5. Run inference on each example
    print(f"\n[eval] Running {len(dataset)} examples → {out_dir}\n")

    for idx in range(len(dataset)):
        sample = dataset[idx]
        frames = sample["frames"].unsqueeze(0).to(device)  # (1, T, 3, H, W)

        with torch.no_grad():
            out = model(frames)

        attn   = out["attn"][0].cpu()    # (T, N, P)
        frames_cpu = frames[0].cpu()     # (T, 3, H, W)

        loss       = out["loss"].item()
        loss_fr    = out["loss_featrec"].item()
        loss_ts    = out["loss_timesim"].item()

        stem = Path(sample["video_path"]).stem
        print(f"  [{idx+1:02d}/{len(dataset)}] {stem}  "
              f"loss={loss:.4f}  featrec={loss_fr:.4f}  timesim={loss_ts:.4f}")

        # Save slot-mask PNG
        png_path = viz.save_slot_masks(frames_cpu, attn, step=idx, tag=stem)

        # Save animated GIF
        gif_path = viz.save_gif(frames_cpu, attn, step=idx, tag=stem)

        print(f"             → {png_path.name}  |  {gif_path.name}")

    print(f"\n[eval] Done. Outputs in {out_dir}/")


if __name__ == "__main__":
    main()
