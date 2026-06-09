#!/usr/bin/env python3
"""
diag_action_encoder_grad.py — Two diagnostics for action encoder training:

1. WEIGHT DRIFT  (no data needed)
   Load every checkpoint in a directory and track the L2 norm of each
   action_encoder layer over training.  If a layer's norm barely moves
   from step 0 → step 100k, it received almost no gradient signal.

2. LIVE GRADIENT  (needs LIBERO data)
   Load the final checkpoint, run one real training batch, and compare
   the gradient magnitudes on action_encoder vs. the slot transformer.
   A ratio << 1 means the action branch is being starved of gradients.

Usage:
    # Weight drift only (fast, no data needed):
    python scripts/diag_action_encoder_grad.py \\
        --ckpt_dir checkpoints/cjepa_libero_v6b_r2 \\
        --cfg      configs/train/train_cjepa_libero_v6b.yaml

    # Weight drift + live gradient (needs LIBERO data):
    python scripts/diag_action_encoder_grad.py \\
        --ckpt_dir checkpoints/cjepa_libero_v6b_r2 \\
        --cfg      configs/train/train_cjepa_libero_v6b.yaml \\
        --live_grad
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from src.models.cjepa_predictor_adapter import RoboJEPAPredictor


# ── Helpers ───────────────────────────────────────────────────────────────────

def param_l2(state_dict: dict, prefix: str) -> float:
    """L2 norm of all parameters whose key starts with prefix."""
    vecs = [v.float().reshape(-1) for k, v in state_dict.items()
            if k.startswith(prefix)]
    if not vecs:
        return float("nan")
    return torch.cat(vecs).norm().item()


def grad_l2(model: torch.nn.Module, prefix: str) -> float:
    """L2 norm of gradients for all parameters whose name starts with prefix."""
    grads = []
    for name, p in model.named_parameters():
        if name.startswith(prefix) and p.grad is not None:
            grads.append(p.grad.float().reshape(-1))
    if not grads:
        return float("nan")
    return torch.cat(grads).norm().item()


# ── Diagnostic 1: weight drift ────────────────────────────────────────────────

def diag_weight_drift(ckpt_dir: Path):
    ckpts = sorted(ckpt_dir.glob("ckpt_step*.pt"))
    if len(ckpts) < 2:
        print("[weight drift] Need at least 2 checkpoints. Skipping.")
        return

    print(f"\n{'='*72}")
    print(f"WEIGHT DRIFT  ({len(ckpts)} checkpoints in {ckpt_dir.name})")
    print(f"L2 norm of each action_encoder sub-layer vs. step")
    print(f"{'='*72}")

    # Sub-layer keys we care about (relative to 'action_encoder.')
    sub_keys = [
        "net.0",   # Linear(action_dim → slot_dim)
        "net.1",   # LayerNorm
        "net.3",   # Linear(slot_dim → slot_dim)
    ]

    steps, rows = [], {k: [] for k in sub_keys}

    for ckpt_path in ckpts:
        step_str = ckpt_path.stem.replace("ckpt_step", "")
        step     = int(step_str)
        state    = torch.load(ckpt_path, map_location="cpu")
        sd       = state.get("predictor", state)   # some ckpts wrap under "predictor"
        steps.append(step)
        for sk in sub_keys:
            rows[sk].append(param_l2(sd, f"action_encoder.{sk}"))

    # Print table
    header = f"{'Step':>10}" + "".join(f"  {sk:>14}" for sk in sub_keys)
    print(header)
    print("-" * len(header))
    for i, step in enumerate(steps):
        row = f"{step:>10}" + "".join(f"  {rows[sk][i]:>14.6f}" for sk in sub_keys)
        print(row)

    # Summary: total drift from first to last checkpoint
    print()
    for sk in sub_keys:
        v0, vf = rows[sk][0], rows[sk][-1]
        delta  = vf - v0
        pct    = (delta / max(v0, 1e-8)) * 100
        verdict = "✓ trained" if abs(pct) > 5 else "✗ barely moved"
        print(f"  action_encoder.{sk}: {v0:.6f} → {vf:.6f}  ({delta:+.6f}, {pct:+.1f}%)  {verdict}")

    # Also compare action_encoder drift to predictor transformer drift
    sd0 = torch.load(ckpts[0],  map_location="cpu").get("predictor",
          torch.load(ckpts[0],  map_location="cpu"))
    sdf = torch.load(ckpts[-1], map_location="cpu").get("predictor",
          torch.load(ckpts[-1], map_location="cpu"))

    ae_drift  = abs(param_l2(sdf, "action_encoder") - param_l2(sd0, "action_encoder"))
    xfm_drift = abs(param_l2(sdf, "predictor")      - param_l2(sd0, "predictor"))
    print(f"\n  action_encoder total drift : {ae_drift:.4f}")
    print(f"  predictor (transformer) drift : {xfm_drift:.4f}")
    if xfm_drift > 0:
        ratio = ae_drift / xfm_drift
        print(f"  ratio (action / transformer) : {ratio:.4f}")
        if ratio < 0.05:
            print("  ✗ Action encoder trained ~{:.0f}× less than transformer".format(
                1 / max(ratio, 1e-9)))
        else:
            print("  ✓ Action encoder received comparable gradient to transformer")


# ── Diagnostic 2: live gradient ───────────────────────────────────────────────

def diag_live_gradient(ckpt_dir: Path, cfg):
    import os
    import h5py
    from src.models.videosaur_world_model import VideoSAURWorldModel
    from src.data.libero100_dataset import find_libero100_demos, LIBERO100Dataset as Libero100Dataset

    device     = "cuda" if torch.cuda.is_available() else "cpu"
    T_h        = cfg.predictor.history_frames
    action_dim = cfg.predictor.action_dim
    image_size = cfg.data.image_size
    frameskip  = cfg.data.get("frameskip", 1)

    final_ckpt = sorted(ckpt_dir.glob("ckpt_step*.pt"))[-1]
    print(f"\n{'='*72}")
    print(f"LIVE GRADIENT  (checkpoint: {final_ckpt.name})")
    print(f"{'='*72}")

    # Load VideoSAUR
    vs_cfg   = OmegaConf.to_container(cfg, resolve=True)
    vs_model = VideoSAURWorldModel.from_config(vs_cfg).to(device)
    vs_ckpt  = torch.load(str(cfg.slot_encoder.checkpoint_path), map_location=device)
    vs_model.load_state_dict(VideoSAURWorldModel.remap_state_dict(vs_ckpt["model"]))
    vs_model.eval()
    for p in vs_model.parameters():
        p.requires_grad_(False)

    # Load predictor (trainable)
    pred_cfg  = OmegaConf.to_container(cfg.predictor, resolve=True)
    predictor = RoboJEPAPredictor(**pred_cfg).to(device)
    state     = torch.load(str(final_ckpt), map_location=device)
    predictor.load_state_dict(state["predictor"])
    predictor.train()

    # Build a single batch from real data
    libero_root = cfg.data.get("libero_root") or os.environ.get("LIBERO_DATASETS_DIR")
    demo_files  = find_libero100_demos(libero_root)
    dataset = Libero100Dataset(
        demo_files=demo_files,
        history_frames=T_h,
        pred_frames=cfg.predictor.pred_frames,
        frameskip=frameskip,
        camera=cfg.data.camera,
        image_size=image_size,
        normalize_actions=True,
        max_demos_per_task=1,
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=True,
                                         num_workers=0)
    batch = next(iter(loader))

    frames  = batch["frames"].to(device)    # (B, T_total, 3, H, W)
    actions = batch["actions"].to(device)   # (B, T_total-1, A)
    proprio = batch.get("proprio")
    if proprio is not None:
        proprio = proprio.to(device)        # (B, T_total, P)

    # Encode full clip in one pass (matches training exactly)
    with torch.no_grad():
        all_slots, _, _ = vs_model.encode_recurrent(frames)   # (B, T_total, N, D)

    context_slots   = all_slots[:, :T_h]   # (B, T_h, N, D)
    target_slots    = all_slots             # (B, T_total, N, D)
    context_actions = actions[:, :T_h]     # (B, T_h, A)
    context_proprio = proprio[:, :T_h] if proprio is not None else None

    # Forward + backward
    predictor.zero_grad()
    loss, _ = predictor.training_step(
        context_slots, target_slots,
        actions=context_actions,
        proprio=context_proprio,
    )
    loss.backward()

    # Measure gradient norms
    groups = {
        "action_encoder":    grad_l2(predictor, "action_encoder"),
        "proprio_encoder":   grad_l2(predictor, "proprio_encoder"),
        "predictor.transformer": grad_l2(predictor, "predictor.transformer"),
        "predictor.input_proj":  grad_l2(predictor, "predictor.input_proj"),
    }

    print(f"  Loss: {loss.item():.6f}")
    print(f"\n  Gradient L2 norms:")
    max_g = max((v for v in groups.values() if not np.isnan(v)), default=1.0)
    for name, gn in groups.items():
        bar = "█" * int(30 * gn / max(max_g, 1e-8))
        print(f"  {name:35s}  {gn:10.6f}  {bar}")

    ae_g  = groups["action_encoder"]
    xfm_g = groups["predictor.transformer"]
    if not np.isnan(ae_g) and not np.isnan(xfm_g) and xfm_g > 0:
        ratio = ae_g / xfm_g
        print(f"\n  action_encoder / transformer grad ratio: {ratio:.4f}")
        if ratio < 0.01:
            print("  ✗ Action encoder gets < 1% of transformer gradient — effectively frozen")
        elif ratio < 0.1:
            print("  ~ Action encoder gets weak gradient relative to transformer")
        else:
            print("  ✓ Action encoder gets healthy gradient")
    print()


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt_dir",  required=True, type=Path)
    p.add_argument("--cfg",       required=True)
    p.add_argument("--live_grad", action="store_true",
                   help="Also run live gradient diagnostic (needs LIBERO data)")
    args = p.parse_args()

    cfg = OmegaConf.load(args.cfg)

    diag_weight_drift(args.ckpt_dir)

    if args.live_grad:
        diag_live_gradient(args.ckpt_dir, cfg)


if __name__ == "__main__":
    main()
