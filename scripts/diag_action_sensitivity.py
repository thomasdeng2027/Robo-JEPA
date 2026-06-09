#!/usr/bin/env python3
"""
diag_action_sensitivity.py — Diagnose whether the C-JEPA predictor is
actually action-conditioned.

For each test trajectory we:
  1. Load the first T_h + H frames from the demo HDF5.
  2. Encode them with VideoSAUR to get GT slots.
  3. Seed the predictor with the first T_h frames as context (demo actions).
  4. Roll out H steps under four conditions:
       (a) GT demo actions          — upper bound
       (b) Zero actions             — baseline: "no signal"
       (c) Negated demo actions     — should diverge if model is action-sensitive
       (d) Random actions (×5 seeds) — average over random seeds
  5. At every step compare the predicted slots to the GT slots at that step
     using Hungarian cosine sim and MSE.

If demo ≈ zero ≈ negated, the model is NOT action-conditioned.
If demo >> zero >> negated, the model IS action-conditioned.

Usage:
    python scripts/diag_action_sensitivity.py \\
        --predictor_ckpt checkpoints/cjepa_libero_v6b_r2/ckpt_step0100000.pt \\
        --vs_ckpt        checkpoints/videosaur_libero/step_0100000.pt \\
        --cfg            configs/train/train_cjepa_libero_v6b.yaml \\
        --n_trajs        20 \\
        --horizon        8
"""

from __future__ import annotations

import argparse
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
from scipy.optimize import linear_sum_assignment

from src.models.videosaur_world_model import VideoSAURWorldModel
from src.models.cjepa_predictor_adapter import RoboJEPAPredictor

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
CAM_KEYS = {
    "agentview": ["agentview_rgb", "agentview_image"],
    "hand":      ["eye_in_hand_rgb", "robot0_eye_in_hand_image"],
}
N_RANDOM_SEEDS = 5


# ── Data ──────────────────────────────────────────────────────────────────────

def load_clip(hdf5_path: str, demo_key: str, camera: str,
              image_size: int, frameskip: int, clip_len: int):
    """
    Load a clip at model framerate.

    Returns:
        frames:  (clip_len, 3, H, W) float32 ImageNet-normalised
        actions: (clip_len-1, action_dim) float32  (frameskip raw actions concatenated)
    """
    candidates = CAM_KEYS.get(camera, [camera])
    with h5py.File(hdf5_path, "r") as f:
        obs  = f["data"][demo_key]["obs"]
        cam_key = next((c for c in candidates if c in obs), None)
        if cam_key is None:
            raise KeyError(f"No camera key for '{camera}'")
        T_raw    = obs[cam_key].shape[0]
        T_needed = clip_len * frameskip
        if T_raw < T_needed:
            return None, None

        frame_ids = [i * frameskip for i in range(clip_len)]
        raw = obs[cam_key][frame_ids]                          # (clip_len, H, W, 3)

        max_act = f["data"][demo_key]["actions"].shape[0]
        action_chunks = []
        for t in frame_ids[:-1]:
            raw_ids = [min(t + k, max_act - 1) for k in range(frameskip)]
            chunk   = f["data"][demo_key]["actions"][raw_ids].astype(np.float32)
            action_chunks.append(chunk.reshape(-1))            # (frameskip*7,)
        actions_raw = np.stack(action_chunks, axis=0)          # (clip_len-1, A)

    raw = raw[:, ::-1].copy()
    t = torch.from_numpy(raw.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    if t.shape[-2] != image_size or t.shape[-1] != image_size:
        t = F.interpolate(t, size=(image_size, image_size),
                          mode="bilinear", align_corners=False)
    mean = t.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std  = t.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (t - mean) / std, torch.from_numpy(actions_raw)


@torch.no_grad()
def encode_clip(vs_model, frames: torch.Tensor, device: str,
                chunk: int = 20) -> torch.Tensor:
    """Returns (T, N, D)."""
    T = frames.shape[0]
    all_slots, prev = [], None
    for s in range(0, T, chunk):
        x = frames[s:s + chunk].unsqueeze(0).to(device)
        slots, _, _ = vs_model.encode_recurrent(x, prev)
        prev = slots[:, -1].detach()
        all_slots.append(slots.squeeze(0).cpu())
    return torch.cat(all_slots, dim=0)


# ── Metrics ───────────────────────────────────────────────────────────────────

def hungarian_cos_sim(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Hungarian cosine sim between two (N, D) slot sets."""
    p = F.normalize(pred,   dim=-1).numpy()
    t = F.normalize(target, dim=-1).numpy()
    cost     = -(p @ t.T)
    row, col = linear_sum_assignment(cost)
    return float((-cost[row, col]).mean())


def hungarian_mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = F.normalize(pred,   dim=-1).numpy()
    t = F.normalize(target, dim=-1).numpy()
    cost     = -(p @ t.T)
    row, col = linear_sum_assignment(cost)
    return float(F.mse_loss(pred[row], target[col]).item())


# ── Rollout ───────────────────────────────────────────────────────────────────

@torch.no_grad()
def rollout(predictor: RoboJEPAPredictor,
            slot_ctx:   torch.Tensor,   # (T_h, N, D)
            action_ctx: torch.Tensor,   # (T_h, A)
            plan_acts:  torch.Tensor,   # (H, A)  — actions to inject step-by-step
            device: str) -> list[torch.Tensor]:
    """
    Autoregressive H-step rollout.

    At step j:
      - slide action window: drop oldest, append plan_acts[j]
      - predict next slot from (slot_window, action_window)
      - slide slot window

    Returns list of H tensors, each (N, D).
    """
    T_h = slot_ctx.shape[0]
    sw  = slot_ctx.unsqueeze(0).to(device)    # (1, T_h, N, D)
    aw  = action_ctx.unsqueeze(0).to(device)  # (1, T_h, A)
    pa  = plan_acts.to(device)                # (H, A)

    preds = []
    for j in range(len(pa)):
        a_j    = pa[j].reshape(1, 1, -1)                     # (1, 1, A)
        new_aw = torch.cat([aw[:, 1:, :], a_j], dim=1)       # (1, T_h, A)
        future = predictor.predict(sw, new_aw)                 # (1, T_pred, N, D)
        next_s = future[:, 0:1, :, :]                         # (1, 1, N, D)
        sw     = torch.cat([sw[:, 1:, :, :], next_s], dim=1)
        aw     = new_aw
        preds.append(next_s[0, 0].cpu())                      # (N, D)

    return preds


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictor_ckpt", required=True)
    p.add_argument("--vs_ckpt",        required=True)
    p.add_argument("--cfg",            required=True)
    p.add_argument("--n_trajs",        type=int, default=20)
    p.add_argument("--horizon",        type=int, default=8,
                   help="Rollout horizon in model steps")
    p.add_argument("--camera",         default="agentview")
    args = p.parse_args()

    cfg       = OmegaConf.load(args.cfg)
    device    = "cuda" if torch.cuda.is_available() else "cpu"
    T_h       = cfg.predictor.history_frames
    action_dim = cfg.predictor.action_dim
    image_size = cfg.data.image_size
    frameskip  = cfg.data.get("frameskip", 1)
    H          = args.horizon
    clip_len   = T_h + H

    # ── Load models ────────────────────────────────────────────────────────────
    print(f"Loading VideoSAUR …")
    vs_cfg   = OmegaConf.to_container(cfg, resolve=True)
    vs_model = VideoSAURWorldModel.from_config(vs_cfg).to(device)
    vs_ckpt  = torch.load(args.vs_ckpt, map_location=device)
    vs_model.load_state_dict(VideoSAURWorldModel.remap_state_dict(vs_ckpt["model"]))
    vs_model.eval()
    for p_ in vs_model.parameters():
        p_.requires_grad_(False)

    print(f"Loading predictor …")
    pred_cfg  = OmegaConf.to_container(cfg.predictor, resolve=True)
    predictor = RoboJEPAPredictor(**pred_cfg).to(device)
    pred_ckpt = torch.load(args.predictor_ckpt, map_location=device)
    predictor.load_state_dict(pred_ckpt["predictor"])
    predictor.eval()
    print(f"  step={pred_ckpt['step']}\n")

    # ── Discover demos ─────────────────────────────────────────────────────────
    import os
    from src.data.libero100_dataset import find_libero100_demos
    libero_root = cfg.data.get("libero_root") or os.environ.get("LIBERO_DATASETS_DIR")
    demo_files  = find_libero100_demos(libero_root)
    all_demos   = []
    for f_ in demo_files:
        with h5py.File(str(f_), "r") as hf:
            all_demos.extend([(str(f_), k) for k in sorted(hf["data"].keys())])

    rng = np.random.default_rng(42)
    chosen = rng.choice(len(all_demos),
                        size=min(args.n_trajs, len(all_demos)),
                        replace=False)

    # ── Per-step accumulators ──────────────────────────────────────────────────
    # For each step h in [1..H], accumulate cos-sim and MSE under each condition
    results = {
        "demo":    [[] for _ in range(H)],
        "zero":    [[] for _ in range(H)],
        "negated": [[] for _ in range(H)],
        "random":  [[] for _ in range(H)],
    }

    n_ok = 0
    for idx in chosen:
        hdf5_path, demo_key = all_demos[idx]
        frames, actions = load_clip(hdf5_path, demo_key, args.camera,
                                    image_size, frameskip, clip_len)
        if frames is None:
            continue

        # GT slots for full clip
        gt_slots = encode_clip(vs_model, frames, device)   # (clip_len, N, D)

        # Context = first T_h frames
        slot_ctx   = gt_slots[:T_h]        # (T_h, N, D)
        # Build action context (T_h entries): T_h-1 transitions + look-ahead
        action_ctx = torch.zeros(T_h, action_dim)
        if actions.shape[0] >= T_h:
            action_ctx[:T_h - 1] = actions[:T_h - 1]
            action_ctx[T_h - 1]  = actions[T_h - 1] if actions.shape[0] > T_h - 1 else torch.zeros(action_dim)

        # GT future slots (model steps T_h … T_h+H-1)
        gt_future = [gt_slots[T_h + h] for h in range(H)]  # list of (N, D)

        # ── Demo actions ───────────────────────────────────────────────────────
        demo_acts = actions[T_h - 1: T_h - 1 + H]         # (H, A) — next H transitions
        if demo_acts.shape[0] < H:
            demo_acts = F.pad(demo_acts, (0, 0, 0, H - demo_acts.shape[0]))

        # ── Condition variants ─────────────────────────────────────────────────
        plan_variants = {
            "demo":    demo_acts,
            "zero":    torch.zeros(H, action_dim),
            "negated": -demo_acts,
            "random":  None,   # handled below
        }

        for cond, plan in plan_variants.items():
            if cond == "random":
                # Average over multiple random seeds
                rand_preds_per_step = [[] for _ in range(H)]
                for seed in range(N_RANDOM_SEEDS):
                    rng2 = np.random.default_rng(seed)
                    rand_acts = torch.from_numpy(
                        rng2.uniform(-1, 1, size=(H, action_dim)).astype(np.float32)
                    )
                    preds = rollout(predictor, slot_ctx, action_ctx, rand_acts, device)
                    for h, pred in enumerate(preds):
                        rand_preds_per_step[h].append(pred)
                # Average predictions across seeds then compute metrics
                for h in range(H):
                    avg_pred = torch.stack(rand_preds_per_step[h]).mean(0)
                    results["random"][h].append(hungarian_cos_sim(avg_pred, gt_future[h]))
            else:
                preds = rollout(predictor, slot_ctx, action_ctx, plan, device)
                for h, pred in enumerate(preds):
                    results[cond][h].append(hungarian_cos_sim(pred, gt_future[h]))

        n_ok += 1
        if n_ok % 5 == 0:
            print(f"  processed {n_ok}/{args.n_trajs} trajectories …")

    if n_ok == 0:
        print("No trajectories processed.")
        return

    # ── Print results ──────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"ACTION SENSITIVITY DIAGNOSTIC  ({n_ok} trajectories, H={H})")
    print(f"Metric: Hungarian cosine similarity to GT future slots (↑ better)")
    print(f"{'='*70}")
    print(f"{'Step':>5}  {'Demo':>8}  {'Zero':>8}  {'Negated':>8}  {'Random':>8}  {'Demo-Zero':>10}")
    print(f"{'-'*70}")
    for h in range(H):
        d = np.mean(results["demo"][h])    if results["demo"][h]    else float("nan")
        z = np.mean(results["zero"][h])    if results["zero"][h]    else float("nan")
        n = np.mean(results["negated"][h]) if results["negated"][h] else float("nan")
        r = np.mean(results["random"][h])  if results["random"][h]  else float("nan")
        print(f"{h+1:>5}  {d:>8.4f}  {z:>8.4f}  {n:>8.4f}  {r:>8.4f}  {d-z:>+10.4f}")
    print(f"{'='*70}")

    # Summary verdict
    d_avg = np.mean([np.mean(v) for v in results["demo"]    if v])
    z_avg = np.mean([np.mean(v) for v in results["zero"]    if v])
    n_avg = np.mean([np.mean(v) for v in results["negated"] if v])
    gap   = d_avg - z_avg
    print(f"\nSummary (mean over {H} steps):")
    print(f"  demo={d_avg:.4f}  zero={z_avg:.4f}  negated={n_avg:.4f}")
    print(f"  demo - zero gap = {gap:+.4f}")
    if gap > 0.02:
        print(f"  ✓ Model IS action-conditioned (gap > 0.02)")
    elif gap > 0.005:
        print(f"  ~ Model is weakly action-conditioned (gap 0.005–0.02)")
    else:
        print(f"  ✗ Model is NOT meaningfully action-conditioned (gap ≤ 0.005)")
        print(f"    → MPC will not work regardless of CEM parameters.")
    print()


if __name__ == "__main__":
    main()
