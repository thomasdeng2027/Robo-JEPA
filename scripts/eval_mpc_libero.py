#!/usr/bin/env python3
"""
eval_mpc_libero.py — Latent MPC planning eval using CEM + C-JEPA world model.

Inspired by the C-JEPA paper's Push-T planning eval (Sec 5.2). Since we don't
have a simulator, planning is evaluated entirely in latent slot space:

  For each test trajectory:
    1. Encode first T_h frames as context (start state slots)
    2. Encode frame T_h + H as the goal (target slots)
    3. CEM optimizes an H-step action sequence to minimize slot distance to goal,
       using autoregressive rollout through the C-JEPA predictor
    4. Compare against: demo actions (oracle), random actions, zero actions

  The proposed action at each rollout step is injected as the last action in the
  history window — the model sees it as the transition that produced the current
  last slot — which lets CEM condition predictions on the planned action without
  requiring a retrained future-action-conditioned model.

Usage:
    python scripts/eval_mpc_libero.py \\
        --predictor_ckpt checkpoints/cjepa_libero/ckpt_step0100000.pt \\
        --vs_ckpt        checkpoints/videosaur_libero/step_0100000.pt \\
        --cfg            configs/train/train_cjepa_libero.yaml \\
        --n_trajs        50 \\
        --out_dir        outputs/mpc_eval
"""

from __future__ import annotations

import argparse
import json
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

# Action space bounds for LIBERO delta-EEF actions
ACTION_LOW  = -1.0
ACTION_HIGH =  1.0


# ── Data loading ───────────────────────────────────────────────────────────────

def load_trajectory(hdf5_path: str, demo_key: str, camera: str,
                    image_size: int, max_T: int = 300, frameskip: int = 1):
    """
    Returns:
        frames_model: (T, 3, H, W) float32 — ImageNet-normalised for model
        actions:      (T-1, frameskip*7) float32 — frameskip raw actions concatenated per step
    """
    candidates = CAM_KEYS.get(camera, [camera])
    with h5py.File(hdf5_path, "r") as f:
        obs = f["data"][demo_key]["obs"]
        cam_key = next((c for c in candidates if c in obs), None)
        if cam_key is None:
            raise KeyError(f"No camera key for '{camera}'. Available: {list(obs.keys())}")
        T_raw = obs[cam_key].shape[0]
        T_raw_capped = min(T_raw, max_T * frameskip)
        raw_all  = obs[cam_key][:T_raw_capped]
        acts_all = f["data"][demo_key]["actions"][:T_raw_capped - 1].astype(np.float32)

    # Apply frameskip: sample every frameskip-th frame
    frame_ids = list(range(0, T_raw_capped, frameskip))
    raw = raw_all[frame_ids]   # (T, H, W, 3)

    # Aggregate actions between consecutive sampled frames
    max_raw_act = acts_all.shape[0]
    action_chunks = []
    for t in frame_ids[:-1]:
        raw_ids = [min(t + k, max_raw_act - 1) for k in range(frameskip)]
        chunk = acts_all[raw_ids]          # (frameskip, 7)
        action_chunks.append(chunk.reshape(-1))   # (frameskip*7,)
    acts = np.stack(action_chunks, axis=0)  # (T-1, frameskip*7)

    raw = raw[:, ::-1].copy()
    disp = torch.from_numpy(raw.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    H, W = disp.shape[-2:]
    if H != image_size or W != image_size:
        disp = F.interpolate(disp, size=(image_size, image_size), mode="bilinear",
                             align_corners=False)

    mean = disp.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std  = disp.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    frames_model = (disp - mean) / std

    return frames_model, torch.from_numpy(acts)


# ── Slot encoding ──────────────────────────────────────────────────────────────

@torch.no_grad()
def encode_trajectory(vs_model: VideoSAURWorldModel, frames: torch.Tensor,
                      device: str, chunk_size: int = 20):
    """Encode full trajectory recurrently. Returns slots (T, N, D)."""
    T = frames.shape[0]
    all_slots = []
    prev_slots = None

    for start in range(0, T, chunk_size):
        chunk = frames[start:start + chunk_size].unsqueeze(0).to(device)
        slots, _, _ = vs_model.encode_recurrent(chunk, prev_slots)
        prev_slots = slots[:, -1].detach()
        all_slots.append(slots.squeeze(0).cpu())

    return torch.cat(all_slots, dim=0)   # (T, N, D)


# ── Metrics ────────────────────────────────────────────────────────────────────

def hungarian_mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Hungarian-matched MSE. pred, target: (N, D)."""
    pred_n   = F.normalize(pred,   dim=-1).numpy()
    target_n = F.normalize(target, dim=-1).numpy()
    cost = -(pred_n @ target_n.T)
    row, col = linear_sum_assignment(cost)
    return float(F.mse_loss(pred[row], target[col]).item())


def hungarian_cosine_sim(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred_n   = F.normalize(pred,   dim=-1).numpy()
    target_n = F.normalize(target, dim=-1).numpy()
    cost = -(pred_n @ target_n.T)
    row, col = linear_sum_assignment(cost)
    return float((-cost[row, col]).mean())


def batch_hungarian_mse(preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute Hungarian-matched MSE for a batch of predictions against one target.

    Args:
        preds:  (B, N, D)
        target: (N, D)

    Returns:
        scores: (B,) float32
    """
    B, N, D = preds.shape
    target_np = F.normalize(target, dim=-1).cpu().numpy()   # (N, D)
    scores = torch.zeros(B)

    for i in range(B):
        pred_np = F.normalize(preds[i], dim=-1).cpu().numpy()  # (N, D)
        cost = -(pred_np @ target_np.T)
        row, col = linear_sum_assignment(cost)
        scores[i] = F.mse_loss(preds[i][row], target[col]).item()

    return scores


# ── Autoregressive rollout ─────────────────────────────────────────────────────

@torch.no_grad()
def rollout(
    predictor:     RoboJEPAPredictor,
    slot_window:   torch.Tensor,   # (T_h, N, D)
    action_window: torch.Tensor,   # (T_h-1, A)
    plan_actions:  torch.Tensor,   # (B, H, A) — batch of action sequences to try
    device:        str,
) -> torch.Tensor:
    """
    Autoregressive H-step rollout for B candidate action sequences in parallel.

    At each step j the proposed action plan_actions[:, j] is injected as the
    last element of the rolling action window (dropping the oldest), then the
    predictor produces the next slot state and the slot window advances.

    Returns:
        final_slots: (B, N, D) — slot state after H steps for each candidate
    """
    B, H, A = plan_actions.shape
    T_h, N, D = slot_window.shape

    # Broadcast shared context to batch dimension
    sw = slot_window.unsqueeze(0).expand(B, -1, -1, -1).clone().to(device)   # (B, T_h, N, D)
    aw = action_window.unsqueeze(0).expand(B, -1, -1).clone().to(device)     # (B, T_h-1, A)
    pa = plan_actions.to(device)                                               # (B, H, A)

    for j in range(H):
        a_j = pa[:, j, :].unsqueeze(1)              # (B, 1, A)
        new_aw = torch.cat([aw[:, 1:, :], a_j], dim=1)   # (B, T_h-1, A) — shift left, add proposed

        predicted = predictor.predict(sw, new_aw)   # (B, T_pred, N, D)
        next_slot = predicted[:, 0, :, :].unsqueeze(1)   # (B, 1, N, D)

        sw = torch.cat([sw[:, 1:, :, :], next_slot], dim=1)  # slide window
        aw = new_aw

    return sw[:, -1, :, :].cpu()   # (B, N, D)


# ── CEM planning ───────────────────────────────────────────────────────────────

@torch.no_grad()
def cem_plan(
    predictor:     RoboJEPAPredictor,
    slot_window:   torch.Tensor,   # (T_h, N, D)
    action_window: torch.Tensor,   # (T_h-1, A)
    goal_slots:    torch.Tensor,   # (N, D)
    H:             int,
    n_samples:     int,
    top_k:         int,
    n_iters:       int,
    action_dim:    int,
    device:        str,
) -> tuple[float, torch.Tensor]:
    """
    Cross-Entropy Method planning in slot space.

    Optimizes a length-H action sequence to minimise Hungarian-matched MSE
    between the predicted final slot state and goal_slots.

    Returns:
        best_score: float — MSE of best found plan
        best_actions: (H, A) — best action sequence
    """
    # Initialise distribution: zero mean, moderate std
    mean = torch.zeros(H, action_dim, device=device)
    std  = torch.ones(H, action_dim, device=device) * 0.3

    best_score   = float("inf")
    best_actions = mean.clone()

    for _ in range(n_iters):
        # Sample candidate action sequences
        noise    = torch.randn(n_samples, H, action_dim, device=device)
        cands    = mean.unsqueeze(0) + std.unsqueeze(0) * noise   # (n_samples, H, A)
        cands    = cands.clamp(ACTION_LOW, ACTION_HIGH)

        # Rollout all candidates
        final_slots = rollout(predictor, slot_window, action_window, cands, device)
        # (n_samples, N, D)

        # Score each candidate
        scores = batch_hungarian_mse(final_slots, goal_slots)   # (n_samples,)

        # Elite selection
        elite_idx     = scores.topk(top_k, largest=False).indices   # best = lowest MSE
        elite_actions = cands[elite_idx]   # (top_k, H, A)

        # Update distribution
        mean = elite_actions.mean(dim=0)
        std  = elite_actions.std(dim=0).clamp(min=1e-3)

        iter_best = scores[elite_idx[0]].item()
        if iter_best < best_score:
            best_score   = iter_best
            best_actions = elite_actions[0].cpu()

    return best_score, best_actions


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Latent MPC eval for C-JEPA on LIBERO")
    p.add_argument("--predictor_ckpt", required=True)
    p.add_argument("--vs_ckpt",        required=True)
    p.add_argument("--cfg",            default="configs/train/train_cjepa_libero.yaml")
    p.add_argument("--n_trajs",        type=int, default=50)
    p.add_argument("--horizon",        type=int, default=15,
                   help="Planning horizon in steps")
    p.add_argument("--n_samples",      type=int, default=200,
                   help="CEM population size")
    p.add_argument("--top_k",          type=int, default=20,
                   help="CEM elite count")
    p.add_argument("--n_iters",        type=int, default=10,
                   help="CEM iterations per trajectory")
    p.add_argument("--camera",         default="agentview")
    p.add_argument("--max_T",          type=int, default=300)
    p.add_argument("--chunk_size",     type=int, default=20)
    p.add_argument("--out_dir",        default="outputs/mpc_eval")
    args = p.parse_args()

    cfg    = OmegaConf.load(args.cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    T_h        = cfg.predictor.history_frames
    action_dim = cfg.predictor.action_dim
    image_size = cfg.data.image_size
    frameskip  = cfg.data.get("frameskip", 1)
    H          = args.horizon

    # ── Load VideoSAUR ──────────────────────────────────────────────────────────
    print(f"Loading VideoSAUR: {args.vs_ckpt}")
    vs_cfg   = OmegaConf.to_container(cfg, resolve=True)
    vs_model = VideoSAURWorldModel.from_config(vs_cfg).to(device)
    vs_ckpt  = torch.load(args.vs_ckpt, map_location=device)
    vs_model.load_state_dict(VideoSAURWorldModel.remap_state_dict(vs_ckpt["model"]))
    vs_model.eval()
    for param in vs_model.parameters():
        param.requires_grad_(False)
    print(f"  VideoSAUR loaded  (num_slots={vs_model.num_slots}  slot_dim={vs_model.slot_dim})")

    # ── Load C-JEPA predictor ───────────────────────────────────────────────────
    print(f"Loading predictor: {args.predictor_ckpt}")
    pred_cfg  = OmegaConf.to_container(cfg.predictor, resolve=True)
    predictor = RoboJEPAPredictor(**pred_cfg).to(device)
    pred_ckpt = torch.load(args.predictor_ckpt, map_location=device)
    predictor.load_state_dict(pred_ckpt["predictor"])
    predictor.eval()
    print(f"  Predictor loaded  (step={pred_ckpt['step']})")

    # ── Discover test trajectories ──────────────────────────────────────────────
    from src.data.libero100_dataset import find_libero100_demos
    import os
    libero_root = cfg.data.get("libero_root") or os.environ.get("LIBERO_DATASETS_DIR")
    demo_files  = find_libero100_demos(libero_root)

    all_demos = []
    for f in demo_files:
        with h5py.File(str(f), "r") as hf:
            keys = sorted(hf["data"].keys())
            all_demos.extend([(str(f), k) for k in keys])

    n_test     = max(1, len(all_demos) // 10)
    test_demos = all_demos[-n_test:][:args.n_trajs]
    print(f"\nEvaluating on {len(test_demos)} test trajectories")
    print(f"Planning horizon H={H}  |  CEM: {args.n_samples} samples, "
          f"{args.top_k} elites, {args.n_iters} iters\n")

    # ── Evaluation loop ─────────────────────────────────────────────────────────
    results = []

    for i, (hdf5_path, demo_key) in enumerate(test_demos):
        traj_name = f"{Path(hdf5_path).stem}__{demo_key}"
        print(f"[{i+1}/{len(test_demos)}] {traj_name}")

        try:
            frames, actions = load_trajectory(
                hdf5_path, demo_key, args.camera, image_size, args.max_T,
                frameskip=frameskip,
            )
            T = frames.shape[0]
            min_len = T_h + H + 1
            if T < min_len:
                print(f"  Too short ({T} frames, need {min_len}), skipping")
                continue

            # Encode full trajectory to get GT slots (goal comes from here)
            gt_slots = encode_trajectory(vs_model, frames, device, args.chunk_size)
            # (T, N, D)

            # ── Context: first T_h frames ────────────────────────────────────
            slot_window   = gt_slots[:T_h]               # (T_h, N, D)
            action_window = actions[:T_h]                 # (T_h, A) — action[T_h-1] is next to execute

            # ── Goal: frame T_h + H ──────────────────────────────────────────
            goal_frame_idx = T_h + H
            goal_slots = gt_slots[goal_frame_idx]        # (N, D)

            # ── Demo oracle: rollout using actual demo actions ────────────────
            demo_plan = actions[T_h: T_h + H].unsqueeze(0)  # (1, H, A)
            demo_final = rollout(predictor, slot_window, action_window,
                                 demo_plan, device)                   # (1, N, D)
            demo_score = hungarian_mse(demo_final[0], goal_slots)
            demo_sim   = hungarian_cosine_sim(demo_final[0], goal_slots)

            # ── Random baseline: random actions ──────────────────────────────
            rand_plan = torch.zeros(args.n_samples, H, action_dim).uniform_(
                ACTION_LOW, ACTION_HIGH
            )
            rand_final = rollout(predictor, slot_window, action_window,
                                 rand_plan, device)                   # (n_samples, N, D)
            rand_scores = batch_hungarian_mse(rand_final, goal_slots)
            rand_score  = rand_scores.mean().item()
            rand_best   = rand_scores.min().item()

            # ── CEM planning ─────────────────────────────────────────────────
            cem_score, cem_actions = cem_plan(
                predictor, slot_window, action_window, goal_slots,
                H=H,
                n_samples=args.n_samples,
                top_k=args.top_k,
                n_iters=args.n_iters,
                action_dim=action_dim,
                device=device,
            )

            # CEM cosine sim
            cem_final = rollout(predictor, slot_window, action_window,
                                cem_actions.unsqueeze(0), device)
            cem_sim = hungarian_cosine_sim(cem_final[0], goal_slots)

            print(f"  demo  MSE={demo_score:.4f}  sim={demo_sim:.4f}")
            print(f"  rand  MSE={rand_score:.4f} (best={rand_best:.4f})")
            print(f"  CEM   MSE={cem_score:.4f}  sim={cem_sim:.4f}")

            results.append({
                "traj":       traj_name,
                "T":          T,
                "demo_mse":   demo_score,
                "demo_sim":   demo_sim,
                "rand_mse":   rand_score,
                "rand_best_mse": rand_best,
                "cem_mse":    cem_score,
                "cem_sim":    cem_sim,
                # Relative improvement of CEM over random mean
                "cem_vs_rand": (rand_score - cem_score) / (rand_score + 1e-8),
                # How close CEM gets relative to demo oracle (lower is better)
                "cem_gap":    cem_score - demo_score,
            })

        except Exception as e:
            print(f"  [WARN] {e}")
            import traceback; traceback.print_exc()
            continue

    if not results:
        print("No trajectories evaluated.")
        return

    # ── Aggregate ───────────────────────────────────────────────────────────────
    keys = ["demo_mse", "demo_sim", "rand_mse", "rand_best_mse",
            "cem_mse", "cem_sim", "cem_vs_rand", "cem_gap"]
    agg = {k: float(np.mean([r[k] for r in results])) for k in keys}

    print("\n" + "=" * 65)
    print(f"LATENT MPC RESULTS  ({len(results)} trajectories, H={H})")
    print("=" * 65)
    print(f"{'Method':<20} {'MSE (↓)':<15} {'Cos-sim (↑)'}")
    print("-" * 65)
    print(f"{'Demo oracle':<20} {agg['demo_mse']:<15.4f} {agg['demo_sim']:.4f}")
    print(f"{'Random (mean)':<20} {agg['rand_mse']:<15.4f} —")
    print(f"{'Random (best)':<20} {agg['rand_best_mse']:<15.4f} —")
    print(f"{'CEM':<20} {agg['cem_mse']:<15.4f} {agg['cem_sim']:.4f}")
    print("-" * 65)
    print(f"CEM improvement over random mean: {agg['cem_vs_rand']*100:+.1f}%")
    print(f"CEM gap to demo oracle:            {agg['cem_gap']:+.4f} MSE")
    print("=" * 65)

    out = {"config": {"horizon": H, "n_samples": args.n_samples,
                      "top_k": args.top_k, "n_iters": args.n_iters},
           "aggregate": agg, "per_trajectory": results}
    out_path = out_dir / "mpc_metrics.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nResults saved → {out_path}")


if __name__ == "__main__":
    main()
