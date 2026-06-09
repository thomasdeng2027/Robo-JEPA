#!/usr/bin/env python3
"""
eval_cjepa_predictor.py — Evaluate the trained C-JEPA predictor on LIBERO test trajectories.

Two evaluations:
  1. Latent similarity metrics
       For each prediction window (history → future), compare predicted slots against
       ground-truth VideoSAUR slots using Hungarian-matched cosine similarity and MSE.
       Also reports a persistence baseline (predict future = last history frame).

  2. Slot rollout visualizations (GIF)
       For N_VIZ trajectories, generates side-by-side GIFs:
         [actual frame] | [GT slot overlay] | [predicted slot overlay]
       The predicted overlay is obtained by passing predicted slots through the
       VideoSAUR SlotMixerDecoder, which returns per-patch attention weights.

Usage:
    python scripts/eval_cjepa_predictor.py \
        --predictor_ckpt checkpoints/cjepa_libero/ckpt_step0050000.pt \
        --vs_ckpt        checkpoints/videosaur_libero/step_0100000.pt \
        --cfg            configs/train/train_cjepa_libero.yaml \
        --n_trajs        50 \
        --n_viz          5 \
        --out_dir        outputs/cjepa_eval
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2
import h5py
import imageio
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from scipy.optimize import linear_sum_assignment

from src.models.videosaur_world_model import VideoSAURWorldModel
from src.models.cjepa_predictor_adapter import RoboJEPAPredictor
from src.models.slot_encoder_interface import VideoSAURSlotEncoder
from src.utils.videosaur_visualizer import VideoSAURVisualizer

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
CAM_KEYS = {
    "agentview": ["agentview_rgb", "agentview_image"],
    "hand":      ["eye_in_hand_rgb", "robot0_eye_in_hand_image"],
}


# ── Data loading ───────────────────────────────────────────────────────────────

_PROPRIO_KEYS = ["ee_pos", "ee_ori", "gripper_states"]  # 3+3+2 = 8-dim, matches training


def load_trajectory(hdf5_path: str, demo_key: str, camera: str,
                    image_size: int, frameskip: int = 1, max_T: int = 300):
    """
    Load a trajectory sub-sampled at `frameskip` to match training data format.

    Returns:
        frames_display: (T_s, 3, H, W) float32 [0,1]       — sub-sampled frames
        frames_model:   (T_s, 3, H, W) float32              — ImageNet-normalized
        actions:        (T_s-1, frameskip*7) float32         — stacked raw actions
                        actions[t] = all frameskip raw actions between slot frame t and t+1
        proprio:        (T_s, 8) float32                     — ee_pos+ee_ori+gripper,
                        raw (not normalized), matching training convention
    """
    candidates = CAM_KEYS.get(camera, [camera])
    with h5py.File(hdf5_path, "r") as f:
        obs = f["data"][demo_key]["obs"]
        cam_key = next((c for c in candidates if c in obs), None)
        if cam_key is None:
            raise KeyError(f"No camera key for '{camera}'. Available: {list(obs.keys())}")
        T_raw = obs[cam_key].shape[0]
        T_raw = min(T_raw, max_T)
        raw_all  = obs[cam_key][:T_raw]                              # (T_raw, H, W, 3)
        acts_all = f["data"][demo_key]["actions"][:T_raw].astype(np.float32)  # (T_raw, 7)

        # Proprio: read at sub-sampled slot_ids (same stride as frames)
        slot_ids = list(range(0, T_raw, frameskip))
        proprio_parts = [obs[k][slot_ids].astype(np.float32)
                         for k in _PROPRIO_KEYS if k in obs]

    raw = raw_all[slot_ids]                                          # (T_s, H, W, 3)

    raw = raw[:, ::-1].copy()  # flip vertical (OpenGL convention)
    disp = torch.from_numpy(raw.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    H, W = disp.shape[-2:]
    if H != image_size or W != image_size:
        disp = F.interpolate(disp, size=(image_size, image_size), mode="bilinear", align_corners=False)

    mean = disp.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std  = disp.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    model_input = (disp - mean) / std

    # Stack frameskip raw actions between consecutive slot frames
    chunks = []
    for t in slot_ids[:-1]:
        raw_ids = [min(t + k, T_raw - 1) for k in range(frameskip)]
        chunks.append(acts_all[raw_ids].flatten())  # (frameskip*7,)
    actions = torch.from_numpy(np.stack(chunks))    # (T_s-1, frameskip*7)

    # Proprio — raw values, no normalization (training used normalize_actions=False)
    if proprio_parts:
        proprio = torch.from_numpy(np.concatenate(proprio_parts, axis=-1))  # (T_s, 8)
    else:
        proprio = torch.zeros(len(slot_ids), 8)

    return disp, model_input, actions, proprio


# ── Encoding ───────────────────────────────────────────────────────────────────

@torch.no_grad()
def encode_trajectory(vs_model: VideoSAURWorldModel, frames: torch.Tensor,
                      device: str, chunk_size: int = 20):
    """
    Run VideoSAUR recurrently over full trajectory.

    Returns:
        slots: (T, N, D)
        attn:  (T, N, P)   — slot attention weights over patches (for visualization)
    """
    T = frames.shape[0]
    all_slots, all_attn = [], []
    prev_slots = None

    for start in range(0, T, chunk_size):
        chunk = frames[start:start + chunk_size].unsqueeze(0).to(device)
        slots, attn, _ = vs_model.encode_recurrent(chunk, prev_slots)
        prev_slots = slots[:, -1].detach()
        all_slots.append(slots.squeeze(0).cpu())
        all_attn.append(attn.squeeze(0).cpu())

    return torch.cat(all_slots, dim=0), torch.cat(all_attn, dim=0)


@torch.no_grad()
def decode_slots_to_masks(vs_model: VideoSAURWorldModel, slots: torch.Tensor,
                           device: str) -> torch.Tensor:
    """
    Pass slots through the VideoSAUR SlotMixerDecoder to get per-patch attention weights.

    Args:
        slots: (T, N, D)
    Returns:
        masks: (T, N, P)   — can be used exactly like VideoSAUR attention maps
    """
    T = slots.shape[0]
    slots_dev = slots.to(device)
    dec_out = vs_model.decoder(slots_dev)          # masks: (T, N, P)
    return dec_out["masks"].cpu()


# ── Metrics ────────────────────────────────────────────────────────────────────

def hungarian_cosine_sim(pred: torch.Tensor, target: torch.Tensor) -> float:
    """
    Hungarian-matched cosine similarity between two slot sets.

    pred, target: (N, D)
    Returns scalar in [-1, 1], higher is better.
    """
    pred_n   = F.normalize(pred,   dim=-1).numpy()
    target_n = F.normalize(target, dim=-1).numpy()
    cost     = -(pred_n @ target_n.T)              # (N, N), negate for min-cost matching
    row, col = linear_sum_assignment(cost)
    return float((-cost[row, col]).mean())


def hungarian_cosine_sim_detail(
    pred: torch.Tensor, target: torch.Tensor
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Hungarian-matched cosine similarity with per-slot breakdown.

    pred, target: (N, D)
    Returns:
        mean_sim:      scalar mean cosine similarity (same as hungarian_cosine_sim)
        per_slot_sims: (N,) cosine sim of each *pred* slot to its best-matched target
        col_assignment: (N,) target slot index assigned to each pred slot
    """
    pred_n   = F.normalize(pred,   dim=-1).numpy()
    target_n = F.normalize(target, dim=-1).numpy()
    cost     = -(pred_n @ target_n.T)
    row, col = linear_sum_assignment(cost)
    per_slot = -cost[row, col]          # (N,) cosine sims, ordered by pred slot index
    return float(per_slot.mean()), per_slot, col


def slot_mask_areas(attn: torch.Tensor) -> np.ndarray:
    """
    Compute mean fraction of patches owned by each slot over a trajectory.

    attn: (T, N, P) — slot attention weights (soft or hard)
    Returns:
        areas: (N,) float — mean patch fraction per slot, sums to 1.
               Higher = large slot (background/table), lower = small slot (mug/tool).
    """
    T, N, P = attn.shape
    # Hard assignment: each patch goes to the slot with highest attention
    seg = attn.argmax(dim=1)   # (T, P)
    areas = np.zeros(N, dtype=np.float32)
    for n in range(N):
        areas[n] = float((seg == n).float().mean())
    return areas


def hungarian_mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Hungarian-matched MSE. pred, target: (N, D)."""
    pred_n   = F.normalize(pred,   dim=-1).numpy()
    target_n = F.normalize(target, dim=-1).numpy()
    cost_cos = -(pred_n @ target_n.T)
    row, col = linear_sum_assignment(cost_cos)
    matched_target = target[col]
    return float(F.mse_loss(pred[row], matched_target).item())


@torch.no_grad()
def autoregressive_rollout(
    predictor: RoboJEPAPredictor,
    ctx_slots: torch.Tensor,       # (T_h, N, D)
    ctx_actions: torch.Tensor,     # (T_h, A)
    future_actions: torch.Tensor,  # (H, A) — actions for the rollout horizon
    H: int,
    device: str,
    ctx_proprio: torch.Tensor | None = None,     # (T_h, P) — proprioception for context
    future_proprio: torch.Tensor | None = None,  # (H, P)   — proprio for future steps
) -> torch.Tensor:
    """
    Autoregressively predict H steps beyond the context window.

    At each step j:
      - Slide the slot/action/proprio window forward by pred_frames (one predictor call)
      - Collect the first predicted slot as step j's output

    Returns:
        pred_slots: (H, N, D)
    """
    T_h = ctx_slots.shape[0]
    pred_frames = predictor.pred_frames

    # Normalize context slots to unit vectors to match training convention.
    slot_norms = ctx_slots.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    ctx_slots  = ctx_slots / slot_norms

    # Working buffers — grow as we predict
    slot_buf   = ctx_slots.clone()    # (T_h, N, D)  — unit-norm, grows by pred_frames each call
    action_buf = ctx_actions.clone()  # (T_h, A)
    proprio_buf = ctx_proprio.clone() if ctx_proprio is not None else None  # (T_h, P) or None

    pred_slots = []

    j = 0  # steps predicted so far
    while j < H:
        # Use last T_h slots/actions/proprio as context
        cur_slots   = slot_buf[-T_h:].unsqueeze(0).to(device)    # (1, T_h, N, D)
        cur_actions = action_buf[-T_h:].unsqueeze(0).to(device)  # (1, T_h, A)
        cur_proprio = (proprio_buf[-T_h:].unsqueeze(0).to(device)
                       if proprio_buf is not None else None)      # (1, T_h, P) or None

        # For FAC models, pass the next pred_frames future actions as conditioning
        fut_act = fut_prop = None
        if predictor.future_action_conditioning:
            n_fut = min(pred_frames, H - j)
            raw_fut = future_actions[j : j + n_fut]
            # Pad to pred_frames if near end of trajectory.
            # raw_fut may be empty if future_actions is shorter than H (off-by-one
            # when actions tensor has T-1 entries but we slice up to index T).
            # Fall back to the last action in the context buffer.
            if len(raw_fut) < pred_frames:
                fallback = raw_fut[-1:] if len(raw_fut) > 0 else action_buf[-1:]
                pad = fallback.expand(pred_frames - len(raw_fut), -1)
                raw_fut = torch.cat([raw_fut, pad], dim=0)
            fut_act = raw_fut.unsqueeze(0).to(device)
            if future_proprio is not None:
                raw_fp = future_proprio[j : j + n_fut]
                if len(raw_fp) < pred_frames:
                    fallback_p = raw_fp[-1:] if len(raw_fp) > 0 else proprio_buf[-1:]
                    pad_p = fallback_p.expand(pred_frames - len(raw_fp), -1)
                    raw_fp = torch.cat([raw_fp, pad_p], dim=0)
                fut_prop = raw_fp.unsqueeze(0).to(device)

        new_slots = predictor.predict(cur_slots, cur_actions, cur_proprio,
                                      future_actions=fut_act,
                                      future_proprio=fut_prop).squeeze(0).cpu()  # (pred_frames, N, D)

        # NaN/inf guard — predictor can produce degenerate outputs on out-of-distribution input
        if not torch.isfinite(new_slots).all():
            new_slots = torch.nan_to_num(new_slots, nan=0.0, posinf=0.0, neginf=0.0)

        # Append predicted slots and actions for next iteration
        n_take = min(pred_frames, H - j)
        slot_buf   = torch.cat([slot_buf,   new_slots[:n_take]], dim=0)
        action_buf = torch.cat([action_buf, future_actions[j : j + n_take]], dim=0)
        if proprio_buf is not None and future_proprio is not None:
            proprio_buf = torch.cat([proprio_buf, future_proprio[j : j + n_take]], dim=0)

        pred_slots.append(new_slots[:n_take])
        j += n_take

    return torch.cat(pred_slots, dim=0)   # (H, N, D)


def evaluate_metrics(gt_slots: torch.Tensor, predictor: RoboJEPAPredictor,
                     actions: torch.Tensor, T_h: int, T_pred: int,
                     device: str, stride: int = None,
                     action_mode: str = "gt",
                     eval_horizons: list[int] | None = None,
                     gt_proprio: torch.Tensor | None = None) -> dict:
    """
    Slide prediction windows over a trajectory and compute per-horizon metrics.

    Uses autoregressive rollout so eval_horizons can extend well beyond T_pred
    (the predictor's native prediction window).

    Args:
        gt_slots:      (T, N, D)  — ground truth slots from VideoSAUR
        predictor:     trained RoboJEPAPredictor
        actions:       (T, A)     — raw actions; action[t] executed at frame t
        T_h:           history window length
        T_pred:        predictor's native pred_frames (used for rollout steps)
        stride:        window stride (default = max(eval_horizons))
        action_mode:   "gt" | "zero" | "random"
        eval_horizons: list of future steps to evaluate, e.g. [1,5,10,20,30]
                       defaults to [1..T_pred] (original single-step behaviour)
        gt_proprio:    (T, P) or None — raw proprioceptive state per frame,
                       must be provided if predictor was trained with proprio_dim > 0

    Returns dict with keys:
        sim_model/k{k}, sim_baseline/k{k}, mse_model/k{k}, mse_baseline/k{k}
    """
    if eval_horizons is None:
        eval_horizons = list(range(1, T_pred + 1))

    H_max = max(eval_horizons)
    T = gt_slots.shape[0]
    if stride is None:
        stride = H_max

    # Aggregate buckets: per-horizon lists of scalars and per-slot arrays
    results = {k: {
        "sim_model":      [],
        "sim_baseline":   [],
        "mse_model":      [],
        "mse_baseline":   [],
        "per_slot_sims":  [],   # list of (N,) arrays — one per prediction window
    } for k in eval_horizons}

    predictor.eval()
    with torch.no_grad():
        for t_start in range(T_h, T - H_max, stride):
            ctx_slots   = gt_slots[t_start - T_h : t_start]       # (T_h, N, D)
            ctx_actions = actions[t_start - T_h : t_start]         # (T_h, A)
            fut_actions = actions[t_start : t_start + H_max]       # (H_max, A)
            last_slot   = gt_slots[t_start - 1]                    # (N, D) — persistence

            ctx_proprio = (gt_proprio[t_start - T_h : t_start]
                           if gt_proprio is not None else None)    # (T_h, P) or None
            fut_proprio = (gt_proprio[t_start : t_start + H_max]
                           if gt_proprio is not None else None)    # (H_max, P) or None

            if action_mode == "zero":
                ctx_actions = torch.zeros_like(ctx_actions)
                fut_actions = torch.zeros_like(fut_actions)
            elif action_mode == "random":
                ctx_actions = torch.rand_like(ctx_actions) * 2.0 - 1.0
                fut_actions = torch.rand_like(fut_actions) * 2.0 - 1.0

            # NaN check on GT context
            if not ctx_slots.isfinite().all():
                import warnings
                warnings.warn(
                    f"evaluate_metrics: non-finite GT slots at t_start={t_start}, skipping window.",
                    RuntimeWarning, stacklevel=2,
                )
                continue

            pred_future = autoregressive_rollout(
                predictor, ctx_slots, ctx_actions, fut_actions, H_max, device,
                ctx_proprio=ctx_proprio, future_proprio=fut_proprio,
            )  # (H_max, N, D)

            for k in eval_horizons:
                if t_start + k > T:
                    continue
                gt_k   = gt_slots[t_start + k - 1]   # (N, D)
                pred_k = pred_future[k - 1]           # (N, D)

                # NaN check on predictions
                if not pred_k.isfinite().all():
                    import warnings
                    warnings.warn(
                        f"evaluate_metrics: non-finite predicted slots at t_start={t_start}, "
                        f"k={k}. Replacing with zeros for metric computation.",
                        RuntimeWarning, stacklevel=2,
                    )
                    pred_k = torch.zeros_like(pred_k)

                mean_sim, per_slot, _ = hungarian_cosine_sim_detail(pred_k, gt_k)
                results[k]["sim_model"].append(mean_sim)
                results[k]["per_slot_sims"].append(per_slot)
                results[k]["sim_baseline"].append(hungarian_cosine_sim(last_slot, gt_k))
                results[k]["mse_model"].append(hungarian_mse(pred_k, gt_k))
                results[k]["mse_baseline"].append(hungarian_mse(last_slot, gt_k))

    # Aggregate
    summary = {}
    for k, vals in results.items():
        for metric, v in vals.items():
            if not v:
                continue
            if metric == "per_slot_sims":
                # Stack: (W, N) where W = number of prediction windows
                stacked = np.stack(v, axis=0)          # (W, N)
                mean_per_slot = stacked.mean(axis=0)   # (N,)
                summary[f"k{k}/slot_sim_min"]    = float(mean_per_slot.min())
                summary[f"k{k}/slot_sim_median"] = float(np.median(mean_per_slot))
                summary[f"k{k}/slot_sim_max"]    = float(mean_per_slot.max())
                summary[f"k{k}/slot_sim_std"]    = float(mean_per_slot.std())
                # Store per-slot breakdown for downstream analysis
                summary[f"k{k}/slot_sim_per_slot"] = mean_per_slot.tolist()
            else:
                summary[f"k{k}/{metric}"] = float(np.mean(v))
    return summary


# ── Visualization ──────────────────────────────────────────────────────────────

def _attn_overlay(frame_np: np.ndarray, attn: np.ndarray,
                  slot_colors: np.ndarray, patch_h: int, patch_w: int,
                  alpha: float = 0.55) -> np.ndarray:
    """
    Blend a slot segmentation overlay onto a frame.

    frame_np:    (H, W, 3) float [0,1]
    attn:        (N, P) float       — attention weights
    slot_colors: (N, 3) float [0,1]
    Returns: (H, W, 3) float [0,1]
    """
    H, W = frame_np.shape[:2]
    N = attn.shape[0]
    attn_2d = attn.reshape(N, patch_h, patch_w)
    up = np.stack([
        cv2.resize(attn_2d[n], (W, H), interpolation=cv2.INTER_LINEAR)
        for n in range(N)
    ])  # (N, H, W)
    seg = up.argmax(axis=0)                   # (H, W)
    color_map = slot_colors[seg]              # (H, W, 3)
    return np.clip((1 - alpha) * frame_np + alpha * color_map, 0, 1)


def make_comparison_gif(
    frames_disp: torch.Tensor,    # (T, 3, H, W)  [0,1]
    gt_attn:     torch.Tensor,    # (T, N, P)
    gt_slots:    torch.Tensor,    # (T, N, D)
    predictor:   RoboJEPAPredictor,
    vs_model:    VideoSAURWorldModel,
    actions:     torch.Tensor,    # (T, A)
    T_h: int,
    viz_horizon: int,
    out_path: str,
    device: str,
    slot_colors: np.ndarray,
    patch_h: int, patch_w: int,
    fps: int = 5,
    n_windows: int = 6,
    proprio: torch.Tensor | None = None,  # (T, P) — raw proprio, or None
):
    """
    Build a side-by-side comparison GIF across evenly-spaced prediction windows.

    Each GIF frame shows a (4 x (T_h + viz_horizon)) image grid:
      Row 0: actual frames
      Row 1: GT slot overlay
      Row 2: predicted slot overlay — autoregressive rollout for viz_horizon steps
      Row 3: persistence baseline — last context frame's GT slots repeated

    Row 3 lets you directly see whether the predictor is doing better than
    "just copy the last seen frame", which is the hardest baseline to beat.
    The GIF scrolls through n_windows windows from the trajectory.
    """
    T = frames_disp.shape[0]
    H, W = frames_disp.shape[-2:]
    frames_np = frames_disp.permute(0, 2, 3, 1).numpy()  # (T, H, W, 3)
    gt_attn_np = gt_attn.numpy()                           # (T, N, P)

    # Choose evenly-spaced window start positions
    valid_starts = list(range(T_h, T - viz_horizon + 1))
    if not valid_starts:
        print("  [viz] Trajectory too short for visualization, skipping.")
        return
    indices = np.linspace(0, len(valid_starts) - 1, n_windows, dtype=int)
    window_starts = [valid_starts[i] for i in indices]

    gif_frames = []
    predictor.eval()

    with torch.no_grad():
        for t_start in window_starts:
            # ── Collect per-frame panels ───────────────────────────────────────
            raw_panels    = []  # row 0: actual frames
            gt_panels     = []  # row 1: GT overlay
            pred_panels   = []  # row 2: predicted overlay (autoregressive rollout)
            pers_panels   = []  # row 3: persistence baseline

            # History frames: GT attention for all rows
            for t in range(t_start - T_h, t_start):
                fr = frames_np[t]
                at = gt_attn_np[t]
                overlay = _attn_overlay(fr, at, slot_colors, patch_h, patch_w)
                raw_panels.append(fr)
                gt_panels.append(overlay)
                pred_panels.append(overlay)
                pers_panels.append(overlay)

            # Autoregressive rollout for viz_horizon future steps
            ctx_slots_raw  = gt_slots[t_start - T_h : t_start]           # (T_h, N, D)
            ctx_actions_cpu = actions[t_start - T_h : t_start]            # (T_h, A)
            fut_actions_cpu = actions[t_start : t_start + viz_horizon]    # (viz_horizon, A)
            ctx_proprio_cpu = (proprio[t_start - T_h : t_start]
                               if proprio is not None else None)           # (T_h, P) or None
            fut_proprio_cpu = (proprio[t_start : t_start + viz_horizon]
                               if proprio is not None else None)           # (viz_horizon, P) or None

            # mean_norm: used to rescale unit-norm predictor outputs back to VideoSAUR magnitude
            mean_norm = ctx_slots_raw.norm(dim=-1).mean().item()

            pred_future = autoregressive_rollout(
                predictor, ctx_slots_raw, ctx_actions_cpu, fut_actions_cpu,
                viz_horizon, device,
                ctx_proprio=ctx_proprio_cpu,
                future_proprio=fut_proprio_cpu,
            )  # (viz_horizon, N, D) — unit-norm; FAC injection handled inside rollout

            pred_future_rescaled = pred_future * mean_norm
            pred_masks = decode_slots_to_masks(vs_model, pred_future_rescaled, device)  # (viz_horizon, N, P)
            pred_masks_np = pred_masks.numpy()

            # Persistence baseline: last context frame's GT slots + frame, frozen for all future steps.
            # Both the attention map AND the underlying frame are fixed so the panel is truly static —
            # any visual change in pred slots vs persistence is purely from the predictor, not the video.
            last_ctx_attn = gt_attn_np[t_start - 1]          # (N, P) — frozen attention
            last_ctx_frame = frames_np[t_start - 1]           # (H, W, 3) — frozen frame
            pers_overlay = _attn_overlay(last_ctx_frame, last_ctx_attn, slot_colors, patch_h, patch_w)

            for k in range(viz_horizon):
                t = t_start + k
                fr = frames_np[t]
                raw_panels.append(fr)
                gt_panels.append(_attn_overlay(fr, gt_attn_np[t], slot_colors, patch_h, patch_w))
                pred_panels.append(_attn_overlay(fr, pred_masks_np[k], slot_colors, patch_h, patch_w))
                pers_panels.append(pers_overlay)

            # ── Add a thin vertical separator between history and future ──────
            sep = np.ones((H, 3, 3), dtype=np.float32) * 0.15  # dark gray bar

            def add_sep(panels):
                result = []
                for i, p in enumerate(panels):
                    result.append(p)
                    if i == T_h - 1:
                        result.append(sep)
                return result

            row0 = np.concatenate(add_sep(raw_panels),   axis=1)
            row1 = np.concatenate(add_sep(gt_panels),    axis=1)
            row2 = np.concatenate(add_sep(pred_panels),  axis=1)
            row3 = np.concatenate(add_sep(pers_panels),  axis=1)

            # ── Add row labels ─────────────────────────────────────────────────
            lbl_w = 90
            def make_label(text, h):
                lbl = np.ones((h, lbl_w, 3), dtype=np.float32) * 0.95
                cv2.putText(lbl, text, (3, h // 2 + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0.1, 0.1, 0.1), 1, cv2.LINE_AA)
                return lbl

            row0 = np.concatenate([make_label("frames",    H), row0], axis=1)
            row1 = np.concatenate([make_label("GT slots",  H), row1], axis=1)
            row2 = np.concatenate([make_label("pred slots",H), row2], axis=1)
            row3 = np.concatenate([make_label("persist.",  H), row3], axis=1)

            # ── Thin horizontal separator between rows ─────────────────────────
            hsep = np.ones((2, row0.shape[1], 3), dtype=np.float32) * 0.4
            panel = np.concatenate([row0, hsep, row1, hsep, row2, hsep, row3], axis=0)

            # ── Annotate history/future boundary ──────────────────────────────
            label_y = panel.shape[0] - 4
            label_x = lbl_w + T_h * W + 4
            cv2.putText(panel, f"t={t_start}", (label_x, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0.8, 0.2, 0.2), 1, cv2.LINE_AA)

            gif_frames.append((panel * 255).clip(0, 255).astype(np.uint8))

    if gif_frames:
        imageio.mimsave(out_path, gif_frames, fps=fps, loop=0)
        print(f"  Saved viz → {out_path}  ({len(gif_frames)} windows)")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Evaluate C-JEPA predictor on LIBERO")
    p.add_argument("--predictor_ckpt", required=True,
                   help="Path to C-JEPA predictor checkpoint (.pt)")
    p.add_argument("--vs_ckpt", required=True,
                   help="Path to VideoSAUR checkpoint (.pt)")
    p.add_argument("--cfg", default="configs/train/train_cjepa_libero.yaml",
                   help="C-JEPA training config (for predictor and slot encoder params)")
    p.add_argument("--n_trajs",  type=int, default=50,  help="Trajectories to evaluate")
    p.add_argument("--n_viz",    type=int, default=5,   help="Trajectories to visualize")
    p.add_argument("--camera",   default="agentview")
    p.add_argument("--max_T",    type=int, default=300)
    p.add_argument("--chunk_size", type=int, default=20)
    p.add_argument("--fps",      type=int, default=5)
    p.add_argument("--out_dir",  default="outputs/cjepa_eval")
    p.add_argument("--action_ablation", action="store_true",
                   help="Also evaluate with zero and random actions to test action sensitivity")
    p.add_argument("--eval_horizons", default="1,5,10,20,30",
                   help="Comma-separated future steps to evaluate via autoregressive rollout "
                        "(default: 1,5,10,20,30)")
    p.add_argument("--viz_horizon", type=int, default=10,
                   help="Number of future frames to show in GIF visualizations via autoregressive "
                        "rollout (default: 10). Independent of eval_horizons.")
    args = p.parse_args()

    cfg    = OmegaConf.load(args.cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_size    = cfg.data.image_size
    frameskip     = cfg.data.get("frameskip", 1)
    T_h           = cfg.predictor.history_frames
    T_pred        = cfg.predictor.pred_frames
    eval_horizons = [int(x) for x in args.eval_horizons.split(",")]
    patch_h = patch_w = image_size // VideoSAURWorldModel.PATCH_SIZE

    # ── Load VideoSAUR ──────────────────────────────────────────────────────────
    print(f"Loading VideoSAUR: {args.vs_ckpt}")
    vs_cfg = OmegaConf.to_container(cfg, resolve=True)
    vs_model = VideoSAURWorldModel.from_config(vs_cfg).to(device)
    vs_ckpt  = torch.load(args.vs_ckpt, map_location=device)
    state_dict = VideoSAURWorldModel.remap_state_dict(vs_ckpt["model"])
    vs_model.load_state_dict(state_dict)
    vs_model.eval()
    for p_ in vs_model.parameters():
        p_.requires_grad_(False)
    print(f"  VideoSAUR loaded  (num_slots={vs_model.num_slots}  slot_dim={vs_model.slot_dim})")

    # ── Load C-JEPA predictor ───────────────────────────────────────────────────
    print(f"Loading predictor: {args.predictor_ckpt}")
    pred_ckpt  = torch.load(args.predictor_ckpt, map_location=device)
    pred_cfg   = OmegaConf.to_container(cfg.predictor, resolve=True)
    # Infer action_dim from checkpoint weights so the config doesn't need to match.
    if "action_encoder.net.0.weight" in pred_ckpt["predictor"]:
        pred_cfg["action_dim"] = pred_ckpt["predictor"]["action_encoder.net.0.weight"].shape[1]
    predictor  = RoboJEPAPredictor(**pred_cfg).to(device)
    predictor.load_state_dict(pred_ckpt["predictor"])
    predictor.eval()
    print(f"  Predictor loaded  (step={pred_ckpt['step']})")

    # ── Discover test trajectories ──────────────────────────────────────────────
    from src.data.libero100_dataset import find_libero100_demos
    import os
    libero_root = cfg.data.get("libero_root") or os.environ.get("LIBERO_DATASETS_DIR")
    demo_files  = find_libero100_demos(libero_root)

    # Build flat list of (hdf5_path, demo_key) across all files
    all_demos = []
    for f in demo_files:
        with h5py.File(str(f), "r") as hf:
            keys = sorted(hf["data"].keys())
            all_demos.extend([(str(f), k) for k in keys])

    # Use last 10% as test set (matching training split)
    n_test = max(1, len(all_demos) // 10)
    test_demos = all_demos[-n_test:][:args.n_trajs]
    print(f"Evaluating on {len(test_demos)} test trajectories")

    # ── Visualization setup ─────────────────────────────────────────────────────
    viz = VideoSAURVisualizer(
        run_dir=out_dir, num_slots=vs_model.num_slots,
        patch_h=patch_h, patch_w=patch_w, image_size=image_size,
    )

    action_modes = ["gt", "zero", "random"] if args.action_ablation else ["gt"]

    # ── Main evaluation loop ────────────────────────────────────────────────────
    # all_metrics[mode] = list of per-trajectory metric dicts
    all_metrics = {mode: [] for mode in action_modes}
    n_viz_done  = 0

    for i, (hdf5_path, demo_key) in enumerate(test_demos):
        traj_name = f"{Path(hdf5_path).stem}__{demo_key}"
        print(f"[{i+1}/{len(test_demos)}] {traj_name}")

        try:
            frames_disp, frames_model, actions, proprio = load_trajectory(
                hdf5_path, demo_key, args.camera, image_size, frameskip, args.max_T,
            )
            T = frames_disp.shape[0]
            if T < T_h + max(eval_horizons):
                print(f"  Too short ({T} frames, need {T_h + max(eval_horizons)}), skipping")
                continue

            # Encode full trajectory with VideoSAUR
            gt_slots, gt_attn = encode_trajectory(
                vs_model, frames_model, device, args.chunk_size,
            )  # (T, N, D), (T, N, P)
            print(f"  {T} frames  → GT slots {tuple(gt_slots.shape)}")

            # ── Eval 1: latent similarity metrics (per action mode) ────────────
            for mode in action_modes:
                metrics = evaluate_metrics(
                    gt_slots, predictor, actions, T_h, T_pred, device,
                    action_mode=mode,
                    eval_horizons=eval_horizons,
                    gt_proprio=proprio,
                )
                metrics["traj"] = traj_name
                all_metrics[mode].append(metrics)

            # Print per-trajectory summary (GT actions only for brevity)
            gt_m = all_metrics["gt"][-1]
            parts = [f"k{k}: sim={gt_m.get(f'k{k}/sim_model', float('nan')):.3f}"
                     f" (base={gt_m.get(f'k{k}/sim_baseline', float('nan')):.3f})"
                     for k in eval_horizons]
            print(f"  cosine sim [GT actions] — {' | '.join(parts)}")

            # ── Per-slot diagnostic: mask area vs cosine sim ───────────────────
            # Compute GT mask area per slot (fraction of patches owned)
            areas = slot_mask_areas(gt_attn)   # (N,) — mean patch fraction per slot

            # At the shortest horizon, report per-slot sim vs area
            k_diag = eval_horizons[0]
            per_slot_sims_diag = gt_m.get(f"k{k_diag}/slot_sim_per_slot", None)
            if per_slot_sims_diag is not None:
                sims_arr = np.array(per_slot_sims_diag)
                # Rank slots by GT mask area (ascending = smallest first)
                area_rank = np.argsort(areas)
                print(f"  [per-slot @ k={k_diag}]  "
                      f"min_sim={sims_arr.min():.3f}  "
                      f"med_sim={np.median(sims_arr):.3f}  "
                      f"max_sim={sims_arr.max():.3f}  "
                      f"std={sims_arr.std():.3f}")
                print(f"  [slot details]  "
                      + "  ".join(
                          f"s{n}:sim={sims_arr[n]:.3f},area={areas[n]:.3f}"
                          for n in area_rank
                      ))
                # Spearman-style check: do small-area slots have lower sim?
                small_slots  = area_rank[:2]    # 2 smallest
                large_slots  = area_rank[-2:]   # 2 largest
                small_sim    = sims_arr[small_slots].mean()
                large_sim    = sims_arr[large_slots].mean()
                gap = large_sim - small_sim
                flag = " <<< SMALL-OBJECT GAP DETECTED" if gap > 0.08 else ""
                print(f"  [area-sim gap]  small_slots_sim={small_sim:.3f}  "
                      f"large_slots_sim={large_sim:.3f}  gap={gap:+.3f}{flag}")

            # ── Eval 2: visualization ──────────────────────────────────────────
            if n_viz_done < args.n_viz:
                if T < T_h + args.viz_horizon:
                    print(f"  [viz] Trajectory too short for viz_horizon={args.viz_horizon}, skipping")
                    n_viz_done += 1
                else:
                    gif_path = str(out_dir / f"{traj_name}.gif")
                    try:
                        make_comparison_gif(
                            frames_disp, gt_attn, gt_slots, predictor, vs_model,
                            actions, T_h, args.viz_horizon, gif_path, device,
                            viz.slot_colors, patch_h, patch_w,
                            fps=args.fps,
                            proprio=proprio,
                        )
                    except Exception as viz_e:
                        print(f"  [viz WARN] {viz_e}")
                    n_viz_done += 1

        except Exception as e:
            print(f"  [WARN] {e}")
            continue

    if not all_metrics["gt"]:
        print("No trajectories evaluated successfully.")
        return

    # ── Aggregate metrics per mode ──────────────────────────────────────────────
    aggregates = {}
    for mode in action_modes:
        agg = {}
        metric_keys = [k for k in all_metrics[mode][0] if k != "traj"]
        for key in metric_keys:
            vals = [m[key] for m in all_metrics[mode] if key in m]
            agg[f"{key}/mean"] = float(np.mean(vals))
            agg[f"{key}/std"]  = float(np.std(vals))
        aggregates[mode] = agg

    n_trajs = len(all_metrics["gt"])

    # ── Print summary table ─────────────────────────────────────────────────────
    print("\n" + "=" * 75)
    print(f"COSINE SIMILARITY  ({n_trajs} trajectories)")
    print("=" * 75)

    if args.action_ablation:
        print(f"{'k':>5}  {'GT actions':>12}  {'Zero actions':>12}  {'Random actions':>14}  {'Persistence':>11}")
        print("-" * 75)
        for k in eval_horizons:
            gt_sim   = aggregates["gt"].get(f"k{k}/sim_model/mean",   float("nan"))
            zero_sim = aggregates["zero"].get(f"k{k}/sim_model/mean", float("nan"))
            rand_sim = aggregates["random"].get(f"k{k}/sim_model/mean", float("nan"))
            base_sim = aggregates["gt"].get(f"k{k}/sim_baseline/mean", float("nan"))
            flag = " *" if (gt_sim - zero_sim) > 0.01 else "  "
            print(f"k={k:<3}{flag}  {gt_sim:>12.4f}  {zero_sim:>12.4f}  {rand_sim:>14.4f}  {base_sim:>11.4f}")
        print("=" * 75)
        print("  * = GT actions noticeably better than zero actions (gap > 0.01)")
        print("\n  Interpretation:")
        print("    GT ≈ Zero at all horizons  → model is NOT using action information")
        print("    GT >> Zero at long horizons → model IS action-sensitive (good for MPC)")
        print("    GT vs Random: random in [-1,1] looks plausible to the model; GT vs Zero is the cleaner ablation")
    else:
        print(f"{'k':>5}  {'Model (GT actions)':>20}  {'Persistence':>12}  {'MSE model':>10}  {'MSE persist.'}")
        print("-" * 75)
        for k in eval_horizons:
            sim_m = aggregates["gt"].get(f"k{k}/sim_model/mean",    float("nan"))
            sim_b = aggregates["gt"].get(f"k{k}/sim_baseline/mean", float("nan"))
            mse_m = aggregates["gt"].get(f"k{k}/mse_model/mean",    float("nan"))
            mse_b = aggregates["gt"].get(f"k{k}/mse_baseline/mean", float("nan"))
            print(f"k={k:<3}   {sim_m:>20.4f}  {sim_b:>12.4f}  {mse_m:>10.4f}  {mse_b:.4f}")
        print("=" * 75)

        # Per-slot sim distribution table
        print("\nPER-SLOT COSINE SIMILARITY DISTRIBUTION")
        print("=" * 75)
        print(f"{'k':>5}  {'min':>8}  {'median':>8}  {'max':>8}  {'std':>8}  "
              f"{'range(max-min)':>14}")
        print("-" * 75)
        for k in eval_horizons:
            s_min = aggregates["gt"].get(f"k{k}/slot_sim_min/mean",    float("nan"))
            s_med = aggregates["gt"].get(f"k{k}/slot_sim_median/mean", float("nan"))
            s_max = aggregates["gt"].get(f"k{k}/slot_sim_max/mean",    float("nan"))
            s_std = aggregates["gt"].get(f"k{k}/slot_sim_std/mean",    float("nan"))
            s_rng = s_max - s_min if not (np.isnan(s_max) or np.isnan(s_min)) else float("nan")
            print(f"k={k:<3}   {s_min:>8.4f}  {s_med:>8.4f}  {s_max:>8.4f}  "
                  f"{s_std:>8.4f}  {s_rng:>14.4f}")
        print("=" * 75)
        print("  Large range (max-min > 0.15) → per-slot failure, small objects likely worst.")
        print("  Small range → failure is uniform (rollout drift, not object-specific).")

    # ── Save JSON ───────────────────────────────────────────────────────────────
    results_path = out_dir / "metrics.json"
    with open(results_path, "w") as f:
        json.dump({
            "aggregates": aggregates,
            "per_trajectory": {mode: all_metrics[mode] for mode in action_modes},
        }, f, indent=2)
    print(f"\nMetrics saved → {results_path}")
    print(f"GIFs saved    → {out_dir}/*.gif  ({n_viz_done} files)")


if __name__ == "__main__":
    main()
