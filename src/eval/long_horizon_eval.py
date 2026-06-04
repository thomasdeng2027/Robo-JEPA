"""
long_horizon_eval.py — evaluate VideoSAURWorldModel on full robot trajectories.

Even though training uses short clips, evaluation runs the model recurrently
over entire trajectories, measuring slot consistency and prediction quality
as a function of rollout length.

Metrics:
    slot_usage_entropy:    H(slot_area_fractions)  — even slots = high entropy
    slot_area:             mean fraction of patches owned by each slot
    temporal_persistence:  mean cosine similarity of slot vectors t→t+1
    switching_rate:        fraction of patches that change slot assignment t→t+1
    pred_loss_vs_step:     prediction MSE at each offset k as rollout grows

Usage:
    from src.eval.long_horizon_eval import LongHorizonEvaluator
    evaluator = LongHorizonEvaluator(model, device="cuda")
    results = evaluator.evaluate(test_trajectories, image_size=224)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import torch
import torch.nn.functional as F

_CAM_KEYS = {
    "agentview": ["agentview_rgb", "agentview_image"],
    "hand":      ["eye_in_hand_rgb", "robot0_eye_in_hand_image"],
}


class LongHorizonEvaluator:
    """
    Runs the VideoSAUR world model recurrently on held-out test trajectories.

    Args:
        model:             VideoSAURWorldModel (or equivalent with encode_recurrent)
        device:            "cuda" | "cpu"
        max_trajectories:  cap on test trajectories to evaluate
        chunk_size:        frames processed at once to avoid OOM on long trajectories
    """

    def __init__(
        self,
        model,
        device:            str = "cuda",
        max_trajectories:  int = 50,
        chunk_size:        int = 20,
    ):
        self.model            = model
        self.device           = device
        self.max_trajectories = max_trajectories
        self.chunk_size       = chunk_size

    # ── Top-level entry point ─────────────────────────────────────────────────

    @torch.no_grad()
    def evaluate(
        self,
        test_trajectories: list[dict],
        image_size: int = 224,
        camera:     str = "agentview",
        max_T:      int = 300,
    ) -> dict:
        """
        Evaluate on all (or max_trajectories) test trajectories.

        Returns summary dict with mean and std of each metric.
        """
        trajs = test_trajectories[:self.max_trajectories]
        if not trajs:
            return {}

        all_results = []
        for i, traj in enumerate(trajs):
            try:
                res = self.evaluate_trajectory(
                    traj["hdf5_path"], traj["demo_key"],
                    image_size=image_size, camera=camera, max_T=max_T,
                )
                res["task_name"]  = traj["task_name"]
                res["T_frames"]   = traj["T_frames"]
                all_results.append(res)
                if (i + 1) % 10 == 0:
                    print(f"  [{i+1}/{len(trajs)}] "
                          f"persist={res['temporal_persistence']:.3f}  "
                          f"switch={res['switching_rate']:.3f}  "
                          f"entropy={res['slot_usage_entropy']:.3f}")
            except Exception as e:
                print(f"  [LongHorizonEval] Warning: trajectory {i} failed: {e}")

        if not all_results:
            return {}

        # Aggregate
        scalar_keys = [k for k, v in all_results[0].items()
                       if isinstance(v, (float, int))]
        summary = {}
        for k in scalar_keys:
            vals = np.array([r[k] for r in all_results if k in r])
            summary[f"{k}/mean"] = float(vals.mean())
            summary[f"{k}/std"]  = float(vals.std())

        # pred_loss_vs_step: aggregate across all trajectories
        if "pred_loss_vs_step" in all_results[0]:
            all_plvs = [r["pred_loss_vs_step"] for r in all_results]
            # Each is a dict {k: [loss_at_step_0, loss_at_step_1, ...]}
            merged: dict[int, list] = {}
            for plvs in all_plvs:
                for k, losses in plvs.items():
                    merged.setdefault(k, []).extend(losses)
            summary["pred_loss_vs_step"] = {
                k: float(np.mean(v)) for k, v in merged.items()
            }

        return summary

    # ── Per-trajectory evaluation ─────────────────────────────────────────────

    @torch.no_grad()
    def evaluate_trajectory(
        self,
        hdf5_path:  str,
        demo_key:   str,
        image_size: int = 224,
        camera:     str = "agentview",
        max_T:      int = 300,
    ) -> dict:
        """Load a full trajectory and run the model recurrently."""
        frames_all = self._load_trajectory(hdf5_path, demo_key, camera,
                                           image_size, max_T)
        T = frames_all.shape[0]

        # Process in chunks to avoid OOM
        all_slots, all_attn, all_target_feats = [], [], []
        prev_slots = None

        for start in range(0, T, self.chunk_size):
            chunk = frames_all[start: start + self.chunk_size]  # (t, 3, H, W)
            x = chunk.unsqueeze(0).to(self.device)              # (1, t, 3, H, W)

            slots, attn, feats = self.model.encode_recurrent(x, prev_slots)
            # slots: (1, t, N, D)
            prev_slots = slots[:, -1].detach()                  # carry forward

            all_slots.append(slots.squeeze(0).cpu())
            all_attn.append(attn.squeeze(0).cpu())
            all_target_feats.append(feats.squeeze(0).cpu())

        slots_seq  = torch.cat(all_slots,        dim=0)  # (T, N, D)
        attn_seq   = torch.cat(all_attn,         dim=0)  # (T, N, P)
        feats_seq  = torch.cat(all_target_feats, dim=0)  # (T, P, feat_dim)

        # Compute all metrics
        N = slots_seq.shape[1]
        P = attn_seq.shape[-1]
        ph = self.model.patch_h
        pw = self.model.patch_w

        metrics = {
            "slot_usage_entropy":   self._slot_entropy(attn_seq),
            "slot_area":            self._slot_area(attn_seq),
            "temporal_persistence": self._temporal_persistence(slots_seq),
            "switching_rate":       self._switching_rate(attn_seq),
            "pred_loss_vs_step":    self._pred_loss_vs_step(
                                        slots_seq, feats_seq,
                                    ),
        }
        return metrics

    # ── Metric implementations ────────────────────────────────────────────────

    def _slot_entropy(self, attn: torch.Tensor) -> float:
        """
        attn: (T, N, P)
        Compute H(p_n) where p_n = mean fraction of patches assigned to slot n.
        High entropy → evenly distributed slots (healthy).
        Low entropy  → slot collapse (bad).
        """
        T, N, P = attn.shape
        # Hard assignment: argmax over N per patch
        seg = attn.argmax(dim=1)       # (T, P)
        # Fraction of patches per slot, averaged over time
        fracs = torch.zeros(N)
        for n in range(N):
            fracs[n] = (seg == n).float().mean()
        # Shannon entropy
        fracs = fracs.clamp(min=1e-10)
        H = -(fracs * fracs.log()).sum().item()
        return H

    def _slot_area(self, attn: torch.Tensor) -> float:
        """
        Std of per-slot patch fractions, averaged over time.

        High std → slots have unequal sizes (healthy: background slot is large,
                   object slots are small and focused).
        Low std  → all slots cover equal area (degenerate uniform tiling).

        Note: mean area is always exactly 1/N by definition (each patch belongs
        to one slot), so we report std as the meaningful signal.
        """
        T, N, P = attn.shape
        seg = attn.argmax(dim=1)  # (T, P)  hard assignment
        stds = []
        for t in range(T):
            areas_t = torch.zeros(N)
            for n in range(N):
                areas_t[n] = (seg[t] == n).float().mean()
            stds.append(areas_t.std().item())
        return float(np.mean(stds))

    def _temporal_persistence(self, slots: torch.Tensor) -> float:
        """
        slots: (T, N, D)
        Mean cosine similarity of each slot's embedding between consecutive frames.
        High value → slots represent stable objects.
        """
        T, N, D = slots.shape
        if T < 2:
            return float("nan")
        s0 = F.normalize(slots[:-1], dim=-1)  # (T-1, N, D)
        s1 = F.normalize(slots[1:],  dim=-1)  # (T-1, N, D)
        cos_sims = (s0 * s1).sum(dim=-1)      # (T-1, N)
        return float(cos_sims.mean().item())

    def _switching_rate(self, attn: torch.Tensor) -> float:
        """
        attn: (T, N, P)
        Fraction of patches that change their dominant slot between consecutive frames.
        Low value → stable temporal slot assignment.
        """
        T, N, P = attn.shape
        if T < 2:
            return float("nan")
        seg = attn.argmax(dim=1)           # (T, P) int
        changed = (seg[1:] != seg[:-1])    # (T-1, P) bool
        return float(changed.float().mean().item())

    def _pred_loss_vs_step(
        self,
        slots_seq: torch.Tensor,   # (T, N, D)
        feats_seq: torch.Tensor,   # (T, P, feat_dim)
    ) -> dict[int, list[float]]:
        """
        For each prediction offset k in model.pred_offsets, compute the MSE
        between predicted features at each valid (t, t+k) pair.

        Returns {k: [mse_at_t0, mse_at_t1, ...]} for diagnostic plotting.
        """
        result: dict[int, list[float]] = {}
        T = slots_seq.shape[0]

        for k in self.model.pred_offsets:
            if k >= T:
                continue
            losses_k = []
            for t in range(T - k):
                slot_t  = slots_seq[t].unsqueeze(0).to(self.device)   # (1, N, D)
                dec_out = self.model.decoder(slot_t)
                pred    = dec_out["reconstruction"][:, :, :feats_seq.shape[-1]]  # (1, P, feat_dim)
                target  = feats_seq[t + k].unsqueeze(0).to(self.device)  # (1, P, feat_dim)
                mse = F.mse_loss(pred, target.detach()).item()
                losses_k.append(mse)
            result[k] = losses_k

        return result

    # ── Data loading ──────────────────────────────────────────────────────────

    def _load_trajectory(
        self,
        hdf5_path: str,
        demo_key:  str,
        camera:    str,
        image_size: int,
        max_T:     int,
    ) -> torch.Tensor:
        """Load frames from a full trajectory. Returns (T, 3, H, W) ImageNet-normalized."""
        import torch.nn.functional as F_fn

        cam_candidates = _CAM_KEYS.get(camera, [camera])
        with h5py.File(hdf5_path, "r") as f:
            obs = f["data"][demo_key]["obs"]
            cam_key = next((c for c in cam_candidates if c in obs), None)
            if cam_key is None:
                raise KeyError(f"No camera key for '{camera}'. Available: {list(obs.keys())}")
            T_total = obs[cam_key].shape[0]
            T = min(T_total, max_T)
            raw = obs[cam_key][:T]  # (T, H, W, 3) uint8

        raw = raw[:, ::-1].copy()  # flip vertical (OpenGL convention)
        t = torch.from_numpy(raw.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
        H, W = t.shape[-2:]
        if H != image_size or W != image_size:
            t = F_fn.interpolate(t, size=(image_size, image_size),
                                 mode="bilinear", align_corners=False)
        # ImageNet normalization — must match training
        mean = t.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std  = t.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        t = (t - mean) / std
        return t
