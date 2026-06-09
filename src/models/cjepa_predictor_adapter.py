"""
cjepa_predictor_adapter.py — Adapter wrapping C-JEPA's MaskedSlot_AP_Predictor.

Follows the C-JEPA AP (action + proprio) training setup from
cjepa/src/train/train_causalwm_AP_node_pusht_slot.py, adapted for LIBERO:

  - Uses MaskedSlot_AP_Predictor (excludes action slot from masking)
  - Action conditioning: project 7-dim robot actions → slot_dim, append as extra slot
  - Loss: Hungarian MSE on all future object slots + equal-weight MSE on masked history slots
  - Hungarian permutation-invariant matching (from C-JEPA's hungarian.py)

Key differences from base C-JEPA (pusht):
  - 1 extra slot (action only, no proprio) vs 2 extra slots in pusht
  - 7-dim end-effector actions vs 2-dim pusht actions
  - VideoSAUR frozen slot encoder vs videosaur/savi

Usage:
    model = RoboJEPAPredictor.from_config(cfg)

    # Training step
    loss, info = model.training_step(slots, target_slots, actions)

    # Inference
    future_slots = model.predict(slots, actions)  # (B, T_pred, N, D)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

# ── Resolve C-JEPA root and inject into sys.path ──────────────────────────────
CJEPA_ROOT = Path(__file__).parents[3] / "cjepa"
CJEPA_SRC  = CJEPA_ROOT / "src"
if not CJEPA_ROOT.exists():
    raise FileNotFoundError(
        f"C-JEPA repo not found at {CJEPA_ROOT.resolve()}. "
        "Clone it at the same level as Robo-JEPA."
    )
# Add cjepa/src so we can import cjepa_predictor and custom_codes directly
if str(CJEPA_SRC) not in sys.path:
    sys.path.insert(0, str(CJEPA_SRC))

# Import C-JEPA components (no 'src.' prefix — we're inside cjepa/src)
from cjepa_predictor import MaskedSlot_AP_Predictor  # noqa: E402
from custom_codes.hungarian import (                 # noqa: E402
    hungarian_matching_loss_AP,
    reorder_slots_to_match,
)


# ── Predictor subclass: exclude trailing extra slots from masking ─────────────

class _RoboMaskedSlotPredictor(MaskedSlot_AP_Predictor):
    """
    MaskedSlot_AP_Predictor with configurable number of extra (non-object) slots
    to exclude from masking.

    C-JEPA's original AP predictor hard-codes num_slots-2 (proprio + action).
    LIBERO has no proprio, so we exclude only the last 1 slot (action).
    """

    def __init__(self, *args, num_extra_slots: int = 1, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_extra_slots = num_extra_slots

    def get_mask_indices(self, batch_size, device):
        # Use global numpy RNG (not a fresh RandomState each call) so different
        # slots are masked each step rather than always the same fixed indices.
        eligible = self.num_slots - self.num_extra_slots
        masked_indices = np.random.choice(eligible, self.num_masked_slots, replace=False)
        is_slot_masked = torch.zeros(self.num_slots, dtype=torch.bool, device=device)
        is_slot_masked[masked_indices] = True
        return is_slot_masked, torch.from_numpy(masked_indices).to(device)

    # ── Future Action Conditioning (FAC) ──────────────────────────────────────

    def prepare_input_fac(
        self,
        x: torch.Tensor,
        future_extras: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Future Action Conditioning variant of prepare_input.

        The base prepare_input leaves ALL future positions as query tokens (mask +
        time_pos + anchor).  Here we additionally overwrite the extra slots
        (proprio, action — the last num_extra_slots indices) at future timesteps
        with the real encoded future action/proprio embeddings.  Object slots at
        future timesteps remain as query tokens, so the model must predict them
        given the future action context.

        Args:
            x:             (B, T_h, S, D)           — full history (object + extra slots)
            future_extras: (B, T_pred, num_extra, D) — encoded future action/proprio
        Returns:
            final_input:    (B, T_total, S, D)
            masked_indices: 1-D tensor of masked slot indices
        """
        # Start from the base history-only preparation
        final_input, masked_indices = self.prepare_input(x)   # (B, T_total, S, D)

        B, T_hist, S, D = x.shape
        T_pred    = self.pred_frames
        num_extra = future_extras.shape[2]
        extra_start = S - num_extra   # first index of extra (proprio/action) slots

        # Time positional embeddings for the future positions
        # time_pos_embed: (1, T_total, 1, D)
        future_time_pe = self.time_pos_embed[:, T_hist:T_hist + T_pred, 0, :]  # (1, T_pred, D)

        for i in range(num_extra):
            slot_idx = extra_start + i
            final_input[:, T_hist:T_hist + T_pred, slot_idx, :] = (
                future_extras[:, :T_pred, i, :] + future_time_pe
            )

        return final_input, masked_indices

    def forward_fac(
        self,
        x: torch.Tensor,
        future_extras: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Training forward with future action conditioning."""
        from einops import rearrange
        B, T_hist, S, D = x.shape
        x_input, masked_indices = self.prepare_input_fac(x, future_extras)
        x_flat   = rearrange(x_input, 'b t s d -> b (t s) d')
        out_flat = self.transformer(x_flat)
        out = rearrange(out_flat, 'b (t s) d -> b t s d', t=self.total_frames, s=S)
        out = self.to_out(out)
        return out, masked_indices

    @torch.no_grad()
    def inference_fac(
        self,
        x: torch.Tensor,
        future_extras: torch.Tensor,
    ) -> torch.Tensor:
        """
        Inference with future action conditioning.

        Mirrors MaskedSlotPredictor.inference() but injects real action/proprio
        embeddings into the future extra-slot positions so the transformer can
        condition on them when predicting future object slots.

        Args:
            x:             (B, T_h, S, D)           — fully visible history
            future_extras: (B, T_pred, num_extra, D) — candidate future action/proprio
        Returns:
            (B, T_pred, S, D) — predicted slots for future frames (object + extra stripped
                                 by caller)
        """
        from einops import rearrange
        B, T_hist, S, D = x.shape
        T_pred    = self.pred_frames
        T_total   = T_hist + T_pred
        num_extra = future_extras.shape[2]
        extra_start = S - num_extra

        inf_time_pos = self.time_pos_embed[:, -T_total:, :, :]   # (1, T_total, 1, D)

        # Anchor queries from t=0
        anchors       = x[:, 0, :, :]
        anchor_queries = self.id_projector(anchors)              # (B, S, D)

        # History: all real data + time PE (no masking at inference)
        input_history = x + inf_time_pos[:, :T_hist, :, :]      # (B, T_h, S, D)

        # Future base: mask token + time PE + anchor query for every slot
        tokens_grid = self.mask_token.expand(B, T_pred, S, D)
        pos_grid    = inf_time_pos[:, T_hist:, :, :].expand(B, T_pred, S, D)
        anchor_grid = anchor_queries.unsqueeze(1).expand(B, T_pred, S, D)
        input_future = tokens_grid + pos_grid + anchor_grid      # (B, T_pred, S, D)

        # Overwrite extra slots with real future cues
        future_time_pe = inf_time_pos[:, T_hist:, 0, :]          # (1, T_pred, D)
        for i in range(num_extra):
            slot_idx = extra_start + i
            input_future[:, :, slot_idx, :] = (
                future_extras[:, :T_pred, i, :] + future_time_pe
            )

        full_input = torch.cat([input_history, input_future], dim=1)  # (B, T_total, S, D)
        x_flat     = rearrange(full_input, 'b t s d -> b (t s) d')
        out_flat   = self.transformer(x_flat)
        out        = rearrange(out_flat, 'b (t s) d -> b t s d', t=T_total, s=S)
        out        = self.to_out(out)
        return out[:, T_hist:, :, :]                              # (B, T_pred, S, D)


# ── Action encoder ────────────────────────────────────────────────────────────

class ActionEncoder(nn.Module):
    """
    Project robot actions [dx, dy, dz, droll, dpitch, dyaw, gripper]
    to slot_dim so they can be concatenated or added to slot embeddings.
    """

    def __init__(self, action_dim: int = 7, slot_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(action_dim, slot_dim),
            nn.LayerNorm(slot_dim),
            nn.GELU(),
            nn.Linear(slot_dim, slot_dim),
        )
        self.action_dim = action_dim
        self.slot_dim = slot_dim

    def forward(self, actions: torch.Tensor) -> torch.Tensor:
        """
        Args:
            actions: (B, T-1, A)
        Returns:
            action_emb: (B, T-1, slot_dim)
        """
        return self.net(actions)


# ── Proprio encoder ───────────────────────────────────────────────────────────

class ProprioEncoder(nn.Module):
    """Project robot proprioceptive state to slot_dim."""

    def __init__(self, proprio_dim: int = 8, slot_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(proprio_dim, slot_dim),
            nn.LayerNorm(slot_dim),
            nn.GELU(),
            nn.Linear(slot_dim, slot_dim),
        )

    def forward(self, proprio: torch.Tensor) -> torch.Tensor:
        """Args: proprio (B, T, P) → (B, T, slot_dim)"""
        return self.net(proprio)


class InverseModel(nn.Module):
    """
    Predict the action that caused a transition from z_t to z_{t+1}.

    Input:  (z_t_mean, delta) where delta = z_pred_{t+1}_mean - z_t_mean
            Each is the mean over object slots → size slot_dim.
            Concatenated → size 2*slot_dim.
    Output: a_hat of shape (action_dim,).
    """

    def __init__(self, slot_dim: int = 128, action_dim: int = 28):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * slot_dim, slot_dim),
            nn.GELU(),
            nn.Linear(slot_dim, action_dim),
        )

    def forward(self, z: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """Args: z (B, D), delta (B, D) → (B, A)"""
        return self.net(torch.cat([z, delta], dim=-1))


# ── Main adapter ──────────────────────────────────────────────────────────────

class RoboJEPAPredictor(nn.Module):
    """
    Object-centric world model predictor for LIBERO robot manipulation.

    Mirrors the C-JEPA AP training setup (train_causalwm_AP_node_pusht_slot.py):
        1. Slot sequence: (B, T_h, N+1, D) — N object slots + 1 action slot per frame
        2. Masking: _RoboMaskedSlotPredictor samples only from object slots (never the action slot)
        3. Predictor: non-causal transformer over the full (T_total, N+1, D) token sequence
        4. Loss: Hungarian MSE on all N future object slots
                + MSE on masked object slots in history frames (equal weight, matching C-JEPA)

    Args:
        num_slots: Number of object slots per frame (N) — must match slot encoder
        slot_dim: Slot embedding dimension (D)
        history_frames: Number of context frames (T_h)
        pred_frames: Number of future frames to predict (T_p)
        num_masked_slots: How many object slots to mask during training
        action_dim: Robot action dimension (7 for LIBERO end-effector)
        condition_on_actions: If True, append encoded action as extra slot
        loss_type: "hungarian_mse" (default, matches C-JEPA) | "mse" | "cosine"
        norm_weighted_loss: If True, upweight small slots in the loss using the inverse
            of their pre-normalisation L2 norm as a proxy for spatial extent.  Small
            objects (mug, tool) tend to have smaller raw slot norms; weighting by 1/norm
            amplifies their gradient contribution relative to large background slots.
            Weights are normalised to mean=1 so the overall loss scale is preserved.
            Disable (default) for a clean diagnostic baseline; enable for v6c_r2.
        depth: Transformer depth
        heads: Attention heads
        mlp_dim: FFN hidden dim
    """

    def __init__(
        self,
        num_slots: int = 7,
        slot_dim: int = 128,
        history_frames: int = 5,
        pred_frames: int = 3,
        num_masked_slots: int = 2,
        action_dim: int = 7,
        proprio_dim: int = 0,       # 0 = no proprio node; 8 = ee_pos+ee_ori+gripper
        condition_on_actions: bool = True,
        loss_type: str = "hungarian_mse",
        norm_weighted_loss: bool = False,
        future_action_conditioning: bool = False,  # FAC: inject future actions as visible tokens
        lambda_contrast: float = 0.0,   # v6e: contrastive action loss weight
        contrast_margin: float = 0.5,   # v6e: hinge margin (in squared slot-mean distance)
        lambda_inverse: float = 0.0,    # v6f: inverse dynamics loss weight
        depth: int = 6,
        heads: int = 8,
        dim_head: int = 64,
        mlp_dim: int = 2048,
        dropout: float = 0.1,
        seed: int = 42,
    ):
        super().__init__()

        self.num_slots = num_slots
        self.slot_dim = slot_dim
        self.history_frames = history_frames
        self.pred_frames = pred_frames
        self.num_masked_slots = num_masked_slots
        self.condition_on_actions = condition_on_actions
        self.proprio_dim = proprio_dim
        self.loss_type = loss_type
        self.norm_weighted_loss = norm_weighted_loss
        self.future_action_conditioning = future_action_conditioning
        self.lambda_contrast = lambda_contrast
        self.contrast_margin = contrast_margin
        self.lambda_inverse  = lambda_inverse

        # Extra slots appended per frame: [proprio (opt), action (opt)]
        # Order matches C-JEPA: proprio first, then action — both excluded from masking.
        num_extra_slots = (1 if condition_on_actions else 0) + (1 if proprio_dim > 0 else 0)
        predictor_slots = num_slots + num_extra_slots
        self.predictor = _RoboMaskedSlotPredictor(
            num_slots=predictor_slots,
            slot_dim=slot_dim,
            history_frames=history_frames,
            pred_frames=pred_frames,
            num_masked_slots=num_masked_slots,
            seed=seed,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            dropout=dropout,
            num_extra_slots=num_extra_slots,
        )

        # Proprio encoder (optional)
        self.proprio_encoder = ProprioEncoder(proprio_dim, slot_dim) if proprio_dim > 0 else None

        # Action encoder (optional)
        self.action_encoder = ActionEncoder(action_dim, slot_dim) if condition_on_actions else None

        # Inverse dynamics model (v6f)
        self.inverse_model = (
            InverseModel(slot_dim, action_dim) if lambda_inverse > 0 else None
        )

        self._predictor_slots = predictor_slots

    # ── Extra slot conditioning ──────────────────────────────────────────────

    def _build_future_extras(
        self,
        future_actions: Optional[torch.Tensor],   # (B, T_pred, A)
        future_proprio: Optional[torch.Tensor],   # (B, T_pred, P)
    ) -> Optional[torch.Tensor]:
        """
        Encode future action/proprio into extra slot embeddings for FAC.

        Returns: (B, T_pred, num_extra, D)  or  None if both inputs are None.
        """
        extras = []
        if self.proprio_encoder is not None and future_proprio is not None:
            extras.append(self.proprio_encoder(future_proprio).unsqueeze(2))  # (B, T_pred, 1, D)
        if self.action_encoder is not None and future_actions is not None:
            extras.append(self.action_encoder(future_actions).unsqueeze(2))   # (B, T_pred, 1, D)
        return torch.cat(extras, dim=2) if extras else None

    def _build_extra_slots(
        self,
        slots: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Append proprio and/or action slots to each frame.

        Order: [object_slots..., proprio_slot (opt), action_slot (opt)]
        Matches C-JEPA: proprio first, action last — both excluded from masking.

        slots:   (B, T, N, D)
        actions: (B, T, A)  — action[t] executed at frame t → frame t+1
        proprio: (B, T, P)  — robot state at frame t

        Returns: (B, T, N+num_extra, D)
        """
        extra = []
        if self.proprio_encoder is not None and proprio is not None:
            extra.append(self.proprio_encoder(proprio).unsqueeze(2))  # (B, T, 1, D)
        if self.action_encoder is not None and actions is not None:
            extra.append(self.action_encoder(actions).unsqueeze(2))   # (B, T, 1, D)
        if extra:
            return torch.cat([slots] + extra, dim=2)
        return slots

    # ── Forward / loss ───────────────────────────────────────────────────────

    def forward(
        self,
        slots: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        future_actions: Optional[torch.Tensor] = None,   # (B, T_pred, A) — FAC only
        future_proprio: Optional[torch.Tensor] = None,   # (B, T_pred, P) — FAC only
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Training forward pass.

        Args:
            slots:          (B, T_h, N, D) — context slot embeddings
            actions:        (B, T_h, A)    — optional context actions
            proprio:        (B, T_h, P)    — optional context proprioception
            future_actions: (B, T_pred, A) — future actions for FAC (ignored if FAC=False)
            future_proprio: (B, T_pred, P) — future proprio for FAC (ignored if FAC=False)

        Returns:
            pred:           (B, T_total, N+extras, D)
            masked_indices: 1-D tensor of slot indices that were masked
        """
        x = self._build_extra_slots(slots, actions=actions, proprio=proprio)
        if self.future_action_conditioning:
            future_extras = self._build_future_extras(future_actions, future_proprio)
            if future_extras is not None:
                pred, masked_indices = self.predictor.forward_fac(x, future_extras)
                return pred, masked_indices
        pred, masked_indices = self.predictor(x)
        return pred, masked_indices

    def compute_loss(
        self,
        pred: torch.Tensor,
        target_slots: torch.Tensor,
        masked_indices: torch.Tensor,
        slot_weights: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Compute loss on masked slot positions.

        Args:
            pred:           (B, T_total, N_pred, D) — predictor output
            target_slots:   (B, T_total, N, D) — ground-truth slot embeddings
                            (from frozen target encoder; should NOT include action slot)
            masked_indices: 1-D tensor of masked slot indices
            slot_weights:   (B, T_total, N) optional — per-slot loss weights (mean≈1).
                            Used when norm_weighted_loss=True. If None, all slots are
                            weighted equally.

        Returns:
            dict with 'loss' and optional breakdown keys
        """
        B, T_total, N_pred, D = pred.shape
        T_h = self.history_frames

        # NaN guard — skip batch if encoder produced degenerate slots
        if not pred.isfinite().all() or not target_slots.isfinite().all():
            import warnings
            warnings.warn(
                "compute_loss: non-finite values in pred or target_slots — returning zero loss. "
                "Check slot encoder output for NaN/inf.",
                RuntimeWarning,
                stacklevel=2,
            )
            zero = torch.tensor(0.0, device=pred.device, requires_grad=True)
            return {"loss": zero, "future_loss": zero, "history_loss": zero}

        # Strip extra (proprio/action) slots from predictions — supervise only object slots
        pred_slots = pred[:, :, :self.num_slots, :]

        # Collect masked slot predictions and targets at future frames
        # Masked slots are hidden at t=1..T_total; we supervise at t=T_h..T_total
        # (future positions where we actually predict)
        future_pred   = pred_slots[:, T_h:, :, :]      # (B, T_pred, N, D)
        future_target = target_slots[:, T_h:, :, :]    # (B, T_pred, N, D)
        future_weights = (slot_weights[:, T_h:, :] if slot_weights is not None else None)

        if self.loss_type == "hungarian_mse":
            # Loss on ALL future object slots (matches C-JEPA AP with use_hungarian=True)
            loss_dict = hungarian_matching_loss_AP(
                future_pred, future_target, slot_weights=future_weights,
            )
            loss = loss_dict["pixels_loss"]

        elif self.loss_type == "mse":
            # Loss on ALL future object slots (matches C-JEPA AP with use_hungarian=False)
            if future_weights is not None:
                # Weight each slot's squared error by its per-slot weight
                sq_err = (future_pred - future_target) ** 2  # (B, T_pred, N, D)
                w = future_weights.unsqueeze(-1)              # (B, T_pred, N, 1)
                loss = (sq_err * w).mean()
            else:
                loss = F.mse_loss(future_pred, future_target)

        elif self.loss_type == "cosine":
            flat_p = rearrange(future_pred, "b t n d -> (b t n) d")
            flat_t = rearrange(future_target, "b t n d -> (b t n) d")
            cos_loss = 1 - F.cosine_similarity(flat_p, flat_t, dim=-1)  # (B*T_pred*N,)
            if future_weights is not None:
                flat_w = rearrange(future_weights, "b t n -> (b t n)")
                loss = (cos_loss * flat_w).mean()
            else:
                loss = cos_loss.mean()

        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")

        # History loss: MSE on masked object slots at t=1..T_h-1
        # Matches C-JEPA: loss_masked_history = F.mse_loss(pred_history[:, :, mask_indices, :],
        #                                                   gt_history[:, :, mask_indices, :])
        # Weight 1.0 (equal to future loss) matching C-JEPA's loss = loss_history + loss_future
        if T_h > 1 and len(masked_indices) > 0:
            hist_pred   = pred_slots[:, 1:T_h, masked_indices, :]
            hist_target = target_slots[:, 1:T_h, masked_indices, :]
            if slot_weights is not None:
                hist_w  = slot_weights[:, 1:T_h, :][:, :, masked_indices].unsqueeze(-1)
                sq_err  = (hist_pred - hist_target) ** 2
                hist_loss = (sq_err * hist_w).mean()
            else:
                hist_loss = F.mse_loss(hist_pred, hist_target)
        else:
            hist_loss = torch.tensor(0.0, device=pred.device)

        total_loss = loss + hist_loss
        return {
            "loss": total_loss,
            "future_loss": loss,
            "history_loss": hist_loss,
        }

    def training_step(
        self,
        slots: torch.Tensor,
        target_slots: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        slot_weights: Optional[torch.Tensor] = None,
        future_actions: Optional[torch.Tensor] = None,   # (B, T_pred, A) — FAC only
        future_proprio: Optional[torch.Tensor] = None,   # (B, T_pred, P) — FAC only
    ) -> tuple[torch.Tensor, dict]:
        """
        One training step.

        Args:
            slots:          (B, T_h, N, D)     — context slots (from online encoder)
            target_slots:   (B, T_total, N, D) — target slots (from frozen encoder)
            actions:        (B, T_h, A)         — optional context robot actions
            proprio:        (B, T_h, P)         — optional context proprioception
            slot_weights:   (B, T_total, N)     — optional per-slot loss weights
            future_actions: (B, T_pred, A)      — future actions for FAC conditioning
            future_proprio: (B, T_pred, P)      — future proprio for FAC conditioning

        Returns:
            total_loss, info_dict
        """
        pred, masked_indices = self.forward(
            slots, actions=actions, proprio=proprio,
            future_actions=future_actions, future_proprio=future_proprio,
        )
        loss_dict = self.compute_loss(pred, target_slots, masked_indices,
                                      slot_weights=slot_weights)
        total_loss = loss_dict["loss"]
        T_h = slots.shape[1]

        # ── Contrastive action loss (v6e) ────────────────────────────────────
        # Shuffle actions along batch dim; require different predicted futures.
        # L_contrast = mean(max(0, margin - ||mean_slots(pos) - mean_slots(neg)||²))
        contrast_loss = torch.tensor(0.0, device=slots.device)
        if self.lambda_contrast > 0 and actions is not None:
            B = slots.shape[0]
            idx_neg     = torch.randperm(B, device=slots.device)
            actions_neg = actions[idx_neg]
            with torch.enable_grad():
                pred_neg, _ = self.forward(slots, actions=actions_neg, proprio=proprio)
            # First predicted future frame, object slots only
            pos_fut = pred[:, T_h, :self.num_slots, :].mean(dim=1)      # (B, D)
            neg_fut = pred_neg[:, T_h, :self.num_slots, :].mean(dim=1)  # (B, D)
            dist_sq = (pos_fut - neg_fut).pow(2).sum(dim=-1)            # (B,)
            contrast_loss = F.relu(self.contrast_margin - dist_sq).mean()
            total_loss = total_loss + self.lambda_contrast * contrast_loss

        # ── Inverse dynamics loss (v6f) ──────────────────────────────────────
        # Predict the last context action from (z_t, z_pred_{t+1} - z_t).
        # Gradients flow through the predictor and action encoder.
        inverse_loss = torch.tensor(0.0, device=slots.device)
        if self.lambda_inverse > 0 and self.inverse_model is not None and actions is not None:
            z_t    = slots[:, -1, :self.num_slots, :].mean(dim=1).detach()   # (B, D)
            z_next = pred[:, T_h, :self.num_slots, :].mean(dim=1)            # (B, D)
            delta  = z_next - z_t                                             # (B, D)
            a_hat  = self.inverse_model(z_t, delta)                          # (B, A)
            a_true = actions[:, -1]                                           # (B, A)
            inverse_loss = F.mse_loss(a_hat, a_true)
            total_loss = total_loss + self.lambda_inverse * inverse_loss

        loss_dict["loss"]          = total_loss
        loss_dict["contrast_loss"] = contrast_loss.detach()
        loss_dict["inverse_loss"]  = inverse_loss.detach()
        return total_loss, loss_dict

    @torch.no_grad()
    def predict(
        self,
        slots: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
        future_actions: Optional[torch.Tensor] = None,   # (B, T_pred, A) — FAC only
        future_proprio: Optional[torch.Tensor] = None,   # (B, T_pred, P) — FAC only
    ) -> torch.Tensor:
        """
        Inference: predict future slots.

        Args:
            slots:          (B, T_h, N, D)
            actions:        (B, T_h, A)    optional context actions
            proprio:        (B, T_h, P)    optional context proprio
            future_actions: (B, T_pred, A) candidate future actions for FAC
            future_proprio: (B, T_pred, P) candidate future proprio for FAC

        Returns:
            future_slots: (B, T_pred, N, D) — object slots only, extras stripped
        """
        self.eval()
        x = self._build_extra_slots(slots, actions=actions, proprio=proprio)
        if self.future_action_conditioning:
            future_extras = self._build_future_extras(future_actions, future_proprio)
            if future_extras is not None:
                future = self.predictor.inference_fac(x, future_extras)
                return future[:, :, :self.num_slots, :]
        future = self.predictor.inference(x)          # (B, T_pred, N+extras, D)
        return future[:, :, :self.num_slots, :]        # strip proprio/action slots

    # ── Factory ─────────────────────────────────────────────────────────────

    @classmethod
    def from_config(cls, cfg) -> "RoboJEPAPredictor":
        """Build from omegaconf DictConfig or plain dict."""
        if hasattr(cfg, "_cfg_node"):
            from omegaconf import OmegaConf
            cfg = OmegaConf.to_container(cfg, resolve=True)
        return cls(**cfg)


# ── Utility: dummy training loop sanity check ─────────────────────────────────

def dummy_training_step(device: str = "cpu"):
    """Run a single dummy training step to verify the full pipeline including proprio."""
    B, T_h, T_p, N, D, A, P = 2, 5, 3, 7, 128, 28, 8
    T_total = T_h + T_p

    model = RoboJEPAPredictor(
        num_slots=N, slot_dim=D, history_frames=T_h, pred_frames=T_p,
        num_masked_slots=2, action_dim=A, proprio_dim=P, condition_on_actions=True,
        loss_type="hungarian_mse", depth=2, heads=4, dim_head=32, mlp_dim=256,
    ).to(device)

    slots   = torch.randn(B, T_h, N, D, device=device)
    target  = torch.randn(B, T_total, N, D, device=device)
    actions = torch.randn(B, T_h, A, device=device)
    proprio = torch.randn(B, T_h, P, device=device)

    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss, info = model.training_step(slots, target, actions=actions, proprio=proprio)
    loss.backward()
    opt.step()

    print(f"[dummy_training_step] loss={loss.item():.4f} | "
          f"future={info['future_loss'].item():.4f} | "
          f"history={info['history_loss'].item():.4f}")

    pred = model.predict(slots, actions=actions, proprio=proprio)
    print(f"[dummy_training_step] inference: {list(slots.shape)} -> {list(pred.shape)}")
    assert pred.shape == (B, T_p, N, D), f"Wrong output shape: {pred.shape}"
    print("[dummy_training_step] shape check OK")
    return model


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dummy_training_step(device)
