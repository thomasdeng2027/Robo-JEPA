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

        self._predictor_slots = predictor_slots

    # ── Extra slot conditioning ──────────────────────────────────────────────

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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Training forward pass.

        Args:
            slots:   (B, T_h, N, D) — context slot embeddings
            actions: (B, T_h, A) — optional actions; actions[t] executed at frame t → frame t+1
            proprio: (B, T_h, P) — optional robot proprioceptive state at frame t

        Returns:
            pred:           (B, T_total, N+extras, D)
            masked_indices: 1-D tensor of slot indices that were masked
        """
        x = self._build_extra_slots(slots, actions=actions, proprio=proprio)
        pred, masked_indices = self.predictor(x)
        return pred, masked_indices

    def compute_loss(
        self,
        pred: torch.Tensor,
        target_slots: torch.Tensor,
        masked_indices: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Compute loss on masked slot positions.

        Args:
            pred:           (B, T_total, N_pred, D) — predictor output
            target_slots:   (B, T_total, N, D) — ground-truth slot embeddings
                            (from frozen target encoder; should NOT include action slot)
            masked_indices: 1-D tensor of masked slot indices

        Returns:
            dict with 'loss' and optional breakdown keys
        """
        B, T_total, N_pred, D = pred.shape
        T_h = self.history_frames

        # Strip extra (proprio/action) slots from predictions — supervise only object slots
        pred_slots = pred[:, :, :self.num_slots, :]

        # Collect masked slot predictions and targets at future frames
        # Masked slots are hidden at t=1..T_total; we supervise at t=T_h..T_total
        # (future positions where we actually predict)
        future_pred = pred_slots[:, T_h:, :, :]    # (B, T_pred, N, D)
        future_target = target_slots[:, T_h:, :, :]  # (B, T_pred, N, D)

        if self.loss_type == "hungarian_mse":
            # Loss on ALL future object slots (matches C-JEPA AP with use_hungarian=True)
            loss_dict = hungarian_matching_loss_AP(future_pred, future_target)
            loss = loss_dict["pixels_loss"]

        elif self.loss_type == "mse":
            # Loss on ALL future object slots (matches C-JEPA AP with use_hungarian=False)
            loss = F.mse_loss(future_pred, future_target)

        elif self.loss_type == "cosine":
            flat_p = rearrange(future_pred, "b t n d -> (b t n) d")
            flat_t = rearrange(future_target, "b t n d -> (b t n) d")
            loss = (1 - F.cosine_similarity(flat_p, flat_t, dim=-1)).mean()

        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")

        # History loss: MSE on masked object slots at t=1..T_h-1
        # Matches C-JEPA: loss_masked_history = F.mse_loss(pred_history[:, :, mask_indices, :],
        #                                                   gt_history[:, :, mask_indices, :])
        # Weight 1.0 (equal to future loss) matching C-JEPA's loss = loss_history + loss_future
        if T_h > 1 and len(masked_indices) > 0:
            hist_pred   = pred_slots[:, 1:T_h, masked_indices, :]
            hist_target = target_slots[:, 1:T_h, masked_indices, :]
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
    ) -> tuple[torch.Tensor, dict]:
        """
        One training step.

        Args:
            slots:        (B, T_h, N, D) — context slots (from online encoder)
            target_slots: (B, T_total, N, D) — target slots (from frozen encoder)
            actions:      (B, T_h, A) — optional robot actions
            proprio:      (B, T_h, P) — optional robot proprioceptive state

        Returns:
            total_loss, info_dict
        """
        pred, masked_indices = self.forward(slots, actions=actions, proprio=proprio)
        loss_dict = self.compute_loss(pred, target_slots, masked_indices)
        return loss_dict["loss"], loss_dict

    @torch.no_grad()
    def predict(
        self,
        slots: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
        proprio: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Inference: predict future slots.

        Args:
            slots:   (B, T_h, N, D)
            actions: (B, T_h, A) optional
            proprio: (B, T_h, P) optional

        Returns:
            future_slots: (B, T_pred, N, D)  — object slots only, extras stripped
        """
        self.eval()
        x = self._build_extra_slots(slots, actions=actions, proprio=proprio)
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
