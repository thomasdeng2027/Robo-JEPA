"""
cjepa_predictor_adapter.py — Adapter wrapping C-JEPA's MaskedSlotPredictor.

Imports directly from ../cjepa/src (no code copied) and adds:
  - Action conditioning: project 7-dim robot actions into slot space
  - Object-level future masking with configurable slot/timestep selection
  - L1 / L2 / cosine loss against frozen target slots
  - Hungarian permutation-invariant matching (from C-JEPA's hungarian.py)

Usage:
    model = RoboJEPAPredictor.from_config(cfg)

    # Training step
    loss, info = model.training_step(slots, actions)

    # Inference
    future_slots = model.predict(slots)  # (B, T_pred, N, D)
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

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
from cjepa_predictor import MaskedSlotPredictor  # noqa: E402
from custom_codes.hungarian import (             # noqa: E402
    hungarian_matching_loss_AP,
    reorder_slots_to_match,
)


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


# ── Main adapter ──────────────────────────────────────────────────────────────

class RoboJEPAPredictor(nn.Module):
    """
    Object-centric world model predictor for LIBERO robot manipulation.

    Architecture:
        1. Optional action conditioning: project actions → slot_dim, prepend as extra slot
        2. MaskedSlotPredictor (from C-JEPA): non-causal transformer over (T, N, D) slots
        3. Loss: L2 / Hungarian matching on masked future slots vs frozen target

    Masking strategy (same as C-JEPA):
        - t=0 always visible (identity anchor)
        - Selected 'masked slots' are hidden at t=1..T_hist+T_pred
        - Unmasked slots: visible at t=0..T_hist, masked at future
        - Loss only on masked-slot positions

    Args:
        num_slots: Number of object slots per frame (N)
        slot_dim: Slot embedding dimension (D)
        history_frames: Number of context frames (T_h)
        pred_frames: Number of future frames to predict (T_p)
        num_masked_slots: How many slots to mask during training
        action_dim: Robot action dimension (7 for LIBERO)
        condition_on_actions: If True, fuse actions into slot sequence
        loss_type: "mse" | "cosine" | "hungarian_mse"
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
        self.loss_type = loss_type

        # Core predictor from C-JEPA
        # When conditioning on actions, we add 1 extra "action slot" per frame
        predictor_slots = num_slots + (1 if condition_on_actions else 0)
        self.predictor = MaskedSlotPredictor(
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
        )

        # Action encoder (optional)
        if condition_on_actions:
            self.action_encoder = ActionEncoder(action_dim, slot_dim)
        else:
            self.action_encoder = None

        self._predictor_slots = predictor_slots

    # ── Action conditioning ──────────────────────────────────────────────────

    def _build_action_slots(
        self, slots: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        """
        Append an 'action slot' to each frame using encoded action.

        slots:   (B, T_h, N, D)
        actions: (B, T_h-1, A)   — action at t takes t→t+1

        Action slot at frame t:
          t=0:      zero vector (no preceding action)
          t=1..T_h: encoded action[t-1]

        Returns: (B, T_h, N+1, D)
        """
        B, T_h, N, D = slots.shape
        act_emb = self.action_encoder(actions)  # (B, T_h-1, D)

        # Prepend zero for t=0
        zero = torch.zeros(B, 1, D, device=slots.device, dtype=slots.dtype)
        act_slots = torch.cat([zero, act_emb], dim=1)  # (B, T_h, D)
        act_slots = act_slots.unsqueeze(2)              # (B, T_h, 1, D)

        return torch.cat([slots, act_slots], dim=2)     # (B, T_h, N+1, D)

    # ── Forward / loss ───────────────────────────────────────────────────────

    def forward(
        self,
        slots: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Training forward pass.

        Args:
            slots:   (B, T_h, N, D) — context slot embeddings
            actions: (B, T_h-1, A) — optional actions for conditioning

        Returns:
            pred:          (B, T_total, N_pred, D) — all predicted positions
            masked_indices: 1-D tensor of slot indices that were masked
        """
        if self.condition_on_actions and actions is not None:
            x = self._build_action_slots(slots, actions)
        else:
            x = slots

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

        # Strip action slot from predictions if present
        if self.condition_on_actions:
            pred_slots = pred[:, :, :self.num_slots, :]  # drop action slot predictions
        else:
            pred_slots = pred

        # Collect masked slot predictions and targets at future frames
        # Masked slots are hidden at t=1..T_total; we supervise at t=T_h..T_total
        # (future positions where we actually predict)
        future_pred = pred_slots[:, T_h:, :, :]    # (B, T_pred, N, D)
        future_target = target_slots[:, T_h:, :, :]  # (B, T_pred, N, D)

        if self.loss_type == "hungarian_mse":
            loss_dict = hungarian_matching_loss_AP(future_pred, future_target)
            loss = loss_dict["pixels_loss"]

        elif self.loss_type == "mse":
            # Selective loss: only on masked slots
            if len(masked_indices) > 0:
                future_pred_m = future_pred[:, :, masked_indices, :]
                future_target_m = future_target[:, :, masked_indices, :]
                loss = F.mse_loss(future_pred_m, future_target_m)
            else:
                loss = F.mse_loss(future_pred, future_target)

        elif self.loss_type == "cosine":
            if len(masked_indices) > 0:
                future_pred_m = future_pred[:, :, masked_indices, :]
                future_target_m = future_target[:, :, masked_indices, :]
            else:
                future_pred_m = future_pred
                future_target_m = future_target
            flat_p = rearrange(future_pred_m, "b t n d -> (b t n) d")
            flat_t = rearrange(future_target_m, "b t n d -> (b t n) d")
            loss = (1 - F.cosine_similarity(flat_p, flat_t, dim=-1)).mean()

        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")

        # Also compute masked-history loss (slots hidden in context window t=1..T_h-1)
        if T_h > 1 and len(masked_indices) > 0:
            hist_pred = pred_slots[:, 1:T_h, masked_indices, :]
            hist_target = target_slots[:, 1:T_h, masked_indices, :]
            hist_loss = F.mse_loss(hist_pred, hist_target)
        else:
            hist_loss = torch.tensor(0.0, device=pred.device)

        total_loss = loss + 0.5 * hist_loss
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
    ) -> tuple[torch.Tensor, dict]:
        """
        One training step.

        Args:
            slots:        (B, T_h, N, D) — context slots (from online encoder)
            target_slots: (B, T_total, N, D) — target slots (from frozen encoder)
            actions:      (B, T_h-1, A) — optional robot actions

        Returns:
            total_loss, info_dict
        """
        pred, masked_indices = self.forward(slots, actions)
        loss_dict = self.compute_loss(pred, target_slots, masked_indices)
        return loss_dict["loss"], loss_dict

    @torch.no_grad()
    def predict(
        self,
        slots: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Inference: predict future slots.

        Args:
            slots:   (B, T_h, N, D)
            actions: (B, T_h-1, A) optional

        Returns:
            future_slots: (B, T_pred, N, D)
        """
        self.eval()
        if self.condition_on_actions and actions is not None:
            x = self._build_action_slots(slots, actions)
        else:
            x = slots

        future = self.predictor.inference(x)  # (B, T_pred, N_pred, D)
        if self.condition_on_actions:
            future = future[:, :, :self.num_slots, :]  # strip action slot
        return future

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
    """Run a single dummy training step to verify the pipeline."""
    B, T_h, T_p, N, D, A = 2, 5, 3, 7, 128, 7
    T_total = T_h + T_p

    model = RoboJEPAPredictor(
        num_slots=N, slot_dim=D, history_frames=T_h, pred_frames=T_p,
        num_masked_slots=2, action_dim=A, condition_on_actions=True,
        loss_type="hungarian_mse", depth=2, heads=4, dim_head=32, mlp_dim=256,
    ).to(device)

    slots = torch.randn(B, T_h, N, D, device=device)
    target = torch.randn(B, T_total, N, D, device=device)
    actions = torch.randn(B, T_h - 1, A, device=device)

    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss, info = model.training_step(slots, target, actions)
    loss.backward()
    opt.step()

    print(f"[dummy_training_step] loss={loss.item():.4f} | "
          f"future={info['future_loss'].item():.4f} | "
          f"history={info['history_loss'].item():.4f}")

    pred = model.predict(slots, actions)
    print(f"[dummy_training_step] inference: {list(slots.shape)} -> {list(pred.shape)}")
    return model


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dummy_training_step(device)
