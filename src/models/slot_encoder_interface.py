"""
slot_encoder_interface.py

SlotAttention and LatentProcessor are rewritten to match cjepa's
videosaur/modules/groupers.py and videosaur/modules/video.py exactly.

Other encoder classes (DINOv2SlotEncoder, etc.) are kept below for other uses.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from einops import rearrange


# ── ResidualMLP (matches networks.MLP with initial_layer_norm=True, residual=True) ──

class ResidualMLP(nn.Module):
    """MLP with initial LayerNorm and residual connection.

    Matches: networks.MLP(slot_dim, slot_dim, [hidden_dim], initial_layer_norm=True, residual=True)
    """
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim),
        )
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


# ── SlotAttention (matches groupers.py exactly) ───────────────────────────────

class SlotAttention(nn.Module):
    """Slot Attention — matches cjepa videosaur/modules/groupers.py exactly.

    forward(slots, features, n_iters) — slots first, matching the paper.
    """

    def __init__(
        self,
        inp_dim: int,
        slot_dim: int,
        kvq_dim: Optional[int] = None,
        hidden_dim: Optional[int] = None,
        n_iters: int = 3,
        eps: float = 1e-8,
        use_gru: bool = True,
        use_mlp: bool = True,
    ):
        super().__init__()
        assert n_iters >= 1

        if kvq_dim is None:
            kvq_dim = slot_dim
        if hidden_dim is None:
            hidden_dim = 4 * slot_dim

        self.to_k = nn.Linear(inp_dim, kvq_dim, bias=False)
        self.to_v = nn.Linear(inp_dim, kvq_dim, bias=False)
        self.to_q = nn.Linear(slot_dim, kvq_dim, bias=False)

        self.gru = nn.GRUCell(input_size=kvq_dim, hidden_size=slot_dim) if use_gru else None
        self.mlp = ResidualMLP(slot_dim, hidden_dim) if use_mlp else None

        self.norm_features = nn.LayerNorm(inp_dim)
        self.norm_slots    = nn.LayerNorm(slot_dim)

        self.n_iters = n_iters
        self.eps     = eps
        self.scale   = kvq_dim ** -0.5

    def step(
        self, slots: torch.Tensor, keys: torch.Tensor, values: torch.Tensor
    ):
        """One slot-attention iteration. Matches groupers.py step() exactly.

        GRU hidden state is normed slots (not raw slots) — this is the paper's
        exact implementation.
        """
        slots = self.norm_slots(slots)       # norm BEFORE to_q and before GRU hidden
        queries = self.to_q(slots)

        dots = torch.einsum("bsd,bfd->bsf", queries, keys) * self.scale
        pre_norm_attn = dots.softmax(dim=1)  # (B, N, P) — softmax over slots (competition)
        attn = pre_norm_attn + self.eps
        attn = attn / attn.sum(-1, keepdim=True)  # normalize each slot's weights over patches

        updates = torch.einsum("bsf,bfd->bsd", attn, values)

        if self.gru is not None:
            # slots here is already normed — matches paper's groupers.py step()
            updated = self.gru(updates.flatten(0, 1), slots.flatten(0, 1))
            slots = updated.unflatten(0, slots.shape[:2])
        else:
            slots = slots + updates

        if self.mlp is not None:
            slots = self.mlp(slots)

        return slots, pre_norm_attn

    def forward(
        self,
        slots: torch.Tensor,
        features: torch.Tensor,
        n_iters: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """Matches groupers.py forward() exactly.

        Args:
            slots:    (B, N, slot_dim)  — input slot state (from RandomInit or predictor)
            features: (B, P, inp_dim)   — projected patch features
            n_iters:  override default n_iters if not None

        Returns dict:
            slots: (B, N, slot_dim)
            masks: (B, N, P)  — pre-normalization attention weights
        """
        features = self.norm_features(features)
        keys   = self.to_k(features)
        values = self.to_v(features)

        if n_iters is None:
            n_iters = self.n_iters

        for _ in range(n_iters):
            slots, pre_norm_attn = self.step(slots, keys, values)

        return {"slots": slots, "masks": pre_norm_attn}


# ── LatentProcessor (matches video.py exactly) ────────────────────────────────

class LatentProcessor(nn.Module):
    """Corrector-predictor scheme. Matches cjepa videosaur/modules/video.py exactly.

    At each timestep t:
      1. corrector(slots, features[t], [n_iters override at t=0])
      2. predictor(updated_slots) → predicted_slots for t+1

    Args:
        corrector:                SlotAttention module
        predictor:                TransformerEncoder module (or None = identity)
        first_step_corrector_args: kwargs passed to corrector at t=0 only
                                   (paper: {"n_iters": 3} to override the default 2)
    """

    def __init__(
        self,
        corrector: nn.Module,
        predictor: Optional[nn.Module] = None,
        first_step_corrector_args: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        self.corrector               = corrector
        self.predictor               = predictor
        self.first_step_corrector_args = first_step_corrector_args or {}

    def forward(
        self,
        state:    torch.Tensor,   # (B, N, D) — slots from previous frame (or RandomInit)
        features: torch.Tensor,   # (B, P, D) — projected patch features for current frame
        time_step: Optional[int] = None,
    ):
        """Returns (updated_state, predicted_state, attn).

        Matches video.py LatentProcessor.forward() logic exactly:
          - corrector called with (state, features) — slots first
          - first_step_corrector_args applied at t=0 (extra iterations)
        """
        if time_step == 0 and self.first_step_corrector_args:
            corrector_output = self.corrector(state, features, **self.first_step_corrector_args)
        else:
            corrector_output = self.corrector(state, features)

        updated_state = corrector_output["slots"]
        attn          = corrector_output.get("masks")   # (B, N, P)

        if self.predictor is not None:
            predicted_state = self.predictor(updated_state)
        else:
            predicted_state = updated_state

        return updated_state, predicted_state, attn


# ══════════════════════════════════════════════════════════════════════════════
# Legacy / auxiliary encoders (kept for other uses, not used by VideoSAURWorldModel)
# ══════════════════════════════════════════════════════════════════════════════

class SlotEncoderBase(ABC, nn.Module):
    """Common interface: (B, T, 3, H, W) -> (B, T, N, D)"""

    @property
    @abstractmethod
    def num_slots(self) -> int: ...

    @property
    @abstractmethod
    def slot_dim(self) -> int: ...

    @abstractmethod
    def forward(self, frames: torch.Tensor) -> torch.Tensor: ...

    @torch.no_grad()
    def extract(self, frames: torch.Tensor) -> torch.Tensor:
        self.eval()
        return self.forward(frames)


class DINOv2SlotEncoder(SlotEncoderBase):
    """DINOv2 + SlotAttention (standalone, for non-VideoSAUR uses)."""

    DINO_FEAT_DIM = {
        "facebook/dinov2-small": 384,
        "facebook/dinov2-base":  768,
        "facebook/dinov2-large": 1024,
    }

    def __init__(
        self,
        num_slots: int = 7,
        slot_dim:  int = 128,
        dino_model: str = "facebook/dinov2-small",
        n_iters:   int = 3,
        freeze_dino: bool = True,
        image_size: int = 224,
    ):
        super().__init__()
        self._num_slots = num_slots
        self._slot_dim  = slot_dim

        from transformers import AutoModel
        self.dino = AutoModel.from_pretrained(dino_model)
        self.dino.config.output_hidden_states = True
        feat_dim = self.DINO_FEAT_DIM.get(dino_model, 384)
        self._feat_dim = feat_dim

        if freeze_dino:
            for p in self.dino.parameters():
                p.requires_grad_(False)

        self.proj = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, feat_dim * 2),
            nn.ReLU(),
            nn.Linear(feat_dim * 2, slot_dim),
        )

        self.slot_attention = SlotAttention(
            inp_dim=slot_dim,
            slot_dim=slot_dim,
            n_iters=n_iters,
        )
        # Learned slot initialization for standalone use
        self.slots_mu        = nn.Parameter(torch.randn(1, 1, slot_dim))
        self.slots_log_sigma = nn.Parameter(torch.zeros(1, 1, slot_dim))

    @property
    def num_slots(self): return self._num_slots

    @property
    def slot_dim(self): return self._slot_dim

    def _init_slots(self, B: int) -> torch.Tensor:
        mu    = self.slots_mu.expand(B, self._num_slots, -1)
        sigma = self.slots_log_sigma.exp().expand(B, self._num_slots, -1)
        return mu + sigma * torch.randn_like(mu)

    def _extract_dino_features(self, flat_frames: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out = self.dino(flat_frames, output_hidden_states=True)
        return out.last_hidden_state[:, 1:, :]

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        B, T = frames.shape[:2]
        flat = rearrange(frames, "b t c h w -> (b t) c h w")
        patch_feats = self._extract_dino_features(flat)
        proj_feats  = self.proj(patch_feats)
        slots_init  = self._init_slots(B * T)
        out         = self.slot_attention(slots_init, proj_feats)
        slots_flat  = out["slots"]
        return rearrange(slots_flat, "(b t) n d -> b t n d", b=B, t=T)


class PlaceholderSlotEncoder(SlotEncoderBase):
    """Random outputs — for pipeline smoke-testing."""

    def __init__(self, num_slots: int = 7, slot_dim: int = 128):
        super().__init__()
        self._num_slots = num_slots
        self._slot_dim  = slot_dim

    @property
    def num_slots(self): return self._num_slots

    @property
    def slot_dim(self): return self._slot_dim

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        B, T = frames.shape[:2]
        return torch.randn(B, T, self._num_slots, self._slot_dim,
                           device=frames.device, dtype=frames.dtype)


class VideoSAURSlotEncoder(SlotEncoderBase):
    """
    Pretrained VideoSAUR world model used as a frozen slot encoder.

    Loads a VideoSAURWorldModel checkpoint and wraps encode_recurrent()
    so it satisfies the SlotEncoderBase interface: (B, T, 3, H, W) -> (B, T, N, D).

    The model is always kept in eval mode and all parameters are frozen.
    """

    def __init__(
        self,
        checkpoint_path: str,
        num_slots: int = 7,
        slot_dim: int = 128,
        dino_model: str = "facebook/dinov2-small",
        n_iters: int = 2,
        first_step_n_iters: int = 3,
        predictor_blocks: int = 1,
        predictor_heads: int = 4,
        allocator_blocks: int = 3,
        allocator_heads: int = 4,
        renderer_dim: int = 1024,
        renderer_hidden: list = None,
        image_size: int = 196,
        **kwargs,
    ):
        super().__init__()
        from src.models.videosaur_world_model import VideoSAURWorldModel

        self._num_slots = num_slots
        self._slot_dim  = slot_dim

        self.model = VideoSAURWorldModel(
            num_slots=num_slots,
            slot_dim=slot_dim,
            dino_model=dino_model,
            n_iters=n_iters,
            first_step_n_iters=first_step_n_iters,
            predictor_blocks=predictor_blocks,
            predictor_heads=predictor_heads,
            allocator_blocks=allocator_blocks,
            allocator_heads=allocator_heads,
            renderer_dim=renderer_dim,
            renderer_hidden=renderer_hidden or [1024, 1024],
            image_size=image_size,
        )

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        # Support three checkpoint formats:
        #   1. Our own .pt:       {"model": state_dict, ...}
        #   2. Lightning .ckpt:   {"state_dict": state_dict, ...}
        #   3. Raw state_dict
        state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt))

        # Remap Lightning/cjepa checkpoint keys to our VideoSAURWorldModel layout:
        #   encoder.module.backbone.X  →  dino.X
        #   processor.module.X         →  processor.X
        #   decoder.module.X           →  decoder.X
        if any("encoder.module." in k for k in state_dict):
            def _remap(k: str) -> str:
                k = k.replace("encoder.module.backbone.", "dino.")
                k = k.replace("processor.module.", "processor.")
                k = k.replace("decoder.module.", "decoder.")
                return k
            state_dict = {_remap(k): v for k, v in state_dict.items()}

        # Remap attention keys from older code versions (in_proj_weight → qkv.weight, etc.)
        state_dict = VideoSAURWorldModel.remap_state_dict(state_dict)

        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if missing:
            print(f"[VideoSAURSlotEncoder] {len(missing)} missing keys (decoder renderer — OK for encoding)")
        if unexpected:
            print(f"[VideoSAURSlotEncoder] {len(unexpected)} unexpected keys (ignored)")
        print(f"[VideoSAURSlotEncoder] Loaded checkpoint: {checkpoint_path}")

        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()

    @property
    def num_slots(self): return self._num_slots

    @property
    def slot_dim(self): return self._slot_dim

    def train(self, mode: bool = True):
        """Always stay in eval mode — model is fully frozen."""
        return super().train(False)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """frames: (B, T, 3, H, W) -> slots: (B, T, N, D)"""
        slots, _, _ = self.model.encode_recurrent(frames)
        return slots


def build_slot_encoder(cfg: dict) -> SlotEncoderBase:
    """Instantiate a slot encoder from a config dict (e.g. from OmegaConf)."""
    enc_type = cfg.get("type", "dinov2")
    num_slots = cfg.get("num_slots", 7)
    slot_dim  = cfg.get("slot_dim", 128)

    if enc_type == "dinov2":
        return DINOv2SlotEncoder(
            num_slots=num_slots,
            slot_dim=slot_dim,
            dino_model=cfg.get("dino_model", "facebook/dinov2-small"),
            n_iters=cfg.get("n_iters", 3),
            freeze_dino=cfg.get("freeze", True),
            image_size=cfg.get("image_size", 224),
        )
    elif enc_type == "videosaur":
        return VideoSAURSlotEncoder(
            checkpoint_path=cfg["checkpoint_path"],
            num_slots=num_slots,
            slot_dim=slot_dim,
            dino_model=cfg.get("dino_model", "facebook/dinov2-small"),
            n_iters=cfg.get("n_iters", 2),
            first_step_n_iters=cfg.get("first_step_n_iters", 3),
            predictor_blocks=cfg.get("predictor_blocks", 1),
            predictor_heads=cfg.get("predictor_heads", 4),
            allocator_blocks=cfg.get("allocator_blocks", 3),
            allocator_heads=cfg.get("allocator_heads", 4),
            renderer_dim=cfg.get("renderer_dim", 1024),
            renderer_hidden=cfg.get("renderer_hidden", [1024, 1024]),
            image_size=cfg.get("image_size", 196),
        )
    elif enc_type == "placeholder":
        return PlaceholderSlotEncoder(num_slots=num_slots, slot_dim=slot_dim)
    else:
        raise ValueError(f"Unknown slot encoder type: {enc_type!r}. Choose from: dinov2, videosaur, placeholder")
