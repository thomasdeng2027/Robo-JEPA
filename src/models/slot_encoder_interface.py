"""
slot_encoder_interface.py — Pluggable slot encoder interface.

Wraps any object-centric encoder behind a common API:

    encoder = build_slot_encoder(cfg)
    slots = encoder(frames)  # frames: (B, T, 3, H, W) -> slots: (B, T, N, D)

Encoders available:
  DINOv2SlotEncoder  — DINOv2 ViT (HuggingFace) + SlotAttention. This is the same
                       backbone C-JEPA uses, accessed directly to avoid VideoSAUR's
                       import coupling (its encoders.py uses cjepa-specific paths).
                       Recommended default.
  VideoSAURSlotEncoder — loads a full VideoSAUR checkpoint (encoder+grouper together).
                         Requires a pretrained ckpt and working VideoSAUR import path.
  DINOPatchEncoder   — simplified baseline: frozen timm DINOv2, top-K patch selection
                       as pseudo-slots. No slot attention. Good for quick debugging.
  PlaceholderSlotEncoder — random outputs for pipeline smoke-testing.

Backbone note: C-JEPA uses DINOv2 ViT-Small ("facebook/dinov2-small" via HuggingFace,
or "vit_small_patch14_dinov2.lvd142m" via timm) as a FROZEN feature extractor.
It is a self-supervised vision model, NOT a vision-language model.
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from einops import rearrange

from src.models.slot_mixer_decoder import TransformerEncoder


CJEPA_ROOT = Path(__file__).parents[3] / "cjepa"


# ── Abstract base ─────────────────────────────────────────────────────────────

class SlotEncoderBase(ABC, nn.Module):
    """Common interface: (B, T, 3, H, W) -> (B, T, N, D)"""

    @property
    @abstractmethod
    def num_slots(self) -> int:
        ...

    @property
    @abstractmethod
    def slot_dim(self) -> int:
        ...

    @abstractmethod
    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Args:
            frames: (B, T, 3, H, W) float in [0, 1]
        Returns:
            slots: (B, T, N, D)
        """
        ...

    @torch.no_grad()
    def extract(self, frames: torch.Tensor) -> torch.Tensor:
        """Frozen / no-grad slot extraction for data pre-processing."""
        self.eval()
        return self.forward(frames)


# ── VideoSAUR inference wrapper (no pytorch_lightning / webdataset) ───────────

class _VideoSAURInferenceModel(nn.Module):
    """Minimal wrapper: encoder + initializer + grouper for slot extraction only."""
    def __init__(self, encoder, initializer, grouper):
        super().__init__()
        self.encoder    = encoder
        self.initializer = initializer
        self.grouper    = grouper

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """frames: (B, 3, H, W) -> slots: (B, N, D)"""
        enc_out = self.encoder(frames)
        features = enc_out["features"] if isinstance(enc_out, dict) else enc_out
        B = frames.shape[0]
        slots_init = self.initializer(batch_size=B)
        out = self.grouper(slots_init, features)
        return out["state"]  # (B, N, D)


# ── VideoSAUR wrapper ─────────────────────────────────────────────────────────

class VideoSAURSlotEncoder(SlotEncoderBase):
    """
    Wraps the VideoSAUR model from cjepa/src/third_party/videosaur/.

    VideoSAUR is trained with a frozen DINO ViT backbone and SlotAttention.
    The encoder expects (B*T, 3, H, W) → returns (B*T, N, D) slot embeddings.

    Checkpoint must be provided (VideoSAUR pretrained or fine-tuned checkpoint).
    """

    def __init__(
        self,
        checkpoint_path: str | Path,
        config_path: Optional[str | Path] = None,
        num_slots: int = 7,
        slot_dim: int = 128,
        device: str = "cuda",
        freeze: bool = True,
    ):
        super().__init__()
        self._num_slots = num_slots
        self._slot_dim = slot_dim

        # Load model from checkpoint
        self.model = self._load_model(checkpoint_path, config_path)
        self.model = self.model.to(device)

        if freeze:
            for p in self.model.parameters():
                p.requires_grad_(False)

    def _load_model(self, ckpt_path, config_path):
        """
        Load VideoSAUR encoder + grouper from a checkpoint.

        We import only the modules subpackage (encoders, groupers, networks, utils)
        and bypass models.py / data/ entirely — those pull in pytorch_lightning,
        webdataset, and other training-only deps we don't need for inference.
        """
        from third_party.videosaur.videosaur import configuration as vs_cfg_mod
        from third_party.videosaur.videosaur.modules import utils as vs_utils

        # ── Load config ──────────────────────────────────────────────────────
        cfg_path = config_path or Path(ckpt_path).parent / "config.yaml"
        if not Path(cfg_path).exists():
            raise FileNotFoundError(
                f"No config at {cfg_path}. Pass config_path= explicitly."
            )
        cfg = vs_cfg_mod.load_config(str(cfg_path))

        # ── Build encoder (backbone + output_transform) ───────────────────────
        encoder = vs_utils.build_module(cfg.model.encoder)

        # ── Build slot initializer ────────────────────────────────────────────
        initializer = vs_utils.build_module(cfg.model.initializer)

        # ── Build grouper (SlotAttention + latent_processor) ─────────────────
        grouper = vs_utils.build_module(cfg.model.grouper)

        # ── Combine into a small inference wrapper ────────────────────────────
        model = _VideoSAURInferenceModel(encoder, initializer, grouper)

        # ── Load weights ──────────────────────────────────────────────────────
        state = torch.load(ckpt_path, map_location="cpu")
        state = state.get("state_dict", state)
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing:
            print(f"  [VideoSAUR] {len(missing)} missing keys (e.g. {missing[:3]})")
        return model

    @property
    def num_slots(self) -> int:
        return self._num_slots

    @property
    def slot_dim(self) -> int:
        return self._slot_dim

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """frames: (B, T, 3, H, W) -> slots: (B, T, N, D)"""
        B, T = frames.shape[:2]
        flat = rearrange(frames, "b t c h w -> (b t) c h w")
        out = self.model(flat)
        # VideoSAUR returns dict; key 'slots' or 'state'
        if isinstance(out, dict):
            slots_flat = out.get("slots", out.get("state"))
        else:
            slots_flat = out  # assume (B*T, N, D)
        slots = rearrange(slots_flat, "(b t) n d -> b t n d", b=B, t=T)
        return slots


# ── DINOv2 + SlotAttention (recommended) ─────────────────────────────────────

class SlotAttention(nn.Module):
    """
    Slot Attention module (Locatello et al. 2020).
    Iteratively binds patch features to learnable slot embeddings.

    input:  (B, P, feat_dim)  — P patch features from DINOv2
    output: (B, N, slot_dim)  — N object slots
    """

    def __init__(self, num_slots: int, feat_dim: int, slot_dim: int,
                 n_iters: int = 3, eps: float = 1e-8, use_mlp: bool = True):
        super().__init__()
        self.num_slots = num_slots
        self.slot_dim  = slot_dim
        self.n_iters   = n_iters
        self.eps       = eps
        self.scale     = slot_dim ** -0.5
        self.use_mlp   = use_mlp

        self.slots_mu  = nn.Parameter(torch.randn(1, 1, slot_dim))
        self.slots_log_sigma = nn.Parameter(torch.zeros(1, 1, slot_dim))
        nn.init.xavier_uniform_(self.slots_log_sigma)

        self.norm_input  = nn.LayerNorm(feat_dim)
        self.norm_slots  = nn.LayerNorm(slot_dim)

        self.to_q = nn.Linear(slot_dim, slot_dim, bias=False)
        self.to_k = nn.Linear(feat_dim, slot_dim, bias=False)
        self.to_v = nn.Linear(feat_dim, slot_dim, bias=False)

        self.gru = nn.GRUCell(slot_dim, slot_dim)
        if use_mlp:
            self.norm_pre_ff = nn.LayerNorm(slot_dim)
            self.mlp = nn.Sequential(
                nn.Linear(slot_dim, slot_dim * 4),
                nn.ReLU(),
                nn.Linear(slot_dim * 4, slot_dim),
            )
        else:
            self.norm_pre_ff = None
            self.mlp = None

    def forward(self, features: torch.Tensor, prev_slots: Optional[torch.Tensor] = None,
                return_attn: bool = False, n_iters: int = None):
        """
        Args:
            features:     (B, P, feat_dim)
            prev_slots:   (B, N, slot_dim) or None — if provided, warm-starts from prev_slots
            return_attn:  if True, also return attention maps (B, N, P)
            n_iters:      override self.n_iters if not None
        Returns:
            slots:  (B, N, D)
            attn:   (B, N, P)  — only when return_attn=True
        """
        if prev_slots is not None:
            return self.forward_with_prev(features, prev_slots,
                                          return_attn=return_attn, n_iters=n_iters)

        n_iters = n_iters if n_iters is not None else self.n_iters

        B, P, _ = features.shape
        features = self.norm_input(features)
        k = self.to_k(features)   # (B, P, D)
        v = self.to_v(features)   # (B, P, D)

        # Initialize slots from Gaussian
        mu    = self.slots_mu.expand(B, self.num_slots, -1)
        sigma = self.slots_log_sigma.exp().expand(B, self.num_slots, -1)
        slots = mu + sigma * torch.randn_like(mu)

        attn = None
        for _ in range(n_iters):
            slots_prev = slots
            slots = self.norm_slots(slots)
            q = self.to_q(slots)  # (B, N, D)

            # Attention
            dots = torch.einsum("bnd,bpd->bnp", q, k) * self.scale  # (B, N, P)
            attn = dots.softmax(dim=1) + self.eps                    # (B, N, P)
            attn = attn / attn.sum(dim=-1, keepdim=True)             # normalize over patches

            updates = torch.einsum("bnp,bpd->bnd", attn, v)         # (B, N, D)

            slots = self.gru(
                updates.reshape(B * self.num_slots, self.slot_dim),
                slots_prev.reshape(B * self.num_slots, self.slot_dim),
            ).reshape(B, self.num_slots, self.slot_dim)

            if self.mlp is not None:
                slots = slots + self.mlp(self.norm_pre_ff(slots))

        if return_attn:
            return slots, attn  # (B, N, D), (B, N, P)
        return slots  # (B, N, D)

    def forward_with_prev(
        self,
        features: torch.Tensor,
        prev_slots: Optional[torch.Tensor] = None,
        return_attn: bool = False,
        n_iters: int = None,
    ):
        """
        Like forward(), but warm-starts slot initialization from prev_slots
        instead of sampling from the learned Gaussian distribution.

        This is the key recurrence mechanism: slot state flows forward in time,
        giving each frame's SlotAttention a head start from the previous binding.

        Args:
            features:   (B, P, feat_dim)
            prev_slots: (B, N, slot_dim) or None — if None, falls back to random Gaussian
            return_attn: if True, also return (B, N, P) attention maps
            n_iters:    override self.n_iters if not None

        Returns:
            slots: (B, N, D)
            attn:  (B, N, P)  — only when return_attn=True
        """
        n_iters = n_iters if n_iters is not None else self.n_iters

        B, P, _ = features.shape
        features_normed = self.norm_input(features)
        k = self.to_k(features_normed)
        v = self.to_v(features_normed)

        # Slot initialization: warm-start from previous frame or random Gaussian
        if prev_slots is not None:
            slots = prev_slots  # (B, N, D)
        else:
            mu    = self.slots_mu.expand(B, self.num_slots, -1)
            sigma = self.slots_log_sigma.exp().expand(B, self.num_slots, -1)
            slots = mu + sigma * torch.randn_like(mu)

        attn = None
        for _ in range(n_iters):
            slots_prev = slots
            slots = self.norm_slots(slots)
            q = self.to_q(slots)

            dots = torch.einsum("bnd,bpd->bnp", q, k) * self.scale
            attn = dots.softmax(dim=1) + self.eps
            attn = attn / attn.sum(dim=-1, keepdim=True)

            updates = torch.einsum("bnp,bpd->bnd", attn, v)

            slots = self.gru(
                updates.reshape(B * self.num_slots, self.slot_dim),
                slots_prev.reshape(B * self.num_slots, self.slot_dim),
            ).reshape(B, self.num_slots, self.slot_dim)

            if self.mlp is not None:
                slots = slots + self.mlp(self.norm_pre_ff(slots))

        if return_attn:
            return slots, attn
        return slots


class LatentProcessor(nn.Module):
    """
    Corrector-predictor scheme from VideoSAUR paper.

    At each timestep:
      1. corrector (SlotAttention): refines carried slots using new patch features
         - first frame uses first_step_n_iters iterations for better initialization
      2. predictor (Transformer): predicts slots for next frame

    Args:
        corrector:          SlotAttention module
        predictor:          TransformerEncoder module (or None for identity)
        first_step_n_iters: extra iterations for t=0 (paper: 3, grouper has 2 → total 5 at t=0)
    """
    def __init__(
        self,
        corrector:          nn.Module,
        predictor:          Optional[nn.Module],
        first_step_n_iters: int = 3,
    ):
        super().__init__()
        self.corrector          = corrector
        self.predictor          = predictor
        self.first_step_n_iters = first_step_n_iters

    def forward(
        self,
        state:    torch.Tensor,   # (B, N, D) slots from previous frame
        features: torch.Tensor,   # (B, P, D) projected patch features
        t:        int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            updated_state:   (B, N, D) corrected slots
            predicted_state: (B, N, D) predicted slots for next frame
            attn:            (B, N, P) slot attention weights
        """
        n_iters = self.first_step_n_iters if t == 0 else None
        kwargs  = {"n_iters": n_iters} if n_iters is not None else {}
        # corrector.forward(features, prev_slots, return_attn, n_iters)
        out     = self.corrector(features, prev_slots=state, return_attn=True, **kwargs)
        if isinstance(out, tuple):
            updated_state, attn = out
        else:
            updated_state = out
            attn = None

        if self.predictor is not None:
            predicted_state = self.predictor(updated_state)
        else:
            predicted_state = updated_state

        return updated_state, predicted_state, attn


class DINOv2SlotEncoder(SlotEncoderBase):
    """
    DINOv2 ViT backbone + SlotAttention — the same combination C-JEPA uses,
    loaded directly without going through VideoSAUR's import structure.

    Pipeline:
        frames (B,T,3,H,W)
          → DINOv2 ViT-Small [frozen]  →  patch features (B*T, P, 384)
          → optional MLP projection    →  (B*T, P, slot_dim)
          → SlotAttention              →  slots (B*T, N, slot_dim)
          → reshape                    →  (B, T, N, slot_dim)

    Args:
        num_slots:    N object slots per frame. Default 7.
        slot_dim:     Slot embedding dimension D. Default 128.
        dino_model:   HuggingFace model ID. Default "facebook/dinov2-small" (feat_dim=384).
                      Also works: "facebook/dinov2-base" (feat_dim=768).
        n_iters:      SlotAttention iterations. Default 3.
        freeze_dino:  Keep DINOv2 frozen (recommended). Default True.
        image_size:   Expected input image size in pixels. Affects pos embedding interpolation.
    """

    DINO_FEAT_DIM = {
        "facebook/dinov2-small": 384,
        "facebook/dinov2-base":  768,
        "facebook/dinov2-large": 1024,
    }

    def __init__(
        self,
        num_slots: int = 7,
        slot_dim: int = 128,
        dino_model: str = "facebook/dinov2-small",
        n_iters: int = 3,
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

        # Project DINOv2 features to slot_dim before SlotAttention
        # (matches C-JEPA config: output_transform is a two-layer MLP)
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, feat_dim * 2),
            nn.LayerNorm(feat_dim * 2),
            nn.ReLU(),
            nn.Linear(feat_dim * 2, slot_dim),
            nn.LayerNorm(slot_dim),
        )

        self.slot_attention = SlotAttention(
            num_slots=num_slots,
            feat_dim=slot_dim,
            slot_dim=slot_dim,
            n_iters=n_iters,
        )

    @property
    def num_slots(self) -> int:
        return self._num_slots

    @property
    def slot_dim(self) -> int:
        return self._slot_dim

    def _extract_dino_features(self, flat_frames: torch.Tensor) -> torch.Tensor:
        """
        flat_frames: (B*T, 3, H, W) float [0,1]
        returns:     (B*T, P, feat_dim)  — P patch tokens, CLS removed
        """
        with torch.no_grad() if not self.training else torch.enable_grad():
            out = self.dino(flat_frames, output_hidden_states=True)
        # last_hidden_state: (B*T, 1+P, feat_dim) — index 0 is CLS
        patch_feats = out.last_hidden_state[:, 1:, :]  # (B*T, P, feat_dim)
        return patch_feats

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        frames: (B, T, 3, H, W) float [0,1]
        returns: slots (B, T, N, D)
        """
        B, T = frames.shape[:2]
        flat = rearrange(frames, "b t c h w -> (b t) c h w")

        # DINOv2 features
        patch_feats = self._extract_dino_features(flat)  # (B*T, P, feat_dim)

        # Project to slot_dim
        proj_feats = self.proj(patch_feats)              # (B*T, P, slot_dim)

        # Slot attention
        slots_flat = self.slot_attention(proj_feats)     # (B*T, N, slot_dim)

        slots = rearrange(slots_flat, "(b t) n d -> b t n d", b=B, t=T)
        return slots

    def extract_dino_features(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Public API: extract frozen DINOv2 patch features without going through
        SlotAttention. Used by VideoSAURWorldModel to get prediction targets.

        Args:
            frames: (B, T, 3, H, W)  OR  (B, 3, H, W) for a single frame
        Returns:
            feats: (B, T, P, feat_dim)  OR  (B, P, feat_dim)
        """
        single_frame = frames.dim() == 4
        if single_frame:
            frames = frames.unsqueeze(1)

        B, T = frames.shape[:2]
        flat = rearrange(frames, "b t c h w -> (b t) c h w")  # (B*T, 3, H, W)

        # Process in sub-batches to avoid OOM on large B*T
        chunk = getattr(self, "_dino_chunk_size", 32)
        chunks = []
        with torch.no_grad():
            for i in range(0, flat.shape[0], chunk):
                out = self.dino(flat[i: i + chunk], output_hidden_states=True)
                chunks.append(out.last_hidden_state[:, 1:, :])  # (c, P, feat_dim)
        patch_feats = torch.cat(chunks, dim=0)                  # (B*T, P, feat_dim)

        feats = rearrange(patch_feats, "(b t) p d -> b t p d", b=B, t=T)
        return feats.squeeze(1) if single_frame else feats

    def forward_recurrent(
        self,
        frames_seq: torch.Tensor,
        prev_slots: Optional[torch.Tensor] = None,
        return_attn: bool = False,
        detach_recurrence: bool = False,
    ):
        """
        Process a temporal sequence with recurrent slot state.

        Slot state from frame t warm-starts frame t+1's SlotAttention,
        enabling temporal tracking without resampling the Gaussian each frame.

        Args:
            frames_seq:        (B, T, 3, H, W)
            prev_slots:        (B, N, D) or None — initial state (None = random init at t=0)
            return_attn:       if True, also return (B, T, N, P) attention maps
            detach_recurrence: if True, detach slot state between frames (TBPTT).
                               Saves memory for long sequences; recommended for T > 8.

        Returns:
            slots_seq:  (B, T, N, D)
            attn_seq:   (B, T, N, P)  — only if return_attn=True
        """
        B, T = frames_seq.shape[:2]
        slots_list, attn_list = [], []
        current_slots = prev_slots

        for t in range(T):
            frame = frames_seq[:, t]                            # (B, 3, H, W)

            with torch.no_grad():
                out = self.dino(frame, output_hidden_states=True)
            patch_feats = out.last_hidden_state[:, 1:, :]      # (B, P, feat_dim)
            proj_feats  = self.proj(patch_feats)               # (B, P, slot_dim)

            if return_attn:
                slots, attn = self.slot_attention.forward_with_prev(
                    proj_feats, current_slots, return_attn=True
                )
                attn_list.append(attn)
            else:
                slots = self.slot_attention.forward_with_prev(
                    proj_feats, current_slots, return_attn=False
                )
            slots_list.append(slots)

            # Carry slot state to next frame
            current_slots = slots.detach() if detach_recurrence else slots

        slots_seq = torch.stack(slots_list, dim=1)             # (B, T, N, D)
        if return_attn:
            return slots_seq, torch.stack(attn_list, dim=1)    # (B, T, N, P)
        return slots_seq

    def forward_with_attn(self, frames: torch.Tensor):
        """
        Like forward(), but also returns slot attention maps for visualization.

        Args:
            frames: (B, T, 3, H, W) float [0,1]
        Returns:
            slots: (B, T, N, D)
            attn:  (B, T, N, P)  — P = num_patches, softmax over slots (dim=1)
        """
        B, T = frames.shape[:2]
        flat = rearrange(frames, "b t c h w -> (b t) c h w")
        patch_feats = self._extract_dino_features(flat)  # (B*T, P, feat_dim)
        proj_feats  = self.proj(patch_feats)             # (B*T, P, slot_dim)
        slots_flat, attn_flat = self.slot_attention(proj_feats, return_attn=True)
        slots = rearrange(slots_flat, "(b t) n d -> b t n d", b=B, t=T)
        attn  = rearrange(attn_flat,  "(b t) n p -> b t n p", b=B, t=T)
        return slots, attn

    def load_videosaur_weights(self, checkpoint_path: str | Path):
        """
        Optionally load weights from a VideoSAUR checkpoint into the DINOv2+proj+SlotAttn
        components. Useful if you have a pretrained VideoSAUR ckpt.
        Keys are mapped best-effort; mismatches are ignored (strict=False).
        """
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        state = ckpt.get("state_dict", ckpt)
        # Try loading into dino and slot_attention; projection may not match
        missing, unexpected = self.load_state_dict(state, strict=False)
        print(f"Loaded VideoSAUR weights: {len(missing)} missing, {len(unexpected)} unexpected keys")
        return self


# ── DINO patch baseline (no slot attention) ───────────────────────────────────

class DINOPatchEncoder(SlotEncoderBase):
    """
    Baseline: frozen DINO ViT features → top-K patch clusters as 'slots'.

    This is NOT a proper slot encoder but a quick stand-in for debugging
    the pipeline before VideoSAUR is available.

    Approach:
        1. Extract DINO patch features (B*T, n_patches, feat_dim)
        2. k-means cluster patches into N 'slots' (mean pooling per cluster)
        3. Return (B, T, N, feat_dim) as 'slots'
    """

    def __init__(
        self,
        num_slots: int = 7,
        dino_model: str = "vit_small_patch14_dinov2.lvd142m",
        freeze: bool = True,
    ):
        super().__init__()
        self._num_slots = num_slots
        import timm
        self.backbone = timm.create_model(dino_model, pretrained=True,
                                          features_only=False, num_classes=0)
        self._slot_dim = self.backbone.num_features
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

    @property
    def num_slots(self) -> int:
        return self._num_slots

    @property
    def slot_dim(self) -> int:
        return self._slot_dim

    @torch.no_grad()
    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """frames: (B, T, 3, H, W) -> slots: (B, T, N, D)"""
        B, T = frames.shape[:2]
        flat = rearrange(frames, "b t c h w -> (b t) c h w")
        features = self.backbone.forward_features(flat)  # (B*T, n_patches+1, D)
        # Drop CLS token
        patch_feats = features[:, 1:, :]  # (B*T, P, D)

        # Simple top-N spatial patch selection (every P//N patches)
        P = patch_feats.shape[1]
        stride = max(1, P // self._num_slots)
        slot_indices = [min(i * stride, P - 1) for i in range(self._num_slots)]
        slots_flat = patch_feats[:, slot_indices, :]  # (B*T, N, D)
        slots = rearrange(slots_flat, "(b t) n d -> b t n d", b=B, t=T)
        return slots


# ── Placeholder (identity / random) ──────────────────────────────────────────

class PlaceholderSlotEncoder(SlotEncoderBase):
    """
    Returns random slots — for pipeline smoke-testing without any real encoder.
    """

    def __init__(self, num_slots: int = 7, slot_dim: int = 128):
        super().__init__()
        self._num_slots = num_slots
        self._slot_dim = slot_dim

    @property
    def num_slots(self) -> int:
        return self._num_slots

    @property
    def slot_dim(self) -> int:
        return self._slot_dim

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        B, T = frames.shape[:2]
        return torch.randn(B, T, self._num_slots, self._slot_dim,
                           device=frames.device, dtype=frames.dtype)


# ── Factory ───────────────────────────────────────────────────────────────────

def build_slot_encoder(cfg) -> SlotEncoderBase:
    """
    Build a slot encoder from an omegaconf DictConfig or plain dict.

    Config keys:
        type: "dinov2" | "videosaur" | "dino_patch" | "placeholder"
        num_slots: int
        slot_dim: int
        dino_model: str   HuggingFace model ID (for "dinov2")
                          e.g. "facebook/dinov2-small" (default)
                               "facebook/dinov2-base"
        n_iters: int      SlotAttention iterations (for "dinov2", default 3)
        freeze: bool
        checkpoint_path: str  (for "videosaur")
        config_path: str      (for "videosaur", optional)
    """
    if hasattr(cfg, "_cfg_node"):  # omegaconf OmegaConf
        from omegaconf import OmegaConf
        cfg = OmegaConf.to_container(cfg, resolve=True)

    kind = cfg.get("type", "placeholder")
    num_slots = cfg.get("num_slots", 7)
    slot_dim = cfg.get("slot_dim", 128)
    freeze = cfg.get("freeze", True)

    if kind == "dinov2":
        return DINOv2SlotEncoder(
            num_slots=num_slots,
            slot_dim=slot_dim,
            dino_model=cfg.get("dino_model", "facebook/dinov2-small"),
            n_iters=cfg.get("n_iters", 3),
            freeze_dino=freeze,
        )
    elif kind == "videosaur":
        return VideoSAURSlotEncoder(
            checkpoint_path=cfg["checkpoint_path"],
            config_path=cfg.get("config_path"),
            num_slots=num_slots,
            slot_dim=slot_dim,
            freeze=freeze,
        )
    elif kind == "dino_patch":
        return DINOPatchEncoder(
            num_slots=num_slots,
            dino_model=cfg.get("dino_model", "vit_small_patch14_dinov2.lvd142m"),
            freeze=freeze,
        )
    elif kind == "placeholder":
        return PlaceholderSlotEncoder(num_slots=num_slots, slot_dim=slot_dim)
    else:
        raise ValueError(f"Unknown slot encoder type: {kind}")
