"""
videosaur_world_model.py — VideoSAUR world model matching the paper's YTVIS+DINOv2 setup.

Architecture:
    RGB frames (B, T, 3, H, W)
    → DINOv2-small [frozen]    → patch_feats (B, T, P, 384)
                                  key_feats   (B, T, P, 384)  [second-to-last hidden state]
    → MLP projection           → proj_feats  (B, T, P, slot_dim)
    → LatentProcessor (recurrent corrector-predictor):
        corrector: SlotAttention(n_iters=2, use_mlp=False)
        predictor: TransformerEncoder(n_blocks=1, n_heads=4)
        first_step_n_iters=3
    → SlotMixerDecoder         → recons (B, T, P, feat_dim + num_patches)
    → Loss:
        loss_featrec: MSE(recons[:,:,:feat_dim], patch_feats)
        loss_timesim: CrossEntropy(recons[:,:,feat_dim:], FeatureTimeSimilarity targets)

Trained parameters: MLP projection + SlotAttention + predictor Transformer + SlotMixerDecoder.
DINOv2 stays frozen throughout.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from src.models.slot_encoder_interface import SlotAttention, LatentProcessor
from src.models.slot_mixer_decoder import SlotMixerDecoder, TransformerEncoder


class VideoSAURWorldModel(nn.Module):
    """
    VideoSAUR world model: DINOv2 + recurrent SlotAttention + SlotMixerDecoder.

    Matches the paper's YTVIS/DINOv2 config (ytvis_dinov2.yml).

    Args:
        num_slots:           N  number of object slots
        slot_dim:            D  slot embedding dimension (paper: 64)
        dino_model:          HuggingFace model ID for frozen backbone
        n_iters:             corrector SlotAttention iterations per frame (paper: 2)
        first_step_n_iters:  extra corrector iters at t=0 (paper: 3, total 5 at t=0)
        predictor_blocks:    Transformer blocks in predictor (paper: 1)
        predictor_heads:     attention heads in predictor (paper: 4)
        allocator_blocks:    SlotMixerDecoder allocator Transformer blocks (paper: 3)
        allocator_heads:     SlotMixerDecoder allocator heads (paper: 4)
        renderer_dim:        SlotMixerDecoder renderer output dim (paper: 1024)
        renderer_hidden:     SlotMixerDecoder renderer MLP hidden dims (paper: [1024, 1024])
        image_size:          input image size (determines patch grid)
        timesim_weight:      weight for temporal similarity loss (paper: 0.1)
        timesim_temperature: softmax temperature for time-similarity targets (paper: 0.15)
        detach_recurrence:   detach slot state between frames (TBPTT)
    """

    DINO_FEAT_DIM = {
        "facebook/dinov2-small": 384,
        "facebook/dinov2-base":  768,
        "facebook/dinov2-large": 1024,
    }
    PATCH_SIZE = 14  # DINOv2 uses 14px patches

    def __init__(
        self,
        num_slots:           int        = 7,
        slot_dim:            int        = 64,
        dino_model:          str        = "facebook/dinov2-small",
        n_iters:             int        = 2,
        first_step_n_iters:  int        = 3,
        predictor_blocks:    int        = 1,
        predictor_heads:     int        = 4,
        allocator_blocks:    int        = 3,
        allocator_heads:     int        = 4,
        renderer_dim:        int        = 1024,
        renderer_hidden:     list[int]  = None,
        image_size:          int        = 224,
        timesim_weight:      float      = 0.1,
        timesim_temperature: float      = 0.15,
        detach_recurrence:   bool       = False,
    ):
        super().__init__()
        self.num_slots           = num_slots
        self.slot_dim            = slot_dim
        self.timesim_weight      = timesim_weight
        self.timesim_temperature = timesim_temperature
        self.detach_recurrence   = detach_recurrence
        renderer_hidden          = renderer_hidden or [1024, 1024]

        self.dino_feat_dim = self.DINO_FEAT_DIM.get(dino_model, 384)
        self.patch_h = image_size // self.PATCH_SIZE
        self.patch_w = image_size // self.PATCH_SIZE
        self.num_patches = self.patch_h * self.patch_w

        # ── Frozen DINOv2 backbone ────────────────────────────────────────────
        from transformers import AutoModel
        self.dino = AutoModel.from_pretrained(dino_model)
        self.dino.config.output_hidden_states = True
        for p in self.dino.parameters():
            p.requires_grad_(False)

        # Cache references to block-12 modules for key extraction (paper: vit_block_keys12)
        # Dinov2 HF layout: dino.encoder.layer[11].attention.attention.key / .norm1
        self._dino_layer12     = self.dino.encoder.layer[11]
        self._dino_attn12      = self._dino_layer12.attention.attention  # Dinov2SelfAttention
        self._dino_norm1_12    = self._dino_layer12.norm1

        # ── MLP projection: feat_dim → slot_dim ──────────────────────────────
        feat_dim = self.dino_feat_dim
        self.proj = nn.Sequential(
            nn.Linear(feat_dim, feat_dim * 2),
            nn.LayerNorm(feat_dim * 2),
            nn.ReLU(),
            nn.Linear(feat_dim * 2, slot_dim),
            nn.LayerNorm(slot_dim),
        )

        # ── Corrector: SlotAttention (no MLP, paper uses use_mlp=False) ──────
        corrector = SlotAttention(
            num_slots=num_slots,
            feat_dim=slot_dim,
            slot_dim=slot_dim,
            n_iters=n_iters,
            use_mlp=False,
        )

        # ── Predictor: single-layer Transformer ──────────────────────────────
        predictor = TransformerEncoder(
            dim=slot_dim,
            n_blocks=predictor_blocks,
            n_heads=predictor_heads,
        )

        # ── LatentProcessor: corrector + predictor ────────────────────────────
        self.latent_processor = LatentProcessor(
            corrector=corrector,
            predictor=predictor,
            first_step_n_iters=first_step_n_iters,
        )

        # ── SlotMixerDecoder ──────────────────────────────────────────────────
        # outp_dim = feat_dim (reconstruction target) + num_patches (timesim logits)
        outp_dim = feat_dim + self.num_patches
        self.decoder = SlotMixerDecoder(
            num_slots=num_slots,
            slot_dim=slot_dim,
            outp_dim=outp_dim,
            num_patches=self.num_patches,
            allocator_blocks=allocator_blocks,
            allocator_heads=allocator_heads,
            renderer_hidden=renderer_hidden,
            renderer_dim=renderer_dim,
        )

    # ── Feature extraction ────────────────────────────────────────────────────

    @torch.no_grad()
    def _extract_dino_features(
        self, flat_frames: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Extract frozen DINOv2 features.

        Args:
            flat_frames: (B*T, 3, H, W)
        Returns:
            patch_feats: (B*T, P, feat_dim)  — last hidden state patch tokens
            key_feats:   (B*T, P, feat_dim)  — second-to-last hidden state (proxy for keys)
        """
        out = self.dino(flat_frames, output_hidden_states=True)
        # last_hidden_state[:, 1:] — strip CLS token → vit_block12
        patch_feats = out.last_hidden_state[:, 1:]       # (B*T, P, feat_dim)
        # Exact paper key extraction (vit_block_keys12):
        #   hidden_states[-2] = input to block 12 (pre-block hidden state, includes CLS)
        #   apply norm1 then key projection, strip CLS
        hidden_pre12 = out.hidden_states[-2]             # (B*T, 1+P, feat_dim)
        normed       = self._dino_norm1_12(hidden_pre12) # (B*T, 1+P, feat_dim)
        key_feats    = self._dino_attn12.key(normed)[:, 1:]  # (B*T, P, feat_dim)
        return patch_feats, key_feats

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        frames:     torch.Tensor,
        prev_slots: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Full forward pass: encode + decode + compute loss.

        Args:
            frames:     (B, T, 3, H, W)
            prev_slots: (B, N, D) or None — carry slot state across clips

        Returns dict:
            loss:           scalar  — total loss
            loss_featrec:   scalar  — feature reconstruction MSE loss
            loss_timesim:   scalar  — temporal similarity cross-entropy loss
            slots:          (B, T, N, D)
            attn:           (B, T, N, P)
            patch_feats:    (B, T, P, feat_dim)  frozen DINOv2 patch features
        """
        B, T = frames.shape[:2]

        # 1. Extract frozen DINOv2 features for all frames
        flat = rearrange(frames, "b t c h w -> (b t) c h w")
        patch_feats_flat, key_feats_flat = self._extract_dino_features(flat)
        patch_feats = rearrange(patch_feats_flat, "(b t) p d -> b t p d", b=B, t=T)
        key_feats   = rearrange(key_feats_flat,   "(b t) p d -> b t p d", b=B, t=T)

        # 2. Project patch features to slot_dim
        proj_feats = self.proj(patch_feats_flat)          # (B*T, P, slot_dim)
        proj_feats = rearrange(proj_feats, "(b t) p d -> b t p d", b=B, t=T)

        # 3. Run LatentProcessor recurrently over T frames
        slots_list, attn_list = [], []

        # Initialize slot state
        if prev_slots is not None:
            current_state = prev_slots
        else:
            # Sample initial slots from learned Gaussian
            corrector = self.latent_processor.corrector
            mu    = corrector.slots_mu.expand(B, self.num_slots, -1)
            sigma = corrector.slots_log_sigma.exp().expand(B, self.num_slots, -1)
            current_state = mu + sigma * torch.randn_like(mu)

        for t in range(T):
            feats_t = proj_feats[:, t]   # (B, P, slot_dim)
            updated, predicted, attn = self.latent_processor(current_state, feats_t, t)
            slots_list.append(updated)
            attn_list.append(attn)
            # Carry predicted state to next frame
            current_state = predicted.detach() if self.detach_recurrence else predicted

        slots_seq = torch.stack(slots_list, dim=1)   # (B, T, N, D)
        attn_seq  = torch.stack(attn_list,  dim=1)   # (B, T, N, P)

        # 4. Decode each frame's slots
        flat_slots = rearrange(slots_seq, "b t n d -> (b t) n d")
        recons_flat, _ = self.decoder(flat_slots)    # (B*T, P, outp_dim)
        recons = rearrange(recons_flat, "(b t) p o -> b t p o", b=B, t=T)

        # 5. Compute losses
        losses = self._compute_loss(recons, patch_feats, key_feats)

        return {
            "loss":         losses["total"],
            "loss_featrec": losses["featrec"],
            "loss_timesim": losses["timesim"],
            "slots":        slots_seq,
            "attn":         attn_seq,
            "patch_feats":  patch_feats,
        }

    @torch.no_grad()
    def encode_recurrent(
        self,
        frames:     torch.Tensor,
        prev_slots: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Inference-only recurrent encode. Suitable for long-horizon evaluation.

        Returns:
            slots:       (B, T, N, D)
            attn:        (B, T, N, P)
            patch_feats: (B, T, P, feat_dim)
        """
        B, T = frames.shape[:2]
        flat = rearrange(frames, "b t c h w -> (b t) c h w")
        patch_feats_flat, _ = self._extract_dino_features(flat)
        patch_feats = rearrange(patch_feats_flat, "(b t) p d -> b t p d", b=B, t=T)

        proj_feats_flat = self.proj(patch_feats_flat)
        proj_feats = rearrange(proj_feats_flat, "(b t) p d -> b t p d", b=B, t=T)

        slots_list, attn_list = [], []
        if prev_slots is not None:
            current_state = prev_slots
        else:
            corrector = self.latent_processor.corrector
            mu    = corrector.slots_mu.expand(B, self.num_slots, -1)
            sigma = corrector.slots_log_sigma.exp().expand(B, self.num_slots, -1)
            current_state = mu + sigma * torch.randn_like(mu)

        for t in range(T):
            feats_t = proj_feats[:, t]
            updated, predicted, attn = self.latent_processor(current_state, feats_t, t)
            slots_list.append(updated)
            attn_list.append(attn)
            current_state = predicted.detach()

        slots_seq = torch.stack(slots_list, dim=1)
        attn_seq  = torch.stack(attn_list,  dim=1)
        return slots_seq, attn_seq, patch_feats

    # ── Loss ─────────────────────────────────────────────────────────────────

    def _compute_loss(
        self,
        recons:      torch.Tensor,   # (B, T, P, feat_dim + num_patches)
        patch_feats: torch.Tensor,   # (B, T, P, feat_dim)
        key_feats:   torch.Tensor,   # (B, T, P, feat_dim)
    ) -> dict:
        feat_dim    = self.dino_feat_dim
        num_patches = self.num_patches
        B, T = recons.shape[:2]

        # ── Feature reconstruction loss ───────────────────────────────────────
        rec_pred   = recons[:, :, :, :feat_dim]         # (B, T, P, feat_dim)
        rec_target = patch_feats.detach()               # (B, T, P, feat_dim)
        loss_featrec = F.mse_loss(rec_pred, rec_target)

        # ── Temporal similarity loss ──────────────────────────────────────────
        # logits: (B, T, P, P) — predict similarity from t to t+1
        # only compute for t = 0..T-2 (predicting t+1)
        loss_timesim = torch.tensor(0.0, device=recons.device)
        if T > 1 and self.timesim_weight > 0:
            sim_logits = recons[:, :T-1, :, feat_dim:]  # (B, T-1, P, P)

            # Build soft targets from key features at t and t+1
            kf_t   = key_feats[:, :T-1]                 # (B, T-1, P, feat_dim)
            kf_tp1 = key_feats[:, 1:  ]                 # (B, T-1, P, feat_dim)
            kf_t   = F.normalize(kf_t,   dim=-1)
            kf_tp1 = F.normalize(kf_tp1, dim=-1)
            # cosine similarity: (B, T-1, P, P)
            sim_targets = torch.einsum("btpd,btqd->btpq", kf_t, kf_tp1)
            sim_targets = (sim_targets / self.timesim_temperature).softmax(dim=-1).detach()

            # Cross-entropy: flatten (B*T-1*P) x P
            BT1, P = B * (T - 1), num_patches
            logits_flat  = sim_logits.reshape(BT1 * P, P)
            targets_flat = sim_targets.reshape(BT1 * P, P)
            loss_timesim = -(targets_flat * logits_flat.log_softmax(dim=-1)).sum(dim=-1).mean()

        total = loss_featrec + self.timesim_weight * loss_timesim
        return {"total": total, "featrec": loss_featrec, "timesim": loss_timesim}

    # ── Utilities ─────────────────────────────────────────────────────────────

    def trainable_parameters(self) -> list:
        """Return only the parameters that should be optimized (excludes frozen DINOv2)."""
        params = []
        params += list(self.proj.parameters())
        params += list(self.latent_processor.parameters())
        params += list(self.decoder.parameters())
        return params

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    def total_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @classmethod
    def from_config(cls, cfg) -> "VideoSAURWorldModel":
        """Build from omegaconf DictConfig or plain dict."""
        if hasattr(cfg, "_metadata"):  # OmegaConf
            from omegaconf import OmegaConf
            cfg = OmegaConf.to_container(cfg, resolve=True)

        m = cfg.get("model", cfg)  # support both nested and flat configs
        return cls(
            num_slots           = m.get("num_slots",           7),
            slot_dim            = m.get("slot_dim",            64),
            dino_model          = m.get("dino_model",          "facebook/dinov2-small"),
            n_iters             = m.get("n_iters",             2),
            first_step_n_iters  = m.get("first_step_n_iters",  3),
            predictor_blocks    = m.get("predictor_blocks",    1),
            predictor_heads     = m.get("predictor_heads",     4),
            allocator_blocks    = m.get("allocator_blocks",    3),
            allocator_heads     = m.get("allocator_heads",     4),
            renderer_dim        = m.get("renderer_dim",        1024),
            renderer_hidden     = m.get("renderer_hidden",     [1024, 1024]),
            image_size          = m.get("image_size",          224),
            timesim_weight      = m.get("timesim_weight",      0.1),
            timesim_temperature = m.get("timesim_temperature", 0.15),
            detach_recurrence   = m.get("detach_recurrence",   False),
        )
