"""
videosaur_world_model.py — VideoSAUR world model matching the paper's CLEVRER config.

Architecture matches clevrer_dinov2.yml exactly:
    RGB frames (B, T, 3, H, W)
    → DINOv2-small [frozen]   → patch_feats (B*T, P, 384), key_feats (B*T, P, 384)
    → two_layer_mlp [trained] → proj_feats  (B*T, P, slot_dim)
    → SlotAttention (corrector, use_mlp=False, n_iters=2)   [warm-started from prev frame]
    → TransformerEncoder (predictor, 1 block, 4 heads)
    → SlotMixerDecoder (allocator 3-block Transformer, renderer MLP[1024,1024],
                         use_layer_norms=True, pos_embed_mode='add')
    → Losses:
        loss_featrec: MSE(recons[:feat_dim], patch_feats)
        loss_timesim: CrossEntropy(FeatureTimeSimilarity targets, threshold→-inf)

Key paper details (verified against clevrer_dinov2.yml + source):
  - NO positional embedding added to features before SlotAttention
    (DINOv2 already encodes position; paper's FrameEncoder has no pos_embed)
  - Timesim threshold=0.0: cosine similarities < 0 become -inf before softmax
  - SlotMixerDecoder: use_layer_norms=True (LayerNorm on q, k, and memory)
  - RandomInit: learnable mean + log_std, initialized to (0, dim**-0.5)
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from src.models.slot_encoder_interface import SlotAttention, LatentProcessor
from src.models.slot_mixer_decoder import build_slot_mixer_decoder, TransformerEncoder


# ── RandomInit (matches paper's initializers.py) ──────────────────────────────

class RandomInit(nn.Module):
    """Learnable Gaussian slot initializer (paper: RandomInit)."""

    def __init__(self, n_slots: int, dim: int):
        super().__init__()
        self.n_slots = n_slots
        self.dim = dim
        self.mean    = nn.Parameter(torch.zeros(1, 1, dim))
        self.log_std = nn.Parameter(torch.log(torch.ones(1, 1, dim) * dim ** -0.5))

    def forward(self, batch_size: int) -> torch.Tensor:
        noise = torch.randn(batch_size, self.n_slots, self.dim, device=self.mean.device)
        return self.mean + noise * self.log_std.exp()   # (B, N, D)


# ── Main model ────────────────────────────────────────────────────────────────

class VideoSAURWorldModel(nn.Module):
    """
    VideoSAUR world model matching the paper's CLEVRER/YTVIS config exactly.

    Args:
        num_slots:           N  (CLEVRER: 7)
        slot_dim:            D  (CLEVRER: 128, YTVIS: 64)
        dino_model:          HuggingFace DINOv2 model (CLEVRER: dinov2-small)
        n_iters:             corrector SlotAttention iterations (paper: 2)
        first_step_n_iters:  iterations at t=0 (paper: 3)
        predictor_blocks:    Transformer predictor depth (paper: 1)
        predictor_heads:     predictor attention heads (paper: 4)
        allocator_blocks:    SlotMixerDecoder allocator depth (paper: 3)
        allocator_heads:     allocator attention heads (paper: 4)
        renderer_dim:        renderer MLP output dim (paper: 1024)
        renderer_hidden:     renderer MLP hidden dims (paper: [1024, 1024])
        image_size:          input image size in pixels (CLEVRER: 196)
        timesim_weight:      timesim loss weight (CLEVRER: 0.3, YTVIS: 0.1)
        timesim_temperature: timesim softmax temperature (paper: 0.15)
        timesim_threshold:   cosine sim < threshold → -inf before softmax (paper: 0.0)
        detach_recurrence:   detach predicted slots between frames (TBPTT)
    """

    DINO_FEAT_DIM = {
        "facebook/dinov2-small": 384,
        "facebook/dinov2-base":  768,
        "facebook/dinov2-large": 1024,
    }
    PATCH_SIZE = 14

    def __init__(
        self,
        num_slots:           int       = 7,
        slot_dim:            int       = 128,
        dino_model:          str       = "facebook/dinov2-small",
        n_iters:             int       = 2,
        first_step_n_iters:  int       = 3,
        predictor_blocks:    int       = 1,
        predictor_heads:     int       = 4,
        allocator_blocks:    int       = 3,
        allocator_heads:     int       = 4,
        attn_scale_exp:      float     = -0.5,
        renderer_dim:        int       = 1024,
        renderer_hidden:     list[int] = None,
        image_size:          int       = 196,
        timesim_weight:      float     = 0.3,
        timesim_temperature: float     = 0.15,
        timesim_threshold:   float     = 0.0,
        diversity_weight:    float     = 0.0,
        entropy_weight:      float     = 0.0,
        detach_recurrence:   bool      = False,
    ):
        super().__init__()
        feat_dim = self.DINO_FEAT_DIM.get(dino_model, 384)
        patch_h  = image_size // self.PATCH_SIZE
        patch_w  = image_size // self.PATCH_SIZE

        self.num_slots           = num_slots
        self.slot_dim            = slot_dim
        self.feat_dim            = feat_dim
        self.patch_h             = patch_h
        self.patch_w             = patch_w
        self.num_patches         = patch_h * patch_w
        self.pred_offsets        = [1, 2, 4]
        self.timesim_weight      = timesim_weight
        self.timesim_temperature = timesim_temperature
        self.timesim_threshold   = timesim_threshold
        self.diversity_weight    = diversity_weight
        self.entropy_weight      = entropy_weight
        self.detach_recurrence   = detach_recurrence
        renderer_hidden          = renderer_hidden or [1024, 1024]

        # ── Frozen DINOv2 backbone ────────────────────────────────────────────
        from transformers import AutoModel
        self.dino = AutoModel.from_pretrained(dino_model)
        self.dino.config.output_hidden_states = True
        for p in self.dino.parameters():
            p.requires_grad_(False)

        # Cache block-12 references for key extraction (vit_block_keys12).
        # Stored as plain Python attributes (not nn.Module), to avoid PyTorch
        # registering them as duplicate submodules and producing phantom state_dict entries.
        object.__setattr__(self, "_dino_layer12",  self.dino.encoder.layer[11])
        object.__setattr__(self, "_dino_attn12",   self.dino.encoder.layer[11].attention.attention)
        object.__setattr__(self, "_dino_norm1_12", self.dino.encoder.layer[11].norm1)

        # ── two_layer_mlp output_transform: feat_dim → slot_dim ──────────────
        # Matches paper: MLP(inp_dim, outp_dim, [hidden_dim], initial_layer_norm=True)
        # hidden_dim = feat_dim * 2 (from config: "${mul: ${FEAT_DIM}, 2}")
        self.proj = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, feat_dim * 2),
            nn.ReLU(),
            nn.Linear(feat_dim * 2, slot_dim),
        )

        # ── RandomInit slot initializer ───────────────────────────────────────
        self.initializer = RandomInit(n_slots=num_slots, dim=slot_dim)

        # ── Corrector: SlotAttention (matches groupers.py, use_mlp=False per config) ──
        # Signature: forward(slots, features, n_iters) — slots first, matching paper.
        # features are projected to slot_dim before being passed in.
        corrector = SlotAttention(
            inp_dim=slot_dim,    # features already projected to slot_dim
            slot_dim=slot_dim,
            n_iters=n_iters,
            use_mlp=False,       # paper config: use_mlp: false
        )

        # ── Predictor: TransformerEncoder (self-attention on slots) ───────────
        predictor = TransformerEncoder(
            dim=slot_dim,
            n_blocks=predictor_blocks,
            n_heads=predictor_heads,
            scale_exp=attn_scale_exp,
        )

        # ── LatentProcessor: ties corrector + predictor (matches video.py) ────
        # first_step_corrector_args overrides n_iters at t=0 (paper: n_iters=3)
        self.latent_processor = LatentProcessor(
            corrector=corrector,
            predictor=predictor,
            first_step_corrector_args={"n_iters": first_step_n_iters},
        )

        # ── SlotMixerDecoder (matches decoders.py exactly) ───────────────────
        # outp_dim = feat_dim (featrec) + num_patches (timesim logits)
        self.decoder = build_slot_mixer_decoder(
            slot_dim=slot_dim,
            feat_dim=feat_dim,
            num_patches=self.num_patches,
            allocator_blocks=allocator_blocks,
            allocator_heads=allocator_heads,
            renderer_hidden=renderer_hidden,
            renderer_dim=renderer_dim,
            attn_scale_exp=attn_scale_exp,
        )

    # ── Feature extraction ────────────────────────────────────────────────────

    @torch.no_grad()
    def _extract_dino_features(
        self, flat_frames: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Extract frozen DINOv2 features.

        Returns:
            patch_feats: (B*T, P, feat_dim) — last hidden state (vit_block12)
            key_feats:   (B*T, P, feat_dim) — block-12 keys (vit_block_keys12)
        """
        out = self.dino(flat_frames, output_hidden_states=True)

        # vit_block12: last hidden state, strip CLS token
        patch_feats = out.last_hidden_state[:, 1:].detach()

        # vit_block_keys12: input to block 12, apply norm1 + key projection, strip CLS
        hidden_pre12 = out.hidden_states[-2]
        normed       = self._dino_norm1_12(hidden_pre12)
        key_feats    = self._dino_attn12.key(normed)[:, 1:].detach()

        return patch_feats, key_feats

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        frames:     torch.Tensor,
        prev_slots: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Args:
            frames:     (B, T, 3, H, W)
            prev_slots: (B, N, D) or None

        Returns dict:
            loss, loss_featrec, loss_timesim, loss_diversity, loss_entropy,
            slots (B, T, N, D), attn (B, T, N, P), patch_feats (B, T, P, feat_dim)
        """
        B, T = frames.shape[:2]

        # 1. Extract DINOv2 features for all frames
        flat = rearrange(frames, "b t c h w -> (b t) c h w")
        patch_feats_flat, key_feats_flat = self._extract_dino_features(flat)

        patch_feats = rearrange(patch_feats_flat, "(b t) p d -> b t p d", b=B, t=T)
        key_feats   = rearrange(key_feats_flat,   "(b t) p d -> b t p d", b=B, t=T)

        # 2. Project to slot_dim (two_layer_mlp output_transform)
        #    Paper does NOT add any positional encoding here.
        proj_flat = self.proj(patch_feats_flat)   # (B*T, P, slot_dim)
        proj_feats = rearrange(proj_flat, "(b t) p d -> b t p d", b=B, t=T)

        # 3. Initialize slots
        if prev_slots is not None:
            current_state = prev_slots
        else:
            current_state = self.initializer(B)   # (B, N, slot_dim)

        # 4. Run corrector-predictor loop over T frames
        slots_list, attn_list = [], []
        for t in range(T):
            updated_state, predicted_state, attn = self.latent_processor(
                current_state, proj_feats[:, t], t
            )
            slots_list.append(updated_state)
            attn_list.append(attn)
            current_state = predicted_state.detach() if self.detach_recurrence else predicted_state

        slots_seq = torch.stack(slots_list, dim=1)   # (B, T, N, D)
        attn_seq  = torch.stack(attn_list,  dim=1)   # (B, T, N, P)

        # 5. Decode (decoder returns dict matching decoders.py)
        flat_slots  = rearrange(slots_seq, "b t n d -> (b t) n d")
        dec_out     = self.decoder(flat_slots)
        recons_flat = dec_out["reconstruction"]      # (B*T, P, feat_dim + num_patches)
        recons      = rearrange(recons_flat, "(b t) p o -> b t p o", b=B, t=T)

        # 6. Losses
        losses = self._compute_loss(recons, patch_feats, key_feats, slots_seq, attn_seq)

        return {
            "loss":           losses["total"],
            "loss_featrec":   losses["featrec"],
            "loss_timesim":   losses["timesim"],
            "loss_diversity": losses["diversity"],
            "loss_entropy":   losses["entropy"],
            "slots":          slots_seq,
            "attn":           attn_seq,
            "patch_feats":    patch_feats,
        }

    # ── Recurrent encoding (no loss, for evaluation) ─────────────────────────

    @torch.no_grad()
    def encode_recurrent(
        self,
        frames:     torch.Tensor,
        prev_slots: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encode frames recurrently without computing losses.

        Args:
            frames:     (B, T, 3, H, W)
            prev_slots: (B, N, D) or None

        Returns:
            slots:       (B, T, N, D)
            attn:        (B, T, N, P)
            patch_feats: (B, T, P, feat_dim)
        """
        B, T = frames.shape[:2]

        flat = rearrange(frames, "b t c h w -> (b t) c h w")
        patch_feats_flat, _ = self._extract_dino_features(flat)
        patch_feats = rearrange(patch_feats_flat, "(b t) p d -> b t p d", b=B, t=T)

        proj_flat  = self.proj(patch_feats_flat)
        proj_feats = rearrange(proj_flat, "(b t) p d -> b t p d", b=B, t=T)

        current_state = prev_slots if prev_slots is not None else self.initializer(B)

        slots_list, attn_list = [], []
        for t in range(T):
            updated_state, predicted_state, attn = self.latent_processor(
                current_state, proj_feats[:, t], t
            )
            slots_list.append(updated_state)
            attn_list.append(attn)
            current_state = predicted_state.detach()

        slots_seq = torch.stack(slots_list, dim=1)  # (B, T, N, D)
        attn_seq  = torch.stack(attn_list,  dim=1)  # (B, T, N, P)
        return slots_seq, attn_seq, patch_feats

    # ── Loss ─────────────────────────────────────────────────────────────────

    def _compute_loss(
        self,
        recons:      torch.Tensor,  # (B, T, P, feat_dim + num_patches)
        patch_feats: torch.Tensor,  # (B, T, P, feat_dim)
        key_feats:   torch.Tensor,  # (B, T, P, feat_dim)
        slots_seq:   torch.Tensor,  # (B, T, N, D)
        attn_seq:    torch.Tensor,  # (B, T, N, P)
    ) -> dict:
        feat_dim    = self.feat_dim
        num_patches = self.num_patches
        B, T = recons.shape[:2]

        # ── Feature reconstruction (MSE) ──────────────────────────────────────
        rec_pred   = recons[:, :, :, :feat_dim]
        rec_target = patch_feats.detach()
        loss_featrec = F.mse_loss(rec_pred, rec_target)

        # ── Temporal similarity (CrossEntropy) ────────────────────────────────
        # FeatureTimeSimilarity with threshold=0.0:
        #   threshold means: cosine_sim < 0 → -inf before temperature scaling
        loss_timesim = torch.tensor(0.0, device=recons.device)
        if T > 1 and self.timesim_weight > 0:
            sim_logits = recons[:, :T-1, :, feat_dim:]   # (B, T-1, P, P)

            kf_t   = F.normalize(key_feats[:, :T-1], dim=-1)  # (B, T-1, P, D)
            kf_tp1 = F.normalize(key_feats[:, 1:  ], dim=-1)  # (B, T-1, P, D)

            sim_targets = torch.einsum("btpd,btqd->btpq", kf_t, kf_tp1)  # (B, T-1, P, P)

            # Paper: threshold=0.0 → negatives become -inf (max dissimilarity for softmax)
            padding_value = float("-inf")
            sim_targets[sim_targets < self.timesim_threshold] = padding_value
            sim_targets = sim_targets / self.timesim_temperature
            # NaN guard (matches cjepa FeatureSimilarity): if ALL similarities in a row
            # are -inf, softmax would produce NaN. Set such rows to 0 → uniform dist.
            all_pad = (sim_targets == padding_value).all(dim=-1, keepdim=True)
            sim_targets[all_pad.expand_as(sim_targets)] = 0.0
            sim_targets = sim_targets.softmax(dim=-1).detach()

            BT1P = B * (T - 1) * num_patches
            logits_flat  = sim_logits.reshape(BT1P, num_patches)
            targets_flat = sim_targets.reshape(BT1P, num_patches)
            loss_timesim = -(targets_flat * logits_flat.log_softmax(dim=-1)).sum(dim=-1).mean()

        # ── Slot diversity (optional) ─────────────────────────────────────────
        loss_diversity = torch.tensor(0.0, device=recons.device)
        if self.diversity_weight > 0:
            slots_flat = rearrange(slots_seq, "b t n d -> (b t) n d")
            slots_norm = F.normalize(slots_flat, dim=-1)
            sim = torch.bmm(slots_norm, slots_norm.transpose(1, 2))
            N   = sim.shape[1]
            mask = ~torch.eye(N, dtype=torch.bool, device=sim.device)
            loss_diversity = F.relu(sim[:, mask]).mean()

        # ── Attention entropy (optional) ──────────────────────────────────────
        loss_entropy = torch.tensor(0.0, device=recons.device)
        if self.entropy_weight > 0:
            attn_flat = rearrange(attn_seq, "b t n p -> (b t n) p")
            loss_entropy = -(attn_flat * (attn_flat + 1e-8).log()).sum(dim=-1).mean()

        total = (loss_featrec
                 + self.timesim_weight   * loss_timesim
                 + self.diversity_weight * loss_diversity
                 + self.entropy_weight   * loss_entropy)

        return {"total": total, "featrec": loss_featrec, "timesim": loss_timesim,
                "diversity": loss_diversity, "entropy": loss_entropy}

    # ── Utilities ─────────────────────────────────────────────────────────────

    def trainable_parameters(self) -> list:
        """Excludes frozen DINOv2 backbone."""
        return (
            list(self.proj.parameters())
            + list(self.initializer.parameters())
            + list(self.latent_processor.parameters())
            + list(self.decoder.parameters())
        )

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    def total_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def remap_state_dict(state_dict: dict) -> dict:
        """Remap checkpoint keys from older code versions to the current layout.

        Two legacy schemas are handled:

        v1 (nn.MultiheadAttention, slot_mixer_decoder_v1.py):
            *.attn.in_proj_weight  →  *.attn.qkv.weight
            *.attn.in_proj_bias    →  *.attn.qkv.bias
            (out_proj keys already match; no other keys differ)

        v_intermediate (bare qkv on _TransformerBlock, no _Attention wrapper):
            *.blocks.N.qkv.weight     →  *.blocks.N.attn.qkv.weight
            *.blocks.N.qkv.bias       →  *.blocks.N.attn.qkv.bias
            *.blocks.N.out_proj.weight →  *.blocks.N.attn.out_proj.weight
            *.blocks.N.out_proj.bias   →  *.blocks.N.attn.out_proj.bias

        The conversion is numerically exact:
            nn.MultiheadAttention stores in_proj_weight as (3D, D) with Q/K/V rows
            concatenated in that order — identical to nn.Linear(D, 3D).weight layout.
        """
        remapped = {}
        for k, v in state_dict.items():
            # v1: fused in_proj → qkv rename (out_proj path is unchanged)
            if k.endswith(".attn.in_proj_weight"):
                k = k[:-len(".attn.in_proj_weight")] + ".attn.qkv.weight"
            elif k.endswith(".attn.in_proj_bias"):
                k = k[:-len(".attn.in_proj_bias")] + ".attn.qkv.bias"
            # v_intermediate: bare qkv/out_proj on block → nest under attn.
            elif ".qkv.weight" in k and ".attn.qkv.weight" not in k:
                k = k.replace(".qkv.weight", ".attn.qkv.weight")
            elif ".qkv.bias" in k and ".attn.qkv.bias" not in k:
                k = k.replace(".qkv.bias", ".attn.qkv.bias")
            elif ".out_proj.weight" in k and ".attn.out_proj.weight" not in k:
                k = k.replace(".out_proj.weight", ".attn.out_proj.weight")
            elif ".out_proj.bias" in k and ".attn.out_proj.bias" not in k:
                k = k.replace(".out_proj.bias", ".attn.out_proj.bias")
            remapped[k] = v
        return remapped

    @classmethod
    def from_config(cls, cfg) -> "VideoSAURWorldModel":
        if hasattr(cfg, "_metadata"):
            from omegaconf import OmegaConf
            cfg = OmegaConf.to_container(cfg, resolve=True)

        m = cfg.get("model", cfg)
        return cls(
            num_slots           = m.get("num_slots",           7),
            slot_dim            = m.get("slot_dim",            128),
            dino_model          = m.get("dino_model",          "facebook/dinov2-small"),
            n_iters             = m.get("n_iters",             2),
            first_step_n_iters  = m.get("first_step_n_iters",  3),
            predictor_blocks    = m.get("predictor_blocks",    1),
            predictor_heads     = m.get("predictor_heads",     4),
            allocator_blocks    = m.get("allocator_blocks",    3),
            allocator_heads     = m.get("allocator_heads",     4),
            attn_scale_exp      = m.get("attn_scale_exp",      -0.5),
            renderer_dim        = m.get("renderer_dim",        1024),
            renderer_hidden     = m.get("renderer_hidden",     [1024, 1024]),
            image_size          = m.get("image_size",          196),
            timesim_weight      = m.get("timesim_weight",      0.3),
            timesim_temperature = m.get("timesim_temperature", 0.15),
            timesim_threshold   = m.get("timesim_threshold",   0.0),
            diversity_weight    = m.get("diversity_weight",    0.0),
            entropy_weight      = m.get("entropy_weight",      0.0),
            detach_recurrence   = m.get("detach_recurrence",   False),
        )
