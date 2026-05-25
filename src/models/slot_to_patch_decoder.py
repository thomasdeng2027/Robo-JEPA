"""
slot_to_patch_decoder.py — decode object slots to patch feature predictions.

Cross-attention from a learnable spatial patch grid to slot representations,
producing predicted DINOv2 features at the next (or future) timestep.

This is the VideoSAUR-style decoder: patch positions query the slots,
recovering a spatial feature map that can be compared to frozen DINOv2 targets.

Usage:
    decoder = SlotToPatchDecoder(num_slots=7, slot_dim=128, dino_feat_dim=384,
                                  num_patches=256, patch_h=16, patch_w=16)
    pred_feats, slot_attn = decoder(slots)  # slots: (B, N, D)
    # pred_feats:  (B, P, 384)
    # slot_attn:   (B, P, N)  — how much each patch attends to each slot
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SlotToPatchDecoder(nn.Module):
    """
    Decode slot representations to a spatial patch feature grid.

    Architecture:
      1. Learnable 2-D position embeddings for the H_p × W_p patch grid
      2. Cross-attention: query = patch positions, key/value = slots
      3. Feed-forward MLP
      4. Linear projection → dino_feat_dim

    Args:
        num_slots:      N  number of object slots
        slot_dim:       D  slot embedding dimension
        dino_feat_dim:  output feature dimension (384 for DINOv2-small)
        patch_h:        height of patch grid (e.g. 16 for 224px / patch14)
        patch_w:        width  of patch grid (e.g. 16 for 224px / patch14)
        hidden_dim:     internal attention dimension (defaults to slot_dim)
        num_heads:      number of attention heads
        mlp_ratio:      MLP expansion ratio
        dropout:        dropout rate
    """

    def __init__(
        self,
        num_slots:     int = 7,
        slot_dim:      int = 128,
        dino_feat_dim: int = 384,
        patch_h:       int = 16,
        patch_w:       int = 16,
        hidden_dim:    int = 128,
        num_heads:     int = 4,
        mlp_ratio:     int = 2,
        dropout:       float = 0.0,
    ):
        super().__init__()
        self.num_slots     = num_slots
        self.slot_dim      = slot_dim
        self.dino_feat_dim = dino_feat_dim
        self.patch_h       = patch_h
        self.patch_w       = patch_w
        self.num_patches   = patch_h * patch_w
        self.hidden_dim    = hidden_dim

        # Learnable 2-D patch position embeddings (1, P, hidden_dim)
        self.patch_pos_emb = nn.Parameter(
            torch.randn(1, self.num_patches, hidden_dim) * 0.02
        )

        # Project slots from slot_dim → hidden_dim for cross-attention
        self.slot_proj = nn.Linear(slot_dim, hidden_dim, bias=False)

        # LayerNorms
        self.norm_q  = nn.LayerNorm(hidden_dim)
        self.norm_kv = nn.LayerNorm(hidden_dim)
        self.norm_ff = nn.LayerNorm(hidden_dim)

        # Cross-attention (patches attend to slots)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        # Feed-forward block
        ff_dim = hidden_dim * mlp_ratio
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, hidden_dim),
        )

        # Output projection → DINOv2 feature space
        self.out_proj = nn.Linear(hidden_dim, dino_feat_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.slot_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        slots: torch.Tensor,  # (B, N, slot_dim)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            slots: (B, N, slot_dim)

        Returns:
            pred_feats:  (B, P, dino_feat_dim)  — predicted patch features
            slot_attn:   (B, P, N)              — patch-to-slot attention weights
        """
        B = slots.shape[0]

        # Query: patch position embeddings
        q = self.patch_pos_emb.expand(B, -1, -1)  # (B, P, hidden_dim)
        q = self.norm_q(q)

        # Key/Value: projected slot representations
        kv = self.norm_kv(self.slot_proj(slots))  # (B, N, hidden_dim)

        # Cross-attention: patches query slots
        attn_out, attn_weights = self.cross_attn(q, kv, kv)
        # attn_out:     (B, P, hidden_dim)
        # attn_weights: (B, P, N)  — averaged over heads

        # Residual + feed-forward
        x = q + attn_out
        x = x + self.ff(self.norm_ff(x))

        # Project to DINOv2 feature dimension
        pred_feats = self.out_proj(x)  # (B, P, dino_feat_dim)

        return pred_feats, attn_weights  # attn_weights: (B, P, N)

    def decode_slot_masks(self, slots: torch.Tensor) -> torch.Tensor:
        """
        Compute slot-to-patch soft masks for visualization.
        Returns (B, N, P) — transpose of patch-to-slot attention.
        """
        _, attn = self.forward(slots)   # attn: (B, P, N)
        return attn.transpose(1, 2)     # (B, N, P)

    def extra_repr(self) -> str:
        return (f"num_slots={self.num_slots}, slot_dim={self.slot_dim}, "
                f"dino_feat_dim={self.dino_feat_dim}, "
                f"patch_grid={self.patch_h}×{self.patch_w}, "
                f"hidden_dim={self.hidden_dim}")
