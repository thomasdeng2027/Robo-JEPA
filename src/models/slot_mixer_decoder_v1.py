"""
slot_mixer_decoder.py

SlotMixerDecoder and its allocator (TransformerEncoder) rewritten to match
cjepa videosaur/modules/decoders.py and videosaur/modules/networks.py exactly.

Config for CLEVRER (from clevrer_dinov2.yml):
    allocator:  TransformerEncoder(dim=128, memory_dim=128, n_blocks=3, n_heads=4)
    renderer:   MLP([1024, 1024], final_activation=True)  → renderer_dim=1024
    outp_dim:   feat_dim + num_patches = 384 + 196 = 580
    pos_embed:  learned (n_patches=196, embed_dim=128), mode='add'
    use_layer_norms: True
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ── MLP (matches networks.MLP) ────────────────────────────────────────────────

class MLP(nn.Module):
    """Matches cjepa networks.MLP."""

    def __init__(
        self,
        inp_dim: int,
        outp_dim: int,
        hidden_dims: list[int],
        initial_layer_norm: bool = False,
        final_activation: bool = False,
        residual: bool = False,
    ):
        super().__init__()
        assert not residual or inp_dim == outp_dim
        self.residual = residual

        layers = []
        if initial_layer_norm:
            layers.append(nn.LayerNorm(inp_dim))

        cur = inp_dim
        for h in hidden_dims:
            layers.append(nn.Linear(cur, h))
            layers.append(nn.ReLU())
            cur = h
        layers.append(nn.Linear(cur, outp_dim))
        if final_activation:
            layers.append(nn.ReLU())

        self.layers = nn.Sequential(*layers)
        for m in self.layers.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.layers(x)
        return x + out if self.residual else out


# ── TransformerEncoder (matches networks.TransformerEncoder) ──────────────────
# Pre-norm transformer; supports cross-attention via memory kwarg.
# Used as the allocator in SlotMixerDecoder.

class _TransformerBlock(nn.Module):
    """Pre-norm transformer block with optional cross-attention.

    Matches networks.TransformerEncoderLayer with norm_first=True, batch_first=True.
    """

    def __init__(self, dim: int, n_heads: int, memory_dim: Optional[int] = None,
                 hidden_dim: Optional[int] = None, qkv_bias: bool = True):
        super().__init__()
        hidden_dim  = hidden_dim or 4 * dim
        memory_dim  = memory_dim or dim
        self.norm1  = nn.LayerNorm(dim)
        self.norm2  = nn.LayerNorm(dim)
        # Cross-attention: queries from x, keys/values from memory
        self.attn   = nn.MultiheadAttention(
            dim, n_heads, kdim=memory_dim, vdim=memory_dim,
            bias=qkv_bias, batch_first=True
        )
        self.ff     = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, dim),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, memory: Optional[torch.Tensor] = None) -> torch.Tensor:
        kv = memory if memory is not None else x
        # Pre-norm on query; memory not normed (paper matches this)
        attn_out, _ = self.attn(self.norm1(x), kv, kv)
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        return x


class TransformerEncoder(nn.Module):
    """Pre-norm transformer encoder. Matches networks.TransformerEncoder."""

    def __init__(self, dim: int, n_blocks: int, n_heads: int,
                 memory_dim: Optional[int] = None, hidden_dim: Optional[int] = None,
                 qkv_bias: bool = True):
        super().__init__()
        self.blocks = nn.ModuleList([
            _TransformerBlock(dim, n_heads, memory_dim=memory_dim,
                              hidden_dim=hidden_dim, qkv_bias=qkv_bias)
            for _ in range(n_blocks)
        ])

    def forward(self, x: torch.Tensor, memory: Optional[torch.Tensor] = None) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, memory=memory)
        return x


# ── SlotMixerDecoder (matches decoders.py SlotMixerDecoder exactly) ──────────

class SlotMixerDecoder(nn.Module):
    """Slot mixer decoder. Matches cjepa videosaur/modules/decoders.py exactly.

    Paper config (CLEVRER clevrer_dinov2.yml):
        inp_dim   = slot_dim  = 128  (= embed_dim)
        outp_dim  = feat_dim + num_patches = 580
        n_patches = 196
        allocator = TransformerEncoder(dim=128, memory_dim=128, n_blocks=3, n_heads=4)
        renderer  = MLP([1024,1024], final_activation=True)  → renderer_dim=1024
        use_layer_norms = True
        pos_embed_mode  = 'add'

    Returns dict: {"reconstruction": (B, P, outp_dim), "masks": (B, N, P)}
    """

    def __init__(
        self,
        inp_dim: int,           # = slot_dim
        outp_dim: int,          # = feat_dim + num_patches
        embed_dim: int,         # = slot_dim (same as inp_dim in our setup)
        n_patches: int,
        allocator: nn.Module,
        renderer: nn.Module,
        renderer_dim: int,
        pos_embed_mode: str = "add",
        use_layer_norms: bool = True,
        norm_memory: bool = True,
    ):
        super().__init__()
        self.allocator      = allocator
        self.renderer       = renderer
        self.pos_embed_mode = pos_embed_mode

        att_dim    = max(embed_dim, inp_dim)   # = slot_dim (since both equal)
        self.scale = att_dim ** -0.5
        self.to_q  = nn.Linear(embed_dim, att_dim, bias=False)
        self.to_k  = nn.Linear(inp_dim,   att_dim, bias=False)

        if use_layer_norms:
            self.norm_k      = nn.LayerNorm(inp_dim)
            self.norm_q      = nn.LayerNorm(embed_dim)
            self.norm_memory = nn.LayerNorm(inp_dim) if norm_memory else nn.Identity()
        else:
            self.norm_k      = nn.Identity()
            self.norm_q      = nn.Identity()
            self.norm_memory = nn.Identity()

        self.output_transform = nn.Linear(renderer_dim, outp_dim)
        self.pos_emb = nn.Parameter(
            torch.randn(1, n_patches, embed_dim) * embed_dim ** -0.5
        )

        # Xavier init — matches decoders.py init_parameters
        for layer in [self.to_q, self.to_k, self.output_transform]:
            nn.init.xavier_uniform_(layer.weight)
            if hasattr(layer, "bias") and layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, slots: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            slots: (B, N, slot_dim)
        Returns:
            reconstruction: (B, P, outp_dim)
            masks:          (B, N, P)
        """
        B = slots.shape[0]
        pos_emb = self.pos_emb.expand(B, -1, -1)  # (B, P, embed_dim)

        # Allocator: patch positions attend to (normed) slots
        memory          = self.norm_memory(slots)
        query_features  = self.allocator(pos_emb, memory=memory)  # (B, P, embed_dim)

        # Slot-mixture attention weights
        q    = self.to_q(self.norm_q(query_features))  # (B, P, att_dim)
        k    = self.to_k(self.norm_k(slots))            # (B, N, att_dim)
        dots = torch.einsum("bpd,bsd->bps", q, k) * self.scale  # (B, P, N)
        attn = dots.softmax(dim=-1)                               # (B, P, N)

        # Mix (over original unnormed slots, matching paper)
        mixed_slots = torch.einsum("bps,bsd->bpd", attn, slots)  # (B, P, embed_dim)
        if self.pos_embed_mode == "add":
            mixed_slots = mixed_slots + pos_emb

        # Render and project
        features = self.renderer(mixed_slots)            # (B, P, renderer_dim)
        recons   = self.output_transform(features)       # (B, P, outp_dim)

        return {"reconstruction": recons, "masks": attn.transpose(-2, -1)}  # masks: (B, N, P)


# ── Factory (used by VideoSAURWorldModel) ─────────────────────────────────────

def build_slot_mixer_decoder(
    slot_dim: int,
    feat_dim: int,
    num_patches: int,
    allocator_blocks: int = 3,
    allocator_heads: int = 4,
    renderer_hidden: list[int] = None,
    renderer_dim: int = 1024,
) -> SlotMixerDecoder:
    """Build a SlotMixerDecoder with paper-exact config."""
    renderer_hidden = renderer_hidden or [1024, 1024]

    allocator = TransformerEncoder(
        dim=slot_dim,
        n_blocks=allocator_blocks,
        n_heads=allocator_heads,
        memory_dim=slot_dim,
    )
    renderer = MLP(
        inp_dim=slot_dim,
        outp_dim=renderer_dim,
        hidden_dims=renderer_hidden,
        final_activation=True,  # matches paper: final_activation=True
    )

    return SlotMixerDecoder(
        inp_dim=slot_dim,
        outp_dim=feat_dim + num_patches,
        embed_dim=slot_dim,
        n_patches=num_patches,
        allocator=allocator,
        renderer=renderer,
        renderer_dim=renderer_dim,
        pos_embed_mode="add",
        use_layer_norms=True,
        norm_memory=True,
    )
