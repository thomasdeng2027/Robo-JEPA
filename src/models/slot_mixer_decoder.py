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
# Used as the allocator in SlotMixerDecoder and as the predictor.
#
# _Attention wraps QKV + out_proj as a sub-module so parameter names are:
#   blocks.N.attn.qkv.{weight,bias}
#   blocks.N.attn.out_proj.{weight,bias}
# This matches the checkpoint structure from working clevrer training runs.

class _Attention(nn.Module):
    """Multi-head attention with optional cross-attention.

    Standard scaled dot-product attention: logits = (q @ k^T) * scale
    where scale = head_dim**-0.5  (multiply, NOT divide).
    """

    def __init__(self, dim: int, n_heads: int, memory_dim: Optional[int] = None,
                 qkv_bias: bool = True, scale_exp: float = -0.5):
        super().__init__()
        assert dim % n_heads == 0
        memory_dim    = memory_dim or dim
        self.n_heads  = n_heads
        self.head_dim = dim // n_heads
        self.scale    = self.head_dim ** scale_exp  # -0.5=standard, +0.5=cjepa-ref, -0.25=middle

        # Combined QKV for self-attn; encoder-decoder split uses w[:D] for Q, w[D:] for KV.
        self.qkv      = nn.Linear(dim, dim * 3, bias=qkv_bias)
        # Separate KV projection only when cross-attention has different memory dim.
        self.kv_cross = nn.Linear(memory_dim, dim * 2, bias=qkv_bias) \
                        if memory_dim != dim else None
        self.out_proj = nn.Linear(dim, dim, bias=qkv_bias)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor,
                memory: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, S, D = x.shape
        H, d    = self.n_heads, self.head_dim

        if memory is None:
            q, k, v = self.qkv(x).split(D, dim=-1)
            T = S
        else:
            w, b = self.qkv.weight, self.qkv.bias
            bq   = b[:D] if b is not None else None
            bkv  = b[D:] if b is not None else None
            if self.kv_cross is not None:
                q  = F.linear(x, w[:D], bq)
                k, v = self.kv_cross(memory).split(D, dim=-1)
            else:
                q  = F.linear(x, w[:D], bq)
                k, v = F.linear(memory, w[D:], bkv).split(D, dim=-1)
            T = memory.shape[1]

        def _split(t, n):
            return t.view(B, n, H, d).transpose(1, 2)   # (B, H, n, d)
        q = _split(q, S); k = _split(k, T); v = _split(v, T)

        # Standard scaled dot-product: q * scale (multiply)
        attn = (q * self.scale @ k.transpose(-2, -1)).softmax(dim=-1)  # (B, H, S, T)

        out = (attn @ v).transpose(1, 2).contiguous().view(B, S, D)
        return self.out_proj(out)


class _TransformerBlock(nn.Module):
    """Pre-norm transformer block."""

    def __init__(self, dim: int, n_heads: int, memory_dim: Optional[int] = None,
                 hidden_dim: Optional[int] = None, qkv_bias: bool = True,
                 scale_exp: float = -0.5):
        super().__init__()
        hidden_dim = hidden_dim or 4 * dim
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn  = _Attention(dim, n_heads, memory_dim=memory_dim, qkv_bias=qkv_bias,
                                scale_exp=scale_exp)
        self.ff    = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, dim),
        )
        for m in self.ff.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, memory: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), memory)
        x = x + self.ff(self.norm2(x))
        return x


class TransformerEncoder(nn.Module):
    """Pre-norm transformer encoder."""

    def __init__(self, dim: int, n_blocks: int, n_heads: int,
                 memory_dim: Optional[int] = None, hidden_dim: Optional[int] = None,
                 qkv_bias: bool = True, scale_exp: float = -0.5):
        super().__init__()
        self.blocks = nn.ModuleList([
            _TransformerBlock(dim, n_heads, memory_dim=memory_dim,
                              hidden_dim=hidden_dim, qkv_bias=qkv_bias,
                              scale_exp=scale_exp)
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
    attn_scale_exp: float = -0.5,
) -> SlotMixerDecoder:
    """Build a SlotMixerDecoder with paper-exact config."""
    renderer_hidden = renderer_hidden or [1024, 1024]

    allocator = TransformerEncoder(
        dim=slot_dim,
        n_blocks=allocator_blocks,
        n_heads=allocator_heads,
        memory_dim=slot_dim,
        scale_exp=attn_scale_exp,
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
