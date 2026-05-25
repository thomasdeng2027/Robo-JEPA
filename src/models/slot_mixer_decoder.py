"""
slot_mixer_decoder.py — SlotMixerDecoder matching the VideoSAUR paper.

Architecture (from ytvis_dinov2.yml):
    allocator: TransformerEncoder(n_blocks=3, n_heads=4, memory_dim=slot_dim)
    renderer:  MLP([1024, 1024], final_activation=True)
    output:    Linear(1024, outp_dim)   # outp_dim = feat_dim + num_patches
    pos_embed: learned (n_patches, embed_dim), mode='add'

The decoder takes slots (B, N, D) and:
1. Runs allocator (cross-attn Transformer) over patch position embeddings,
   attending to slots as memory → (B, P, D)
2. Adds position embedding
3. Runs renderer MLP per position → (B, P, renderer_dim)
4. Projects to output dim → (B, P, outp_dim)
5. Returns masks (B, N, P) = softmax attention from allocator
"""

from __future__ import annotations
import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class MLP(nn.Module):
    def __init__(self, inp_dim: int, outp_dim: int, hidden_dims: list[int],
                 initial_layer_norm: bool = False, final_activation: bool = False,
                 residual: bool = False):
        super().__init__()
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
        self.net = nn.Sequential(*layers)
        self._init()

    def _init(self):
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        out = self.net(x)
        return x + out if self.residual else out


class TransformerEncoderBlock(nn.Module):
    """Pre-norm transformer block. Supports cross-attention via memory kwarg."""
    def __init__(self, dim: int, n_heads: int, memory_dim: Optional[int] = None,
                 hidden_dim: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = hidden_dim or 4 * dim
        memory_dim = memory_dim or dim
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout,
                                          kdim=memory_dim, vdim=memory_dim,
                                          batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, dim),
        )
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, memory: Optional[torch.Tensor] = None) -> torch.Tensor:
        kv = memory if memory is not None else x
        normed = self.norm1(x)
        normed_kv = kv  # memory is not normed here (matches paper)
        attn_out, _ = self.attn(normed, normed_kv, normed_kv)
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, dim: int, n_blocks: int, n_heads: int,
                 memory_dim: Optional[int] = None, hidden_dim: Optional[int] = None,
                 dropout: float = 0.0):
        super().__init__()
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(dim, n_heads, memory_dim=memory_dim,
                                    hidden_dim=hidden_dim, dropout=dropout)
            for _ in range(n_blocks)
        ])

    def forward(self, x: torch.Tensor, memory: Optional[torch.Tensor] = None) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, memory=memory)
        return x


class SlotMixerDecoder(nn.Module):
    """
    Slot mixer decoder from VideoSAUR paper.

    Args:
        num_slots:    N
        slot_dim:     D (= embed_dim in paper)
        outp_dim:     output feature dimension per patch (feat_dim + num_patches for full paper setup)
        num_patches:  P
        allocator_blocks: Transformer blocks in allocator (paper: 3)
        allocator_heads:  attention heads (paper: 4)
        renderer_hidden:  hidden dims for renderer MLP (paper: [1024, 1024])
        renderer_dim:     renderer output dim (paper: 1024)
    """
    def __init__(
        self,
        num_slots:        int,
        slot_dim:         int,
        outp_dim:         int,
        num_patches:      int,
        allocator_blocks: int = 3,
        allocator_heads:  int = 4,
        renderer_hidden:  list[int] = None,
        renderer_dim:     int = 1024,
    ):
        super().__init__()
        renderer_hidden = renderer_hidden or [1024, 1024]

        # Patch position embeddings (learned)
        self.pos_emb = nn.Parameter(
            torch.randn(1, num_patches, slot_dim) * slot_dim ** -0.5
        )

        # Allocator: cross-attn Transformer, patches attend to slots
        self.allocator = TransformerEncoder(
            dim=slot_dim, n_blocks=allocator_blocks, n_heads=allocator_heads,
            memory_dim=slot_dim,
        )

        # Attention heads for computing slot-mixture weights
        self.norm_q   = nn.LayerNorm(slot_dim)
        self.norm_k   = nn.LayerNorm(slot_dim)
        self.norm_mem = nn.LayerNorm(slot_dim)
        self.to_q = nn.Linear(slot_dim, slot_dim, bias=False)
        self.to_k = nn.Linear(slot_dim, slot_dim, bias=False)
        self.scale = slot_dim ** -0.5

        # Renderer: per-position MLP
        self.renderer = MLP(slot_dim, renderer_dim, renderer_hidden, final_activation=True)

        # Final projection
        self.output_proj = nn.Linear(renderer_dim, outp_dim)

        self._init()

    def _init(self):
        nn.init.xavier_uniform_(self.to_q.weight)
        nn.init.xavier_uniform_(self.to_k.weight)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            slots: (B, N, D)
        Returns:
            recons: (B, P, outp_dim)
            masks:  (B, N, P)  slot-to-patch attention weights
        """
        B = slots.shape[0]
        pos_emb = self.pos_emb.expand(B, -1, -1)  # (B, P, D)

        # Allocator: patch positions attend to slots
        memory = self.norm_mem(slots)
        query_feats = self.allocator(pos_emb, memory=memory)  # (B, P, D)

        # Compute slot mixture weights per patch
        q = self.to_q(self.norm_q(query_feats))  # (B, P, D)
        k = self.to_k(self.norm_k(slots))         # (B, N, D)
        dots = torch.einsum("bpd,bnd->bpn", q, k) * self.scale  # (B, P, N)
        attn = dots.softmax(dim=-1)                               # (B, P, N)

        # Mix slots per patch
        mixed = torch.einsum("bpn,bnd->bpd", attn, slots)  # (B, P, D)
        mixed = mixed + pos_emb                              # add pos embedding

        # Render
        rendered = self.renderer(mixed)        # (B, P, renderer_dim)
        recons   = self.output_proj(rendered)  # (B, P, outp_dim)

        masks = attn.transpose(-1, -2)  # (B, N, P)
        return recons, masks
