"""
clevrer_aloe.py — Self-contained ALOE VQA model for CLEVRER.

Reimplements CLEVRERTransformerModel from C-JEPA's slotformer/clevrer_vqa/models/transformer.py
with no dependency on the `nerv` library.

Input: pre-computed slot trajectories (B, T=25, N=6, C=128) + tokenized questions.
Output: answer logits for descriptive (cross-entropy) and multiple-choice (binary) questions.

Reference:
    Ding et al., "ALOE: Attention-based Learning of Object Embeddings" (2020)
    C-JEPA: clevrer_vqa/models/ (uses SAVi or VideoSAUR slots as input)
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Helpers (replaces nerv.utils.batch_cat_vec / batch_gather) ────────────────

def batch_cat_vec(tensor: torch.Tensor, vec: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Broadcast-concat a 1D vector to the last dim of every element.

    Args:
        tensor: (..., C)
        vec:    (D,)
    Returns:
        (..., C+D)
    """
    expanded = vec.expand(*tensor.shape[:-1], vec.shape[-1])
    return torch.cat([tensor, expanded], dim=dim)


def batch_gather(tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather one row per batch element.

    Args:
        tensor:  (B, N, C)
        indices: (B,)  — index into the N dimension per batch element
    Returns:
        (B, C)
    """
    batch_idx = torch.arange(tensor.shape[0], device=indices.device)
    return tensor[batch_idx, indices]


# ── Transformer encoder (replaces nerv.models.transformer.build_transformer_encoder) ──

class _LearnablePosTransformerEncoder(nn.Module):
    """Standard TransformerEncoder with learnable positional embeddings."""

    def __init__(
        self,
        input_len: int,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        num_layers: int,
        norm_first: bool = True,
    ):
        super().__init__()
        self.pos_emb = nn.Parameter(torch.zeros(1, input_len, d_model))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=0.0,
            batch_first=True,
            norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x:                    (B, L, d_model)
            src_key_padding_mask: (B, L)  True = ignore (padding)
        Returns:
            (B, L, d_model)
        """
        x = x + self.pos_emb[:, :x.shape[1], :]
        return self.encoder(x, src_key_padding_mask=src_key_padding_mask)


def build_transformer_encoder(
    input_len: int,
    pos_enc: str,
    d_model: int,
    num_heads: int,
    ffn_dim: int,
    num_layers: int,
    norm_first: bool = True,
    norm_last: bool = False,  # ignored — matches nerv API
) -> _LearnablePosTransformerEncoder:
    assert pos_enc == "learnable", f"Only 'learnable' pos_enc supported, got {pos_enc!r}"
    return _LearnablePosTransformerEncoder(
        input_len=input_len,
        d_model=d_model,
        num_heads=num_heads,
        ffn_dim=ffn_dim,
        num_layers=num_layers,
        norm_first=norm_first,
    )


# ── ALOE Transformer VQA model ────────────────────────────────────────────────

class CLEVRERTransformerModel(nn.Module):
    """
    VQA Transformer for CLEVRER (ALOE architecture).

    Inputs (batch dict):
        cls_video_emb:  (B1, T=25, N=6, C=128) — slots for descriptive questions
        cls_q_tokens:   (B1, L=32) — question + zero-padded choice tokens
        cls_q_pad_mask: (B1, L)    — True = padding

        mc_video_emb:   (B2, T=25, N=6, C=128) — slots for MC questions
        mc_q_tokens:    (Bn, L=32) — question + choice tokens, B2*n_choices rows
        mc_q_pad_mask:  (Bn, L)
        mc_flag:        (Bn,)      — batch index for each (question, choice) pair

    Outputs:
        cls_answer_logits: (B1, 22) or None
        mc_answer_logits:  (Bn,)   or None  (raw logits; sigmoid → p_correct)
    """

    def __init__(
        self,
        transformer_dict: dict = dict(
            input_len=207,       # (N+1)*T + q_len + c_len = 7*25 + 20 + 12
            input_dim=16,        # internal embedding scale
            pos_enc="learnable",
            num_layers=12,
            num_heads=8,
            ffn_dim=512,
            norm_first=True,
            cls_mlp_size=128,
        ),
        lang_dict: dict = dict(
            question_len=20,
            question_vocab_size=82,
            answer_vocab_size=22,
        ),
        vision_dict: dict = dict(
            vision_dim=128,      # slot_size
        ),
        loss_dict: dict = dict(
            use_mask_obj_loss=False,
        ),
    ):
        super().__init__()

        input_dim   = transformer_dict["input_dim"]  # 16
        lang_emb_dim = input_dim - 2                 # 14
        # Each token gets 2 extra type-ID dims appended → effective width = input_dim+2 = 18
        self._in_dim  = input_dim + 2                # 18
        num_heads     = transformer_dict["num_heads"]
        self.d_model  = self._in_dim * num_heads      # 18 * 8 = 144

        # Token type IDs (fixed, not learnable)
        self.register_buffer("text_token",       torch.tensor([1., 0.]))
        self.register_buffer("vision_token",     torch.tensor([0., 1.]))
        self.register_buffer("cls_token",        torch.tensor([0., 1.]))
        self.register_buffer("mc_question_token",torch.tensor([1., 0.]))
        self.register_buffer("mc_choice_token",  torch.tensor([0., 1.]))

        # input_len counts: 1 CLS + T*N vision tokens + (q_len + c_len) question tokens
        self.input_len = transformer_dict["input_len"] + 1  # +1 for CLS

        self.transformer_encoder = build_transformer_encoder(
            input_len  = self.input_len,
            pos_enc    = transformer_dict["pos_enc"],
            d_model    = self.d_model,
            num_heads  = num_heads,
            ffn_dim    = transformer_dict["ffn_dim"],
            num_layers = transformer_dict["num_layers"],
            norm_first = transformer_dict.get("norm_first", True),
        )

        # Language modules
        self.q_embedding = nn.Embedding(lang_dict["question_vocab_size"], lang_emb_dim)
        self.q_in_proj   = nn.Linear(self._in_dim, self.d_model)
        self.question_len = lang_dict["question_len"]

        num_ans = lang_dict["answer_vocab_size"]
        cls_mlp = transformer_dict.get("cls_mlp_size", 128)
        self.cls_answer_mlp = nn.Sequential(
            nn.Linear(self.d_model, cls_mlp), nn.ReLU(),
            nn.Linear(cls_mlp, num_ans),
        )
        self.mc_answer_mlp = nn.Sequential(
            nn.Linear(self.d_model, cls_mlp), nn.ReLU(),
            nn.Linear(cls_mlp, 1),
        )

        # Vision projection: slot_dim + 2 type_id → d_model
        vision_dim = vision_dict["vision_dim"] + 2   # 128 + 2 = 130
        self.vision_in_proj = nn.Linear(vision_dim, self.d_model)

        # Learnable [CLS] token (zero-initialized per Aloe)
        self.CLS = nn.Parameter(torch.zeros(1, 1, self.d_model))

        # Masked object prediction loss (disabled for SAVi/VideoSAUR slots)
        assert not loss_dict.get("use_mask_obj_loss", False), \
            "Masked object loss is not supported when using VideoSAUR slots"

    # ── Input preparation ────────────────────────────────────────────────────

    def _process_in_embeddings(
        self,
        v_emb:      torch.Tensor,   # (B, T, N, C)
        q_emb:      torch.Tensor,   # (B, L, input_dim)  — already type-ID tagged
        q_pad_mask: torch.Tensor,   # (B, L)
    ):
        """Flatten vision, project everything, prepend CLS, build padding mask."""
        B = q_emb.shape[0]

        # Vision: (B, T*N, C) → append vision_token → project
        v = v_emb.flatten(1, 2)                              # (B, T*N, C)
        v = batch_cat_vec(v, self.vision_token)              # (B, T*N, C+2)
        v = self.vision_in_proj(v)                           # (B, T*N, d_model)

        # Question: append text_token → project
        q = batch_cat_vec(q_emb, self.text_token)            # (B, L, input_dim+2)
        q = self.q_in_proj(q)                                # (B, L, d_model)

        cls = self.CLS.expand(B, -1, -1)                     # (B, 1, d_model)
        x   = torch.cat([cls, v, q], dim=1)                  # (B, 1+T*N+L, d_model)

        # Padding mask: CLS and vision tokens are never padded.
        # Compute from actual sequence length (not self.input_len) because the
        # config uses (N+1)*T for pos_emb sizing, but N*T tokens are actually used.
        n_no_pad = 1 + v.shape[1]  # 1 CLS + T*N vision tokens
        no_pad   = q_pad_mask.new_zeros(B, n_no_pad)
        pad_mask = torch.cat([no_pad, q_pad_mask], dim=1)    # (B, 1+T*N+L)

        return x, pad_mask

    # ── Descriptive (cls) forward ────────────────────────────────────────────

    def _cls_forward(self, inputs: dict):
        """Descriptive questions → (B1, num_answer_classes) logits."""
        if inputs["cls_q_tokens"].shape[0] == 0:
            return None

        v_emb       = inputs["cls_video_emb"]    # (B1, T, N, C)
        q_tokens    = inputs["cls_q_tokens"]     # (B1, L)
        q_pad_mask  = inputs["cls_q_pad_mask"]   # (B1, L)

        # Embed question, append cls_token type-ID
        q_emb = self.q_embedding(q_tokens)               # (B1, L, lang_emb_dim)
        q_emb = batch_cat_vec(q_emb, self.cls_token)     # (B1, L, input_dim)

        x, pad_mask = self._process_in_embeddings(v_emb, q_emb, q_pad_mask)
        out = self.transformer_encoder(x, src_key_padding_mask=pad_mask)
        cls_out = out[:, 0, :]                            # (B1, d_model)
        return {"answer_logits": self.cls_answer_mlp(cls_out)}

    # ── Multiple-choice forward ───────────────────────────────────────────────

    def _mc_forward(self, inputs: dict):
        """Multiple-choice questions → (Bn,) logits (one per choice)."""
        if inputs["mc_q_tokens"].shape[0] == 0:
            return None

        v_emb      = inputs["mc_video_emb"]    # (B2, T, N, C)
        mc_flag    = inputs["mc_flag"]         # (Bn,)
        q_tokens   = inputs["mc_q_tokens"]    # (Bn, L)
        q_pad_mask = inputs["mc_q_pad_mask"]  # (Bn, L)

        # Replicate video embeddings to match each (question, choice) pair
        v_emb = v_emb[mc_flag.long()]  # (Bn, T, N, C)

        # Embed, then split question vs choice and apply different type-IDs
        q_emb    = self.q_embedding(q_tokens)                     # (Bn, L, lang_emb_dim)
        question = q_emb[:, :self.question_len]                   # (Bn, q_len, lang_emb_dim)
        choice   = q_emb[:, self.question_len:]                   # (Bn, c_len, lang_emb_dim)
        q_emb    = torch.cat([
            batch_cat_vec(question, self.mc_question_token),      # (Bn, q_len, input_dim)
            batch_cat_vec(choice,   self.mc_choice_token),        # (Bn, c_len, input_dim)
        ], dim=1)                                                  # (Bn, L, input_dim)

        x, pad_mask = self._process_in_embeddings(v_emb, q_emb, q_pad_mask)
        out = self.transformer_encoder(x, src_key_padding_mask=pad_mask)
        cls_out = out[:, 0, :]                                    # (Bn, d_model)
        logits  = self.mc_answer_mlp(cls_out).view(-1)            # (Bn,)
        return {"answer_logits": logits}

    # ── Main forward ─────────────────────────────────────────────────────────

    def forward(self, inputs: dict) -> dict:
        cls_out = self._cls_forward(inputs)
        mc_out  = self._mc_forward(inputs)
        return {
            "cls_answer_logits": cls_out["answer_logits"] if cls_out is not None else None,
            "mc_answer_logits":  mc_out["answer_logits"]  if mc_out  is not None else None,
        }

    def loss_function(self, data_dict: dict, out_dict: dict) -> dict:
        """Cross-entropy for cls, BCE for mc."""
        cls_logits = out_dict["cls_answer_logits"]
        if cls_logits is None:
            cls_loss = torch.tensor(0., device=self.CLS.device)
        else:
            cls_loss = F.cross_entropy(cls_logits, data_dict["cls_label"].long())

        mc_logits = out_dict["mc_answer_logits"]
        if mc_logits is None:
            mc_loss = torch.tensor(0., device=self.CLS.device)
        else:
            mc_labels = data_dict["mc_label"].float().to(mc_logits.device)
            mc_loss = F.binary_cross_entropy_with_logits(mc_logits, mc_labels)

        return {"cls_answer_loss": cls_loss, "mc_answer_loss": mc_loss}

    # ── Evaluation metrics ────────────────────────────────────────────────────

    @torch.no_grad()
    def calc_eval_metrics(self, data_dict: dict, out_dict: dict) -> dict:
        """Per-question-type accuracy."""
        cls_logits = out_dict["cls_answer_logits"]
        if cls_logits is None:
            cls_acc, cls_bs = 0.0, 0
        else:
            cls_labels = data_dict["cls_label"].long()
            cls_preds  = cls_logits.argmax(-1)
            cls_acc    = (cls_preds == cls_labels).float().mean().item()
            cls_bs     = cls_labels.shape[0]

        mc_logits = out_dict["mc_answer_logits"]
        if mc_logits is None:
            mc_acc, mc_bs = 0.0, 0
            per_subtype = {}
        else:
            mc_labels  = data_dict["mc_label"].to(mc_logits.device)
            mc_preds   = (mc_logits > 0.).float()
            correct    = (mc_preds == mc_labels).float()
            mc_flag    = data_dict["mc_flag"].to(mc_logits.device)
            mc_bs      = int(mc_flag.max().item()) + 1
            # question-level: all choices must be correct
            corr_q = torch.tensor([
                float(correct[mc_flag == i].all().item()) for i in range(mc_bs)
            ], device=mc_logits.device)
            mc_acc = corr_q.mean().item()

            # per subtype: 1=explanatory, 2=predictive, 3=counterfactual
            mc_sub = data_dict["mc_subtype"].to(corr_q.device)
            per_subtype = {}
            for sid, name in [(1, "explanatory"), (2, "predictive"), (3, "counterfactual")]:
                mask = (mc_sub == sid)
                if mask.any():
                    per_subtype[f"{name}_acc"] = corr_q[mask].mean().item()
                    per_subtype[f"{name}_n"]   = mask.sum().item()
                else:
                    per_subtype[f"{name}_acc"] = 0.0
                    per_subtype[f"{name}_n"]   = 0

        return {
            "descriptive_acc":    cls_acc,
            "descriptive_n":      cls_bs,
            "multiple_choice_acc": mc_acc,
            "multiple_choice_n":  mc_bs,
            **per_subtype,
        }


# ── Factory ───────────────────────────────────────────────────────────────────

def build_clevrer_aloe(
    slot_size:        int = 128,
    max_n_objects:    int = 6,
    n_sample_frames:  int = 25,
    max_question_len: int = 20,
    max_choice_len:   int = 12,
    num_layers:       int = 12,
    num_heads:        int = 8,
    input_dim:        int = 16,
    ffn_dim:          int = 512,
    cls_mlp_size:     int = 128,
) -> CLEVRERTransformerModel:
    """Build ALOE with standard CLEVRER VQA settings."""
    input_len = (max_n_objects + 1) * n_sample_frames + max_question_len + max_choice_len
    return CLEVRERTransformerModel(
        transformer_dict=dict(
            input_len    = input_len,
            input_dim    = input_dim,
            pos_enc      = "learnable",
            num_layers   = num_layers,
            num_heads    = num_heads,
            ffn_dim      = ffn_dim,
            norm_first   = True,
            cls_mlp_size = cls_mlp_size,
        ),
        lang_dict=dict(
            question_len          = max_question_len,
            question_vocab_size   = 82,
            answer_vocab_size     = 22,
        ),
        vision_dict=dict(vision_dim=slot_size),
        loss_dict=dict(use_mask_obj_loss=False),
    )
