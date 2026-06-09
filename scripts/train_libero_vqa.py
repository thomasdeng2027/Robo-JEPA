#!/usr/bin/env python3
"""
train_libero_vqa.py — Train a task-match VQA model on LIBERO-100 slot trajectories.

Evaluation question: given a slot trajectory, which task description is correct?

Each training sample is a multiple-choice question:
  - slot trajectory (T, N, C) from VideoSAUR
  - K candidate task descriptions (1 correct + K-1 distractors)
  - Binary label per choice

This trains the ALOE MC head (same architecture as CLEVRER VQA) to check whether
VideoSAUR + C-JEPA predictor slots capture task-relevant visual information.

Full pipeline:
  1. scripts/extract_slots.py            — extract GT slot trajectories
  2. scripts/rollout_libero_slots.py     — optionally extend with predicted slots
  3. scripts/train_libero_vqa.py         — train ALOE on task-match (this script)
  4. scripts/eval_libero_vqa.py          — report task-match accuracy

Usage:
    # Train on GT slots (upper bound)
    python scripts/train_libero_vqa.py \
        --slot_cache slot_cache/libero100_videosaur \
        --ckpt_dir   checkpoints/aloe_libero_gt

    # Train on predicted rollout slots (main experiment)
    python scripts/train_libero_vqa.py \
        --slot_cache slot_cache/libero100_videosaur_rollout \
        --ckpt_dir   checkpoints/aloe_libero_rollout

    # Dry run (no data needed)
    python scripts/train_libero_vqa.py --dummy
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

_REPO_ROOT = str(Path(__file__).parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.models.clevrer_aloe import CLEVRERTransformerModel
from src.data.libero_vqa_dataset import (
    build_libero_vqa_datasets,
    make_libero_vqa_dataloaders,
    libero_vqa_collate_fn,
    build_libero_vocab,
)


def build_aloe_for_libero(
    vocab_size:      int,
    slot_size:       int = 128,
    n_sample_frames: int = 10,
    n_distractors:   int = 3,
    max_task_len:    int = 20,
    num_layers:      int = 6,
    num_heads:       int = 8,
    ffn_dim:         int = 512,
) -> CLEVRERTransformerModel:
    """
    Build ALOE for LIBERO task-match classification.

    Uses only the MC head (no cls head needed for binary task matching).
    Sequence: CLS + T*N vision tokens + max_task_len question tokens.
    """
    n_choices    = n_distractors + 1
    input_len    = (1 + n_sample_frames) * max(1, 1) + max_task_len   # kept symmetric
    # Proper: CLS + T*N + max_task_len (no choice padding needed since each choice
    # is one standalone description, not question+choice concat)
    # We embed each candidate description as the full "question" token sequence,
    # so q_len = max_task_len, c_len = 0. Pad c_len to 0 doesn't work cleanly
    # with the MC split in ALOE (_mc_forward splits at self.question_len).
    # → Use question_len=max_task_len, max_choice_len=0, so q_tokens is max_task_len
    #   and the choice split is a no-op (choice is empty).
    # input_len = (n_sample_frames * N_slots) + max_task_len + 0 = depends on N
    # We don't know N at build time, so use the ALOE input_len formula with
    # max_n_objects=slot_count. Pass n_slots as a proxy here.
    # For the vision: T*N where T=n_sample_frames, N=slot_count (e.g., 7)
    # We estimate using slot_count=7 (LIBERO VideoSAUR default).
    # The transformer uses learnable pos_emb of length input_len+1; padding mask
    # is always computed from actual sequence length so this just bounds the emb.
    n_slots_est  = 7   # VideoSAUR default; pos_emb is sized for this
    actual_len   = (n_slots_est + 1) * n_sample_frames + max_task_len
    return CLEVRERTransformerModel(
        transformer_dict=dict(
            input_len    = actual_len,
            input_dim    = 16,
            pos_enc      = "learnable",
            num_layers   = num_layers,
            num_heads    = num_heads,
            ffn_dim      = ffn_dim,
            norm_first   = True,
            cls_mlp_size = 128,
        ),
        lang_dict=dict(
            question_len        = max_task_len,  # full token seq is the "question"
            question_vocab_size = vocab_size,
            answer_vocab_size   = 22,            # unused for MC, kept for compatibility
        ),
        vision_dict=dict(vision_dim=slot_size),
        loss_dict=dict(use_mask_obj_loss=False),
    )


def build_scheduler(opt, warmup_steps, total_steps):
    def lr_fn(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)


def run_dummy(device: str):
    print("=== Dummy run (LIBERO VQA, no real data) ===")
    vocab_size = 150   # rough LIBERO-100 vocab estimate
    model = build_aloe_for_libero(vocab_size).to(device)
    B, T, N, C, L = 4, 10, 7, 128, 20
    n_choices = 4
    batch = {
        "mc_video_emb":  torch.randn(B, T, N, C, device=device),
        "mc_q_tokens":   torch.randint(0, vocab_size, (B * n_choices, L), device=device),
        "mc_q_pad_mask": torch.zeros(B * n_choices, L, dtype=torch.bool, device=device),
        "mc_label":      torch.tensor([1,0,0,0]*B, dtype=torch.float32, device=device),
        "mc_flag":       torch.tensor(
            [i for i in range(B) for _ in range(n_choices)], device=device),
        "mc_subtype":    torch.zeros(B, dtype=torch.long, device=device),
        "cls_q_tokens":  torch.zeros(0, dtype=torch.long, device=device),
        "cls_q_pad_mask":torch.zeros(0, dtype=torch.bool, device=device),
        "cls_label":     torch.zeros(0, dtype=torch.long, device=device),
        "cls_video_emb": torch.zeros(0, dtype=torch.float32, device=device),
    }
    out = model(batch)
    losses = model.loss_function(batch, out)
    loss = losses["mc_answer_loss"]
    loss.backward()
    metrics = model.calc_eval_metrics(batch, out)
    print(f"  mc_loss={loss.item():.4f}  "
          f"task_match_acc={metrics.get('multiple_choice_acc', 0):.4f}")
    print("=== Dummy OK ===")


@torch.no_grad()
def val_step(val_loader, model, device, n_batches=100):
    model.eval()
    total_acc, total_n = 0.0, 0
    for i, batch in enumerate(val_loader):
        if i >= n_batches:
            break
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        out = model(batch)
        m   = model.calc_eval_metrics(batch, out)
        n   = m.get("multiple_choice_n", 0)
        total_acc += m.get("multiple_choice_acc", 0.0) * n
        total_n   += n
    model.train()
    return total_acc / max(total_n, 1)


def train(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Build data
    print("Building LIBERO VQA datasets …")
    train_loader, val_loader = make_libero_vqa_dataloaders(
        slot_cache_dir  = args.slot_cache,
        batch_size      = args.batch_size,
        num_workers     = args.num_workers,
        n_sample_frames = args.n_sample_frames,
        n_distractors   = args.n_distractors,
        max_task_len    = args.max_task_len,
        val_fraction    = args.val_fraction,
        num_slots       = args.num_slots,
    )

    # Build vocab to get vocab size
    from src.data.libero_vqa_dataset import _discover_trajectories
    trajs = _discover_trajectories(args.slot_cache)
    task_names = sorted(set(t["task_name"] for t in trajs))
    vocab = build_libero_vocab(task_names)
    vocab_size = len(vocab)

    # Build model
    model = build_aloe_for_libero(
        vocab_size      = vocab_size,
        slot_size       = args.slot_size,
        n_sample_frames = args.n_sample_frames,
        n_distractors   = args.n_distractors,
        max_task_len    = args.max_task_len,
        num_layers      = args.num_layers,
        num_heads       = args.num_heads,
        ffn_dim         = args.ffn_dim,
    ).to(device)
    n = sum(p.numel() for p in model.parameters())
    print(f"ALOE parameters: {n:,}  vocab_size={vocab_size}")

    total_steps  = args.max_epochs * len(train_loader)
    warmup_steps = int(total_steps * args.warmup_pct)
    opt          = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler    = build_scheduler(opt, warmup_steps, total_steps)

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(epoch):
        ckpt = {
            "epoch": epoch, "model": model.state_dict(),
            "optimizer": opt.state_dict(), "scheduler": scheduler.state_dict(),
            "vocab_size": vocab_size, "task_names": task_names,
            "args": vars(args),
        }
        path = ckpt_dir / f"epoch_{epoch:04d}.pt"
        torch.save(ckpt, path)
        print(f"  [ckpt] → {path}")

    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"Resumed at epoch {start_epoch}")

    model.train()
    t0 = time.time()

    for epoch in range(start_epoch, args.max_epochs):
        epoch_losses = []
        for batch in train_loader:
            batch = {k: v.to(device) if torch.is_tensor(v) else v
                     for k, v in batch.items()}
            opt.zero_grad()
            out    = model(batch)
            losses = model.loss_function(batch, out)
            loss   = losses["mc_answer_loss"]   # MC-only for LIBERO
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            scheduler.step()
            epoch_losses.append(loss.item())

        avg_loss = sum(epoch_losses) / len(epoch_losses)
        print(f"epoch={epoch:4d}/{args.max_epochs}  "
              f"loss={avg_loss:.4f}  lr={scheduler.get_last_lr()[0]:.2e}  "
              f"t={time.time()-t0:.0f}s")

        if (epoch + 1) % args.val_every == 0:
            acc = val_step(val_loader, model, device)
            print(f"  [val] task_match_acc={acc:.4f}")

        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(epoch)

    save_checkpoint(args.max_epochs - 1)
    print(f"Training done.")


def main():
    p = argparse.ArgumentParser(description="Train ALOE task-match model on LIBERO")
    p.add_argument("--slot_cache",    default=None,
                   help="Slot cache dir from scripts/extract_slots.py")
    p.add_argument("--ckpt_dir",      default="checkpoints/aloe_libero")
    p.add_argument("--resume",        default=None)
    # Model
    p.add_argument("--slot_size",       type=int, default=128)
    p.add_argument("--n_sample_frames", type=int, default=10,
                   help="Frames to sample per trajectory")
    p.add_argument("--n_distractors",   type=int, default=3,
                   help="Wrong task choices per question")
    p.add_argument("--max_task_len",    type=int, default=20)
    p.add_argument("--num_slots",       type=int, default=None,
                   help="Truncate slot dim to this value (e.g. 7 to match predictor)")
    p.add_argument("--num_layers",      type=int, default=6)
    p.add_argument("--num_heads",       type=int, default=8)
    p.add_argument("--ffn_dim",         type=int, default=512)
    # Training
    p.add_argument("--max_epochs",  type=int,   default=200)
    p.add_argument("--batch_size",  type=int,   default=64)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--warmup_pct",  type=float, default=0.1)
    p.add_argument("--val_fraction",type=float, default=0.1)
    p.add_argument("--num_workers", type=int,   default=4)
    p.add_argument("--val_every",   type=int,   default=10)
    p.add_argument("--save_every",  type=int,   default=50)
    p.add_argument("--device",      default=None)
    p.add_argument("--dummy",       action="store_true")
    args = p.parse_args()

    if args.dummy:
        run_dummy(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        return

    if not args.slot_cache:
        p.error("--slot_cache is required unless --dummy is set")

    train(args)


if __name__ == "__main__":
    main()
