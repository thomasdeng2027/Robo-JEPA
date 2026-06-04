#!/usr/bin/env python3
"""
train_clevrer_vqa.py — Train the ALOE VQA model on CLEVRER using pre-computed slots.

Full pipeline (run in order):
  1. scripts/train_videosaur_clevrer.py   — train VideoSAUR slot encoder on CLEVRER
  2. scripts/extract_clevrer_slots.py     — extract 128-frame slot trajectories
  3. scripts/rollout_clevrer_slots.py     — extend to 160-frame with C-JEPA predictor
  4. scripts/train_clevrer_vqa.py         — train ALOE QA model  (this script)
  5. scripts/eval_clevrer_vqa.py          — evaluate and report per-type accuracy

Usage:
    # Train ALOE on ground-truth slots (upper bound, no world model)
    python scripts/train_clevrer_vqa.py \
        --data_root data/clevrer \
        --slots     clevrer_slots.pkl \
        --ckpt_dir  checkpoints/aloe_clevrer

    # Train ALOE on world-model rollout slots (main experiment)
    python scripts/train_clevrer_vqa.py \
        --data_root data/clevrer \
        --slots     clevrer_slots_rollout.pkl \
        --ckpt_dir  checkpoints/aloe_clevrer_rollout

    # Dry run (no real data, just verify model forward pass)
    python scripts/train_clevrer_vqa.py --dummy
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

_REPO_ROOT = str(Path(__file__).parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.models.clevrer_aloe import build_clevrer_aloe, CLEVRERTransformerModel
from src.data.clevrer_vqa_dataset import (
    build_clevrer_vqa_datasets,
    make_clevrer_vqa_dataloaders,
    clevrer_collate_fn,
)


# ── Optimizer / scheduler ─────────────────────────────────────────────────────

def build_optimizer(model: nn.Module, lr: float) -> torch.optim.Adam:
    return torch.optim.Adam(model.parameters(), lr=lr)


def build_scheduler(opt, warmup_steps: int, total_steps: int):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


# ── Training step ─────────────────────────────────────────────────────────────

def train_step(batch: dict, model: CLEVRERTransformerModel, device: str) -> dict:
    batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
    out   = model(batch)
    losses = model.loss_function(batch, out)
    loss  = losses["cls_answer_loss"] + losses["mc_answer_loss"]
    return {"loss": loss, **losses}


@torch.no_grad()
def val_step(
    val_loader: DataLoader,
    model:      CLEVRERTransformerModel,
    device:     str,
    n_batches:  int = 200,
) -> dict:
    model.eval()
    total = {}
    counts = {}
    for i, batch in enumerate(val_loader):
        if i >= n_batches:
            break
        batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        out   = model(batch)
        m     = model.calc_eval_metrics(batch, out)
        for k, v in m.items():
            if k.endswith("_n"):
                counts[k] = counts.get(k, 0) + v
            elif k.endswith("_acc"):
                n_key = k.replace("_acc", "_n")
                n     = m.get(n_key, 0)
                total[k] = total.get(k, 0.0) + v * n
                counts[n_key] = counts.get(n_key, 0) + n

    result = {}
    for k in total:
        n_key = k.replace("_acc", "_n")
        n     = counts.get(n_key, 1)
        result[k] = total[k] / max(n, 1)
    model.train()
    return result


# ── Dummy run ─────────────────────────────────────────────────────────────────

def run_dummy(device: str):
    """Verify model forward + backward without real data."""
    print("=== Dummy run (no real data) ===")
    model = build_clevrer_aloe().to(device)
    B, T, N, C, L = 4, 25, 6, 128, 32
    batch = {
        "cls_video_emb":  torch.randn(B, T, N, C, device=device),
        "cls_q_tokens":   torch.randint(0, 82, (B, L), device=device),
        "cls_q_pad_mask": torch.zeros(B, L, dtype=torch.bool, device=device),
        "cls_label":      torch.randint(0, 22, (B,), device=device),
        "mc_video_emb":   torch.randn(B, T, N, C, device=device),
        "mc_q_tokens":    torch.randint(0, 82, (B*3, L), device=device),
        "mc_q_pad_mask":  torch.zeros(B*3, L, dtype=torch.bool, device=device),
        "mc_label":       torch.zeros(B*3, device=device),
        "mc_flag":        torch.tensor([0,0,0,1,1,1,2,2,2,3,3,3], device=device),
        "mc_subtype":     torch.tensor([1,2,3,1], device=device),
    }
    out = model(batch)
    losses = model.loss_function(batch, out)
    loss = losses["cls_answer_loss"] + losses["mc_answer_loss"]
    loss.backward()
    print(f"  cls_loss={losses['cls_answer_loss'].item():.4f}  "
          f"mc_loss={losses['mc_answer_loss'].item():.4f}  "
          f"total={loss.item():.4f}")
    print("=== Dummy run OK ===")


# ── Main training loop ────────────────────────────────────────────────────────

def train(args):
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Build model
    model = build_clevrer_aloe(
        slot_size     = args.slot_size,
        max_n_objects = args.max_n_objects,
        num_layers    = args.num_layers,
        num_heads     = args.num_heads,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"ALOE parameters: {n_params:,}")

    # Data
    print("Building datasets …")
    train_loader, val_loader = make_clevrer_vqa_dataloaders(
        data_root    = args.data_root,
        slots_pkl    = args.slots,
        vocab_file   = args.vocab_file,
        batch_size   = args.batch_size,
        num_workers  = args.num_workers,
    )

    # Optimizer
    total_steps  = args.max_epochs * len(train_loader)
    warmup_steps = int(total_steps * args.warmup_pct)
    opt          = build_optimizer(model, lr=args.lr)
    scheduler    = build_scheduler(opt, warmup_steps, total_steps)

    # W&B (optional)
    use_wandb = args.wandb
    if use_wandb:
        import wandb
        wandb.init(project="robo-jepa-clevrer-vqa",
                   name=args.run_name or "aloe_clevrer",
                   config=vars(args))

    # Checkpoint dir
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(epoch: int, step: int):
        ckpt = {
            "epoch": epoch, "step": step,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": scheduler.state_dict(),
        }
        path = ckpt_dir / f"epoch_{epoch:04d}.pt"
        torch.save(ckpt, path)
        print(f"  [ckpt] saved → {path}")

    # Resume
    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    step = start_epoch * len(train_loader)
    model.train()
    t0 = time.time()

    for epoch in range(start_epoch, args.max_epochs):
        epoch_loss = []
        for batch in train_loader:
            opt.zero_grad()
            info = train_step(batch, model, device)
            loss = info["loss"]
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            scheduler.step()
            epoch_loss.append(loss.item())
            step += 1

        avg_loss = sum(epoch_loss) / len(epoch_loss)
        lr       = scheduler.get_last_lr()[0]
        elapsed  = time.time() - t0
        print(f"epoch={epoch:4d}/{args.max_epochs}  "
              f"loss={avg_loss:.4f}  lr={lr:.2e}  t={elapsed:.0f}s")

        if use_wandb:
            import wandb
            wandb.log({"train/loss": avg_loss, "lr": lr}, step=epoch)

        # Validation
        if (epoch + 1) % args.val_every == 0:
            val_m = val_step(val_loader, model, device)
            desc_acc = val_m.get("descriptive_acc", 0.0)
            mc_acc   = val_m.get("multiple_choice_acc", 0.0)
            exp_acc  = val_m.get("explanatory_acc", 0.0)
            pred_acc = val_m.get("predictive_acc", 0.0)
            cnt_acc  = val_m.get("counterfactual_acc", 0.0)
            print(f"  [val] descriptive={desc_acc:.3f}  "
                  f"MC={mc_acc:.3f}  "
                  f"explanatory={exp_acc:.3f}  "
                  f"predictive={pred_acc:.3f}  "
                  f"counterfactual={cnt_acc:.3f}")
            if use_wandb:
                import wandb
                wandb.log({
                    "val/descriptive_acc":    desc_acc,
                    "val/MC_acc":            mc_acc,
                    "val/explanatory_acc":   exp_acc,
                    "val/predictive_acc":    pred_acc,
                    "val/counterfactual_acc":cnt_acc,
                }, step=epoch)

        # Checkpoint
        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(epoch, step)

    save_checkpoint(args.max_epochs - 1, step)
    print(f"Training done. {step} steps, {time.time()-t0:.0f}s")
    if use_wandb:
        import wandb
        wandb.finish()


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Train ALOE VQA model on CLEVRER slots")
    p.add_argument("--data_root",    required=False, default=None,
                   help="CLEVRER data root (contains questions/train.json etc.)")
    p.add_argument("--slots",        required=False, default=None,
                   help="Slots pickle: {split: {video_fn: array(T, N, C)}}")
    p.add_argument("--vocab_file",   default=None,
                   help="Path to CLEVRER_vocab.json (auto-detected from C-JEPA if not set)")
    p.add_argument("--ckpt_dir",     default="checkpoints/aloe_clevrer")
    p.add_argument("--resume",       default=None)
    p.add_argument("--run_name",     default=None)

    # Model
    p.add_argument("--slot_size",     type=int, default=128)
    p.add_argument("--max_n_objects", type=int, default=6)
    p.add_argument("--num_layers",    type=int, default=12)
    p.add_argument("--num_heads",     type=int, default=8)

    # Training
    p.add_argument("--max_epochs",  type=int,   default=400)
    p.add_argument("--batch_size",  type=int,   default=128)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--warmup_pct",  type=float, default=0.1)
    p.add_argument("--num_workers", type=int,   default=4)
    p.add_argument("--val_every",   type=int,   default=20)
    p.add_argument("--save_every",  type=int,   default=50)
    p.add_argument("--device",      default=None)
    p.add_argument("--wandb",       action="store_true")
    p.add_argument("--dummy",       action="store_true",
                   help="Dry-run forward+backward without real data")
    args = p.parse_args()

    if args.dummy:
        run_dummy(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        return

    if not args.data_root or not args.slots:
        p.error("--data_root and --slots are required unless --dummy is set")

    train(args)


if __name__ == "__main__":
    main()
