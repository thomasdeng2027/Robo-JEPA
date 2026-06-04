#!/usr/bin/env python3
"""
train_videosaur_pusht.py — train VideoSAURWorldModel on Push-T expert videos.

Replicates C-JEPA's VideoSAUR pre-training for Push-T (4 slots, 224px, DINOv2-small)
as described in the C-JEPA paper and config_train_causal_pusht_slot.yaml.

Usage:
    python scripts/train_videosaur_pusht.py \
        --pusht_root ~/.stable_worldmodel

    python scripts/train_videosaur_pusht.py \
        --cfg configs/train/videosaur_pusht.yaml \
        --pusht_root ~/.stable_worldmodel

    python scripts/train_videosaur_pusht.py --dummy  # smoke test (no real data)

Push-T data download:
    See cjepa/DATASET.md → "Push-T Expert Dataset"
    Download pusht_expert_train_video and pusht_expert_val_video from Google Drive,
    extract to ~/.stable_worldmodel/ so that:
        ~/.stable_worldmodel/pusht_expert_train/videos/0_pixels.mp4
        ~/.stable_worldmodel/pusht_expert_val/videos/0_pixels.mp4
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf, DictConfig
from torch.cuda.amp import GradScaler, autocast
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR

from src.data.pusht_dataset import make_pusht_dataloaders
from src.models.videosaur_world_model import VideoSAURWorldModel
from src.utils.videosaur_visualizer import VideoSAURVisualizer


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_run_dir(cfg: DictConfig) -> Path:
    import datetime
    ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    name = cfg.wandb.name or f"pusht_{ts}"
    run_dir = Path(cfg.training.run_dir) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, run_dir / "config.yaml")
    return run_dir


def build_optimizer(model: VideoSAURWorldModel, cfg: DictConfig) -> Adam:
    oc = cfg.optimizer
    return Adam(
        model.trainable_parameters(),
        lr=oc.lr,
        betas=tuple(oc.betas),
        weight_decay=oc.weight_decay,
    )


def build_scheduler(optimizer: Adam, cfg: DictConfig) -> LambdaLR:
    sc     = cfg.scheduler
    warmup = sc.warmup_steps
    name   = sc.get("name", "exp_decay_with_warmup")

    if name == "exp_decay_with_warmup":
        decay      = sc.get("decay_steps", cfg.training.max_steps)
        decay_rate = sc.get("decay_rate", 0.5)

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return step / max(1, warmup)
            s = step - warmup
            d = max(1, decay - warmup)
            return decay_rate ** (s / d)
    else:
        max_steps   = cfg.training.max_steps
        min_lr_frac = sc.get("min_lr_ratio", 0.1)

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return step / max(1, warmup)
            progress = (step - warmup) / max(1, max_steps - warmup)
            cosine   = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_frac + (1.0 - min_lr_frac) * cosine

    return LambdaLR(optimizer, lr_lambda)


def save_checkpoint(step, model, optimizer, scheduler, run_dir, ckpt_dir):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"step_{step:07d}.pt"
    torch.save({
        "step":      step,
        "model":     model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "run_dir":   str(run_dir),
    }, path)
    print(f"  [ckpt] saved → {path}")
    return path


def load_checkpoint(ckpt_path, model, optimizer=None, scheduler=None):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    step = ckpt.get("step", 0)
    print(f"  [ckpt] resumed from {ckpt_path} @ step {step}")
    return step


def train_step(batch, model, device, scaler, optimizer, scheduler, grad_clip, use_amp):
    frames = batch["frames"].to(device, non_blocking=True)

    optimizer.zero_grad(set_to_none=True)
    with autocast(enabled=use_amp):
        out = model(frames)

    loss = out["loss"]
    scaler.scale(loss).backward()
    if grad_clip > 0:
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.trainable_parameters(), grad_clip)
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()

    return {
        "loss":           loss.item(),
        "loss_featrec":   out["loss_featrec"].item(),
        "loss_timesim":   out["loss_timesim"].item(),
        "loss_diversity": out["loss_diversity"].item(),
        "loss_entropy":   out["loss_entropy"].item(),
        "lr":             scheduler.get_last_lr()[0],
    }


@torch.no_grad()
def val_step(val_loader, model, visualizer, device, step,
             n_val_batches=50, n_viz_gifs=4, use_amp=True):
    model.eval()
    losses, featrec_losses, timesim_losses, diversity_losses, entropy_losses = \
        [], [], [], [], []

    n_avail     = min(n_val_batches, len(val_loader))
    viz_indices = sorted(set(
        int(round(x)) for x in np.linspace(0, n_avail - 1, n_viz_gifs)
    ))
    viz_count = 0

    for i, batch in enumerate(val_loader):
        if i >= n_val_batches:
            break
        frames = batch["frames"].to(device, non_blocking=True)
        with autocast(enabled=use_amp):
            out = model(frames)
        losses.append(out["loss"].item())
        featrec_losses.append(out["loss_featrec"].item())
        timesim_losses.append(out["loss_timesim"].item())
        diversity_losses.append(out["loss_diversity"].item())
        entropy_losses.append(out["loss_entropy"].item())

        if i in viz_indices and viz_count < n_viz_gifs:
            visualizer.save_gif(
                frames=frames[0],
                attn=out["attn"][0],
                step=step,
                tag=f"val_viz_{viz_count}",
            )
            viz_count += 1

    model.train()
    return {
        "val/loss":           float(np.mean(losses)),
        "val/loss_featrec":   float(np.mean(featrec_losses)),
        "val/loss_timesim":   float(np.mean(timesim_losses)),
        "val/loss_diversity": float(np.mean(diversity_losses)),
        "val/loss_entropy":   float(np.mean(entropy_losses)),
    }


def run_dummy(cfg: DictConfig):
    print("=== Smoke test (Push-T, no real data) ===")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = VideoSAURWorldModel.from_config(cfg).to(device)
    model.train()
    B, T, H, W = 2, cfg.data.clip_len, cfg.data.image_size, cfg.data.image_size
    frames = torch.randn(B, T, 3, H, W, device=device)
    out = model(frames)
    print(f"  loss:         {out['loss'].item():.4f}")
    print(f"  loss_featrec: {out['loss_featrec'].item():.4f}")
    print(f"  loss_timesim: {out['loss_timesim'].item():.4f}")
    print(f"  slots shape:  {out['slots'].shape}")
    print(f"  attn shape:   {out['attn'].shape}")
    print(f"  trainable:    {model.trainable_parameter_count():,} params")
    out["loss"].backward()
    print("  backward OK")
    print("=== Smoke test passed ===\n")


def train(cfg: DictConfig):
    seed_everything(cfg.seed)
    device = cfg.training.device
    if not torch.cuda.is_available():
        device = "cpu"
        print("[Warning] CUDA not available, falling back to CPU")

    run_dir  = build_run_dir(cfg)
    ckpt_dir = Path(cfg.training.checkpoint_dir)
    print(f"[train] run_dir  = {run_dir}")
    print(f"[train] ckpt_dir = {ckpt_dir}")

    # ── Data ──
    pusht_root = cfg.data.get("pusht_root") or os.environ.get("PUSHT_ROOT")
    if pusht_root is None:
        raise ValueError(
            "Set data.pusht_root in the config, PUSHT_ROOT env var, or pass --pusht_root.\n"
            "Expected layout: pusht_root/pusht_expert_train/videos/*.mp4"
        )
    generated_dir = cfg.data.get("generated_dir", None)

    train_loader, val_loader = make_pusht_dataloaders(
        pusht_root    = pusht_root,
        generated_dir = generated_dir,
        clip_len      = cfg.data.clip_len,
        frame_stride  = cfg.data.frame_stride,
        image_size    = cfg.data.image_size,
        batch_size    = cfg.data.batch_size,
        num_workers   = cfg.data.num_workers,
        seed          = cfg.data.seed,
        h_flip_prob   = cfg.data.get("h_flip_prob", 0.0),
    )

    # ── Model ──
    model = VideoSAURWorldModel.from_config(cfg).to(device)
    model.train()
    print(f"[train] Trainable params: {model.trainable_parameter_count():,} "
          f"/ {model.total_parameter_count():,} total")

    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    scaler    = GradScaler(enabled=cfg.training.use_amp)

    start_step = 0
    resume_from = cfg.training.get("resume_from")
    if resume_from:
        start_step = load_checkpoint(resume_from, model, optimizer, scheduler)

    visualizer = VideoSAURVisualizer(
        run_dir    = run_dir,
        num_slots  = cfg.model.num_slots,
        patch_h    = cfg.model.image_size // VideoSAURWorldModel.PATCH_SIZE,
        patch_w    = cfg.model.image_size // VideoSAURWorldModel.PATCH_SIZE,
        image_size = cfg.model.image_size,
    )

    max_steps  = cfg.training.max_steps
    val_every  = cfg.training.val_every_n_steps
    log_every  = cfg.training.log_every_n_steps
    save_every = cfg.training.save_every_n_steps
    grad_clip  = cfg.training.grad_clip
    use_amp    = cfg.training.use_amp

    step      = start_step
    data_iter = iter(train_loader)
    t0        = time.time()
    log_losses = []

    print(f"\n[train] Starting from step {step} → {max_steps}")
    model.train()

    while step < max_steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        metrics = train_step(
            batch, model, device, scaler, optimizer, scheduler, grad_clip, use_amp
        )
        log_losses.append(metrics)
        step += 1

        if step % log_every == 0:
            avg = {k: float(np.mean([m[k] for m in log_losses])) for k in log_losses[0]}
            elapsed = time.time() - t0
            steps_per_sec = log_every / max(elapsed, 1e-6)
            t0 = time.time()
            log_losses.clear()
            print(
                f"  step {step:6d}/{max_steps}  "
                f"loss={avg['loss']:.4f}  "
                f"featrec={avg['loss_featrec']:.4f}  "
                f"timesim={avg['loss_timesim']:.4f}  "
                f"lr={avg['lr']:.2e}  "
                f"{steps_per_sec:.1f} it/s"
            )

        if step % val_every == 0:
            print(f"\n  [val] step {step} …")
            val_metrics = val_step(val_loader, model, visualizer, device, step,
                                   use_amp=use_amp)
            print(f"  [val] loss={val_metrics['val/loss']:.4f}  "
                  f"featrec={val_metrics['val/loss_featrec']:.4f}  "
                  f"timesim={val_metrics['val/loss_timesim']:.4f}\n")

        if step % save_every == 0:
            save_checkpoint(step, model, optimizer, scheduler, run_dir, ckpt_dir)

    save_checkpoint(step, model, optimizer, scheduler, run_dir, ckpt_dir)
    print(f"\n[train] Done at step {step}.")


def main():
    parser = argparse.ArgumentParser(description="Train VideoSAUR on Push-T expert videos")
    parser.add_argument("--cfg",        default="configs/train/videosaur_pusht.yaml")
    parser.add_argument("--pusht_root", default=None,
                        help="Path to stable-worldmodel root (overrides config / PUSHT_ROOT env var)")
    parser.add_argument("--resume",     default=None,
                        help="Checkpoint path to resume from")
    parser.add_argument("--dummy",      action="store_true",
                        help="Run smoke test without real data")
    parser.add_argument("overrides",    nargs="*",
                        help="OmegaConf overrides e.g. training.max_steps=50000")
    args = parser.parse_args()

    cfg: DictConfig = OmegaConf.load(args.cfg)
    if args.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    if args.resume:
        cfg.training.resume_from = args.resume
    if args.pusht_root:
        cfg.data.pusht_root = args.pusht_root

    if args.dummy:
        run_dummy(cfg)
        return

    train(cfg)


if __name__ == "__main__":
    main()
