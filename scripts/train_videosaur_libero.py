#!/usr/bin/env python3
"""
train_videosaur_libero.py — train VideoSAURWorldModel on LIBERO-100.

Usage:
    python scripts/train_videosaur_libero.py                          # default config
    python scripts/train_videosaur_libero.py --cfg configs/train/videosaur_libero.yaml
    python scripts/train_videosaur_libero.py --resume checkpoints/videosaur_libero/step_010000.pt
    python scripts/train_videosaur_libero.py --dummy   # smoke test (no real data)

The script:
  1. Loads the YAML config (via OmegaConf).
  2. Builds trajectory-level 80/10/10 split (or loads from cache JSON).
  3. Builds (train, val, test) DataLoaders.
  4. Instantiates VideoSAURWorldModel.
  5. Trains with Adam + cosine LR schedule.
  6. Saves checkpoints + slot visualizations every N steps.
  7. Runs long-horizon eval on test split at the end.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from pathlib import Path

# ── Repo root on sys.path ─────────────────────────────────────────────────────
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

from src.data.libero100_dataset import find_libero100_demos
from src.data.trajectory_split import load_or_create_split
from src.data.videosaur_dataset import make_videosaur_dataloaders
from src.eval.long_horizon_eval import LongHorizonEvaluator
from src.models.videosaur_world_model import VideoSAURWorldModel
from src.utils.videosaur_visualizer import VideoSAURVisualizer

# ── Utilities ─────────────────────────────────────────────────────────────────


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_run_dir(cfg: DictConfig) -> Path:
    """Create a timestamped output directory under cfg.training.run_dir."""
    import datetime
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    name = cfg.wandb.name or f"vs_{ts}"
    run_dir = Path(cfg.training.run_dir) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    # Save config snapshot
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
    """LR schedule with linear warmup. Supports cosine and exp_decay_with_warmup."""
    sc      = cfg.scheduler
    warmup  = sc.warmup_steps
    min_lr  = sc.get("min_lr_ratio", 0.0)
    name    = sc.get("name", "cosine")

    if name == "exp_decay_with_warmup":
        decay = sc.get("decay_steps", cfg.training.max_steps)
        decay_rate = sc.get("decay_rate", 0.5)  # paper default: LR halves over decay_steps

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return step / max(1, warmup)
            s = step - warmup
            d = max(1, decay - warmup)
            return decay_rate ** (s / d)

    else:  # cosine (default)
        max_steps   = cfg.training.max_steps
        min_lr_frac = sc.get("min_lr_ratio", 0.1)

        def lr_lambda(step: int) -> float:
            if step < warmup:
                return step / max(1, warmup)
            progress = (step - warmup) / max(1, max_steps - warmup)
            cosine   = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_frac + (1.0 - min_lr_frac) * cosine

    return LambdaLR(optimizer, lr_lambda)


# ── Checkpoint helpers ────────────────────────────────────────────────────────


def save_checkpoint(
    step:      int,
    model:     VideoSAURWorldModel,
    optimizer: Adam,
    scheduler: LambdaLR,
    run_dir:   Path,
    ckpt_dir:  Path,
):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"step_{step:07d}.pt"
    torch.save(
        {
            "step":           step,
            "model":          model.state_dict(),
            "optimizer":      optimizer.state_dict(),
            "scheduler":      scheduler.state_dict(),
            "run_dir":        str(run_dir),
        },
        path,
    )
    print(f"  [ckpt] saved → {path}")
    return path


def load_checkpoint(
    ckpt_path: str,
    model:     VideoSAURWorldModel,
    optimizer: Adam | None = None,
    scheduler: LambdaLR | None = None,
) -> int:
    """Load checkpoint; returns the step it was saved at."""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    step = ckpt.get("step", 0)
    print(f"  [ckpt] resumed from {ckpt_path} @ step {step}")
    return step


# ── Training / validation steps ───────────────────────────────────────────────


def train_step(
    batch:     dict,
    model:     VideoSAURWorldModel,
    device:    str,
    scaler:    GradScaler,
    optimizer: Adam,
    scheduler: LambdaLR,
    grad_clip: float,
    use_amp:   bool,
) -> dict:
    frames = batch["frames"].to(device, non_blocking=True)  # (B, T, 3, H, W)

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
def val_step(
    val_loader: torch.utils.data.DataLoader,
    model:      VideoSAURWorldModel,
    visualizer: VideoSAURVisualizer,
    device:     str,
    step:       int,
    n_val_batches: int = 50,
    n_viz_gifs:    int = 4,
    use_amp:    bool   = True,
) -> dict:
    model.eval()
    losses, featrec_losses, timesim_losses, diversity_losses, entropy_losses = [], [], [], [], []

    # Pick batch indices spread across val set, deduplicated
    n_avail = min(n_val_batches, len(val_loader))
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

        if visualizer is not None and i in viz_indices:
            try:
                b = random.randint(0, frames.shape[0] - 1)
                attn = out["attn"][b].cpu()   # (T, N, P)
                frm  = frames[b].cpu()        # (T, 3, H, W)
                # Use viz_count in tag so each GIF gets a unique filename
                tag = f"val_{viz_count}"

                visualizer.save_gif(frm, attn, step=step, tag=tag)
                visualizer.save_slot_masks(frm, attn, step=step, tag=f"val_{viz_count}")
                viz_count += 1
            except Exception as e:
                print(f"  [viz] Warning: {e}")

    model.train()
    return {
        "val/loss":           float(np.mean(losses)),
        "val/loss_featrec":   float(np.mean(featrec_losses)),
        "val/loss_timesim":   float(np.mean(timesim_losses)),
        "val/loss_diversity": float(np.mean(diversity_losses)),
        "val/loss_entropy":   float(np.mean(entropy_losses)),
    }


# ── W&B ──────────────────────────────────────────────────────────────────────


def maybe_log_wandb(cfg: DictConfig, metrics: dict, step: int):
    if not cfg.wandb.enable:
        return
    try:
        import wandb
        wandb.log(metrics, step=step)
    except Exception:
        pass


# ── Dummy smoke test ──────────────────────────────────────────────────────────


def run_dummy(cfg: DictConfig):
    """Instantiate model, run one forward pass on a random batch, print shapes."""
    print("\n=== Dummy smoke test ===")
    device = cfg.training.device if torch.cuda.is_available() else "cpu"
    model  = VideoSAURWorldModel.from_config(cfg).to(device)
    model.train()

    B, T = 2, cfg.data.clip_len
    H = W = cfg.data.image_size
    frames = torch.randn(B, T, 3, H, W, device=device)

    out = model(frames)
    print(f"  loss:           {out['loss'].item():.4f}")
    print(f"  loss_featrec:   {out['loss_featrec'].item():.4f}")
    print(f"  loss_timesim:   {out['loss_timesim'].item():.4f}")
    print(f"  slots shape:    {out['slots'].shape}")
    print(f"  attn shape:     {out['attn'].shape}")
    trainable = model.trainable_parameter_count()
    total     = model.total_parameter_count()
    print(f"  trainable params: {trainable:,} / {total:,} total")
    out["loss"].backward()
    print("  backward OK")
    print("=== Smoke test passed ===\n")


# ── Main training loop ────────────────────────────────────────────────────────


def train(cfg: DictConfig):
    seed_everything(cfg.seed)

    device = cfg.training.device
    if not torch.cuda.is_available():
        device = "cpu"
        print("[Warning] CUDA not available, falling back to CPU")

    # ── Run directory ──
    run_dir  = build_run_dir(cfg)
    ckpt_dir = Path(cfg.training.checkpoint_dir)
    print(f"[train] run_dir  = {run_dir}")
    print(f"[train] ckpt_dir = {ckpt_dir}")

    # ── Data ──
    libero_root = cfg.data.libero_root or os.environ.get("LIBERO_DATASETS_DIR")
    if libero_root is None:
        raise ValueError(
            "Set data.libero_root in the config or LIBERO_DATASETS_DIR env var."
        )
    demo_files = find_libero100_demos(libero_root)
    print(f"[train] Found {len(demo_files)} LIBERO-100 HDF5 files")

    split = load_or_create_split(
        demo_files,
        split_json  = cfg.data.split_json,
        train_frac  = cfg.data.train_frac,
        val_frac    = cfg.data.val_frac,
        seed        = cfg.data.seed,
    )
    print(f"[train] Split: {len(split['train'])} train / "
          f"{len(split['val'])} val / {len(split['test'])} test trajectories")

    train_loader, val_loader, test_loader = make_videosaur_dataloaders(
        split,
        clip_len       = cfg.data.clip_len,
        frame_stride   = cfg.data.frame_stride,
        image_size     = cfg.data.image_size,
        camera         = cfg.data.camera,
        batch_size     = cfg.data.batch_size,
        num_workers    = cfg.data.num_workers,
        seed           = cfg.data.seed,
        clips_per_traj = cfg.data.get("clips_per_traj", 1),
    )

    # ── Model ──
    model = VideoSAURWorldModel.from_config(cfg).to(device)
    model.train()
    print(f"[train] Trainable params: {model.trainable_parameter_count():,} "
          f"/ {model.total_parameter_count():,} total")

    # ── Optimizer & scheduler ──
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)
    scaler    = GradScaler(enabled=cfg.training.use_amp)

    # ── Resume ──
    start_step = 0
    resume_from = cfg.training.get("resume_from")
    reset_optimizer = cfg.training.get("reset_optimizer", False)
    if resume_from:
        if reset_optimizer:
            # Load model weights only — optimizer/scheduler start fresh from config LR
            start_step = load_checkpoint(resume_from, model)
            print(f"  [ckpt] optimizer reset — using lr={cfg.optimizer.lr} from config")
        else:
            start_step = load_checkpoint(resume_from, model, optimizer, scheduler)

    # ── Visualizer ──
    visualizer = VideoSAURVisualizer(
        run_dir    = run_dir,
        num_slots  = cfg.model.num_slots,
        patch_h    = cfg.model.image_size // VideoSAURWorldModel.PATCH_SIZE,
        patch_w    = cfg.model.image_size // VideoSAURWorldModel.PATCH_SIZE,
        image_size = cfg.model.image_size,
    )

    # ── W&B ──
    if cfg.wandb.enable:
        try:
            import wandb
            wandb.init(
                project = cfg.wandb.project,
                entity  = cfg.wandb.entity or None,
                name    = cfg.wandb.name or run_dir.name,
                config  = OmegaConf.to_container(cfg, resolve=True),
            )
        except Exception as e:
            print(f"[wandb] Init failed: {e}")

    # ── Training loop ──
    max_steps       = cfg.training.max_steps
    val_every       = cfg.training.val_every_n_steps
    log_every       = cfg.training.log_every_n_steps
    save_every      = cfg.training.save_every_n_steps
    viz_every       = cfg.training.viz_every_n_steps
    grad_clip       = cfg.training.grad_clip
    use_amp         = cfg.training.use_amp

    step         = start_step
    data_iter    = iter(train_loader)
    t0           = time.time()
    log_losses   = []

    print(f"\n[train] Starting from step {step} → {max_steps}")
    model.train()

    while step < max_steps:
        # ── Get next batch (cycle the loader) ──
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            batch = next(data_iter)

        # ── Train step ──
        metrics = train_step(
            batch, model, device, scaler, optimizer, scheduler, grad_clip, use_amp
        )
        log_losses.append(metrics)
        step += 1

        # ── Logging ──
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
                f"diversity={avg['loss_diversity']:.4f}  "
                f"entropy={avg['loss_entropy']:.4f}  "
                f"lr={avg['lr']:.2e}  "
                f"{steps_per_sec:.1f} it/s"
            )
            maybe_log_wandb(cfg, {f"train/{k}": v for k, v in avg.items()}, step)

        # ── Validation ──
        if step % val_every == 0:
            print(f"\n  [val] step {step} …")
            val_metrics = val_step(
                val_loader, model, visualizer, device, step,
                use_amp=use_amp,
            )
            print(f"  [val] loss={val_metrics['val/loss']:.4f}  "
                  f"featrec={val_metrics['val/loss_featrec']:.4f}  "
                  f"timesim={val_metrics['val/loss_timesim']:.4f}\n")
            maybe_log_wandb(cfg, val_metrics, step)

        # ── Checkpoint ──
        if step % save_every == 0:
            save_checkpoint(step, model, optimizer, scheduler, run_dir, ckpt_dir)

    # ── Final checkpoint ──
    save_checkpoint(step, model, optimizer, scheduler, run_dir, ckpt_dir)
    print(f"\n[train] Training complete at step {step}.")

    # ── Long-horizon evaluation on test split ──
    print("\n[eval] Running long-horizon evaluation on test trajectories …")
    evaluator = LongHorizonEvaluator(
        model          = model,
        device         = device,
        max_trajectories = cfg.eval.max_test_trajectories,
        chunk_size     = 20,
    )
    lh_results = evaluator.evaluate(
        split["test"],
        image_size = cfg.data.image_size,
        camera     = cfg.data.camera,
        max_T      = cfg.eval.max_trajectory_frames,
    )
    if lh_results:
        print("[eval] Long-horizon results:")
        for k, v in sorted(lh_results.items()):
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")
        maybe_log_wandb(cfg, {f"eval/{k}": v for k, v in lh_results.items()
                               if isinstance(v, float)}, step)

    # Save eval results
    import json
    eval_path = run_dir / "long_horizon_eval.json"
    with open(eval_path, "w") as f:
        json.dump(
            {k: v for k, v in lh_results.items() if not isinstance(v, dict)},
            f, indent=2,
        )
    print(f"[eval] Saved → {eval_path}")

    if cfg.wandb.enable:
        try:
            import wandb
            wandb.finish()
        except Exception:
            pass


# ── Entry point ───────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Train VideoSAUR on LIBERO-100")
    parser.add_argument(
        "--cfg", default="configs/train/videosaur_libero.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--resume", default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--reset_optimizer", action="store_true",
        help="When resuming, load model weights only — start optimizer/scheduler fresh from config LR",
    )
    parser.add_argument(
        "--dummy", action="store_true",
        help="Run a dummy forward pass to verify shapes, then exit",
    )
    parser.add_argument(
        "overrides", nargs="*",
        help="OmegaConf dot-notation overrides (e.g. training.max_steps=50000)",
    )
    args = parser.parse_args()

    cfg: DictConfig = OmegaConf.load(args.cfg)
    if args.overrides:
        overrides = OmegaConf.from_dotlist(args.overrides)
        cfg = OmegaConf.merge(cfg, overrides)
    if args.resume:
        cfg.training.resume_from = args.resume
    if args.reset_optimizer:
        cfg.training.reset_optimizer = True

    if args.dummy:
        run_dummy(cfg)
        return

    train(cfg)


if __name__ == "__main__":
    main()
