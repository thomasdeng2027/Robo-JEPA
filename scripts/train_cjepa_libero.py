#!/usr/bin/env python3
"""
train_cjepa_libero.py — Train the Robo-JEPA object-centric world model on LIBERO-100.

Supports two training modes:
  online  — slot encoder runs during training (slow, but no pre-extraction needed)
  offline — pre-extracted slots are loaded from disk (fast)

Usage:
    # Dummy forward pass (no data needed)
    python scripts/train_cjepa_libero.py --dummy

    # Online mode (slot encoder runs each step)
    python scripts/train_cjepa_libero.py \
        --config configs/train/train_cjepa_libero.yaml \
        --mode online

    # Offline mode (pre-extracted slots)
    python scripts/train_cjepa_libero.py \
        --config configs/train/train_cjepa_libero.yaml \
        --mode offline \
        --slot_cache_dir slot_cache/libero100_videosaur
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from omegaconf import OmegaConf

repo_root = Path(__file__).parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.models.cjepa_predictor_adapter import RoboJEPAPredictor
from src.models.slot_encoder_interface import build_slot_encoder


# ── EMA target encoder ────────────────────────────────────────────────────────

class EMAEncoder(nn.Module):
    """Exponential moving average copy of the online slot encoder."""

    def __init__(self, online: nn.Module, decay: float = 0.996):
        super().__init__()
        self.online = online
        self.target = copy.deepcopy(online)
        self.decay = decay
        for p in self.target.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self):
        for op, tp in zip(self.online.parameters(), self.target.parameters()):
            tp.data.mul_(self.decay).add_(op.data, alpha=1 - self.decay)

    @torch.no_grad()
    def encode_target(self, frames: torch.Tensor) -> torch.Tensor:
        """frames: (B, T, 3, H, W) -> slots: (B, T, N, D)"""
        return self.target(frames)


# ── Training step ─────────────────────────────────────────────────────────────

def online_step(
    batch: dict,
    slot_encoder: nn.Module,
    ema: EMAEncoder,
    predictor: RoboJEPAPredictor,
    device: str,
    history_frames: int,
) -> dict:
    """
    One training step using raw frames (online slot extraction).

    frames: (B, T_total, 3, H, W)
    actions: (B, T_total-1, 7)
    """
    frames  = batch["frames"].to(device)   # (B, T_total, 3, H, W)
    actions = batch["actions"].to(device)  # (B, T_total-1, 7)
    B, T_total = frames.shape[:2]

    # Online encoder → context slots
    context_frames = frames[:, :history_frames]         # (B, T_h, 3, H, W)
    context_slots  = slot_encoder(context_frames)       # (B, T_h, N, D)

    # EMA target encoder → target slots for all T frames
    target_slots = ema.encode_target(frames)             # (B, T_total, N, D)

    # Predictor training step
    context_actions = actions[:, :history_frames - 1]   # (B, T_h-1, 7)
    loss, info = predictor.training_step(
        slots=context_slots,
        target_slots=target_slots,
        actions=context_actions,
    )
    return {"loss": loss, **info}


def offline_step(
    batch: dict,
    predictor: RoboJEPAPredictor,
    device: str,
    history_frames: int,
) -> dict:
    """
    One training step using pre-extracted slots (offline mode).

    slots: (B, T_total, N, D)
    actions: (B, T_total-1, 7)
    """
    slots   = batch["slots"].to(device)    # (B, T_total, N, D)
    actions = batch["actions"].to(device)  # (B, T_total-1, 7)

    context_slots   = slots[:, :history_frames]          # (B, T_h, N, D)
    target_slots    = slots                              # (B, T_total, N, D)
    context_actions = actions[:, :history_frames - 1]   # (B, T_h-1, 7)

    loss, info = predictor.training_step(
        slots=context_slots,
        target_slots=target_slots,
        actions=context_actions,
    )
    return {"loss": loss, **info}


# ── Main ──────────────────────────────────────────────────────────────────────

def build_optimizer(model: nn.Module, cfg) -> torch.optim.Optimizer:
    opt_cfg = cfg.optimizer
    name = opt_cfg.get("name", "AdamW")
    lr   = float(opt_cfg.lr)
    wd   = float(opt_cfg.get("weight_decay", 1e-4))
    betas = tuple(opt_cfg.get("betas", [0.9, 0.95]))
    if name == "AdamW":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=betas)
    elif name == "Adam":
        return torch.optim.Adam(model.parameters(), lr=lr, betas=betas)
    raise ValueError(f"Unknown optimizer: {name}")


def build_scheduler(opt, cfg, total_steps: int):
    sch_cfg = cfg.scheduler
    name = sch_cfg.get("name", "cosine")
    warmup = int(sch_cfg.get("warmup_steps", 2000))

    def warmup_cosine(step):
        if step < warmup:
            return step / max(warmup, 1)
        progress = (step - warmup) / max(total_steps - warmup, 1)
        import math
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine)


def run_dummy():
    """Run a dummy forward+backward without any real data."""
    print("=== Dummy training step (no data) ===")
    from src.models.cjepa_predictor_adapter import dummy_training_step
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dummy_training_step(device)
    print("Dummy step OK.")


def train(cfg_path: str, mode: str, slot_cache_dir: str | None, resume_from: str | None = None):
    cfg = OmegaConf.load(cfg_path)
    device = cfg.training.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    pred_cfg  = OmegaConf.to_container(cfg.predictor, resolve=True)
    history_frames = pred_cfg["history_frames"]

    # ── Build predictor ───────────────────────────────────────────────────
    predictor = RoboJEPAPredictor(**pred_cfg).to(device)
    print(f"Predictor parameters: {sum(p.numel() for p in predictor.parameters()):,}")

    opt = build_optimizer(predictor, cfg)
    total_steps = cfg.training.max_steps
    scheduler = build_scheduler(opt, cfg, total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.training.get("use_amp", True) and device == "cuda")

    # ── DataLoaders ───────────────────────────────────────────────────────
    from src.data.libero100_dataset import find_libero100_demos, make_libero100_dataloaders
    from src.data.slot_dataset import make_slot_dataloaders

    libero_root = cfg.data.get("libero_root") or None
    demo_files  = find_libero100_demos(libero_root)

    if mode == "offline":
        sc_dir = slot_cache_dir or cfg.data.get("slot_cache_dir")
        if not sc_dir:
            raise ValueError("--slot_cache_dir required for offline mode")
        train_loader, val_loader = make_slot_dataloaders(
            slot_cache_dir=sc_dir,
            demo_files=demo_files,
            history_frames=history_frames,
            pred_frames=pred_cfg["pred_frames"],
            frameskip=cfg.data.frameskip,
            batch_size=cfg.data.batch_size,
            num_workers=cfg.data.num_workers,
            val_fraction=cfg.data.val_fraction,
            seed=cfg.data.seed,
        )

    else:  # online
        enc_cfg = OmegaConf.to_container(cfg.slot_encoder, resolve=True)
        slot_encoder = build_slot_encoder(enc_cfg).to(device)
        ema = EMAEncoder(slot_encoder, decay=cfg.target_encoder.get("ema_decay", 0.996))
        ema.to(device)

        train_loader, val_loader = make_libero100_dataloaders(
            demo_files=demo_files,
            history_frames=history_frames,
            pred_frames=pred_cfg["pred_frames"],
            frameskip=cfg.data.frameskip,
            camera=cfg.data.get("camera", "agentview"),
            image_size=cfg.data.get("image_size", 128),
            batch_size=cfg.data.batch_size,
            num_workers=cfg.data.num_workers,
            val_fraction=cfg.data.val_fraction,
            seed=cfg.data.seed,
            normalize_actions=cfg.data.get("normalize_actions", False),
        )

    # ── W&B (optional) ────────────────────────────────────────────────────
    use_wandb = cfg.wandb.get("enable", False)
    if use_wandb:
        import wandb
        wandb.init(
            project=cfg.wandb.get("project", "robo-jepa"),
            entity=cfg.wandb.get("entity") or None,
            name=cfg.wandb.get("name") or None,
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    # ── Checkpointing ─────────────────────────────────────────────────────
    ckpt_dir = Path(cfg.training.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(step):
        ckpt = {
            "step": step,
            "predictor": predictor.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": scheduler.state_dict(),
        }
        torch.save(ckpt, ckpt_dir / f"ckpt_step{step:07d}.pt")
        print(f"  Saved checkpoint at step {step}")

    # ── Resume ────────────────────────────────────────────────────────────
    start_step = 0
    if resume_from:
        ckpt = torch.load(resume_from, map_location=device)
        predictor.load_state_dict(ckpt["predictor"])
        opt.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        else:
            # Old checkpoint without scheduler state: fast-forward manually
            for _ in range(ckpt["step"]):
                scheduler.step()
        start_step = ckpt["step"]
        print(f"  Resumed from {resume_from} at step {start_step}")

    # ── Training loop ─────────────────────────────────────────────────────
    step = start_step
    log_every  = cfg.training.get("log_every_n_steps", 50)
    val_every  = cfg.training.get("val_every_n_steps", 1000)
    save_every = cfg.training.get("save_every_n_steps", 5000)
    grad_clip  = cfg.training.get("grad_clip", 1.0)
    use_amp    = cfg.training.get("use_amp", True) and device == "cuda"

    t0 = time.time()
    predictor.train()

    while step < total_steps:
        for batch in train_loader:
            if step >= total_steps:
                break

            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp):
                if mode == "offline":
                    info = offline_step(batch, predictor, device, history_frames)
                else:
                    info = online_step(batch, slot_encoder, ema, predictor, device, history_frames)
                    ema.update()

            loss = info["loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(predictor.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            scheduler.step()

            step += 1

            if step % log_every == 0:
                lr = scheduler.get_last_lr()[0]
                elapsed = time.time() - t0
                print(f"step={step:6d}  loss={loss.item():.4f}  "
                      f"future={info['future_loss'].item():.4f}  "
                      f"hist={info['history_loss'].item():.4f}  "
                      f"lr={lr:.2e}  t={elapsed:.0f}s")
                if use_wandb:
                    import wandb
                    wandb.log({"loss": loss.item(), "lr": lr,
                               "future_loss": info["future_loss"].item()}, step=step)

            if step % val_every == 0:
                predictor.eval()
                val_losses = []
                with torch.no_grad():
                    for vbatch in val_loader:
                        with torch.cuda.amp.autocast(enabled=use_amp):
                            if mode == "offline":
                                vi = offline_step(vbatch, predictor, device, history_frames)
                            else:
                                vi = online_step(vbatch, slot_encoder, ema,
                                                 predictor, device, history_frames)
                        val_losses.append(vi["loss"].item())
                        if len(val_losses) >= 50:
                            break
                val_loss = sum(val_losses) / len(val_losses)
                print(f"  [val] step={step}  val_loss={val_loss:.4f}")
                if use_wandb:
                    import wandb
                    wandb.log({"val_loss": val_loss}, step=step)
                predictor.train()

            if step % save_every == 0:
                save_checkpoint(step)

    save_checkpoint(step)
    print(f"Training complete. {step} steps, {time.time()-t0:.0f}s elapsed.")
    if use_wandb:
        import wandb
        wandb.finish()


def main():
    p = argparse.ArgumentParser(description="Train Robo-JEPA on LIBERO-100")
    p.add_argument("--config", default="configs/train/train_cjepa_libero.yaml")
    p.add_argument("--mode", choices=["online", "offline"], default="online")
    p.add_argument("--slot_cache_dir", default=None,
                   help="Path to pre-extracted slot cache (required for offline mode)")
    p.add_argument("--resume", default=None,
                   help="Path to a checkpoint .pt file to resume training from")
    p.add_argument("--dummy", action="store_true",
                   help="Run a dummy forward pass and exit (no data required)")
    args = p.parse_args()

    if args.dummy:
        run_dummy()
        return

    train(args.config, args.mode, args.slot_cache_dir, resume_from=args.resume)


if __name__ == "__main__":
    main()
