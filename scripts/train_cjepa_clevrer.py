#!/usr/bin/env python3
"""
train_cjepa_clevrer.py — Train the C-JEPA predictor on CLEVRER.

Two modes (matching train_cjepa_libero.py pattern):
  online  — VideoSAUR slot encoder runs during training on raw frames (no pre-extraction needed)
  offline — loads pre-extracted slots from a pkl file (faster)

Key design choices matching the reference cjepa config:
  - condition_on_actions: false  (CLEVRER is physics-only, no robot)
  - loss_type: mse               (slots are consistent across frames, no hungarian needed)
  - No slot normalization        (reference trains on raw VideoSAUR slot magnitudes)
  - batch_size=256, lr=5e-4, AdamW, cosine warmup schedule

Usage:
    # Online mode (VideoSAUR runs each step — no pre-extraction needed)
    python scripts/train_cjepa_clevrer.py \\
        --config configs/train/train_cjepa_clevrer.yaml \\
        --mode online

    # Offline mode (pre-extracted slots pkl)
    python scripts/train_cjepa_clevrer.py \\
        --config configs/train/train_cjepa_clevrer.yaml \\
        --mode offline \\
        --slots data/clevrer_slots.pkl

    # Resume
    python scripts/train_cjepa_clevrer.py \\
        --config configs/train/train_cjepa_clevrer.yaml \\
        --mode online \\
        --resume checkpoints/cjepa_clevrer/ckpt_step0050000.pt
"""

from __future__ import annotations

import argparse
import csv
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


# ── Offline dataset (pre-extracted slots pkl) ─────────────────────────────────

class ClevrerSlotDataset(torch.utils.data.Dataset):
    """
    Dataset of pre-extracted VideoSAUR slot trajectories for CLEVRER.
    Expects data dict: {video_fn: ndarray(T, N, D)}
    Returns clips of shape (history_frames + pred_frames, N, D).
    """

    def __init__(self, data: dict, history_frames: int, pred_frames: int, frameskip: int = 1):
        self.data           = data
        self.history_frames = history_frames
        self.pred_frames    = pred_frames
        self.frameskip      = frameskip
        self.num_steps      = history_frames + pred_frames
        self.clip_len       = frameskip * self.num_steps

        self.samples: list[tuple[str, int]] = []
        for video_key, slots in data.items():
            num_frames = slots.shape[0]
            for start in range(max(0, num_frames - self.clip_len + 1)):
                self.samples.append((video_key, start))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        video_key, start = self.samples[idx]
        slots = self.data[video_key]
        clip  = slots[start : start + self.clip_len : self.frameskip]  # (num_steps, N, D)
        if not isinstance(clip, torch.Tensor):
            clip = torch.tensor(clip, dtype=torch.float32)
        return {"embed": clip.float()}


def make_offline_dataloaders(
    slots_pkl:      str,
    history_frames: int,
    pred_frames:    int,
    frameskip:      int,
    batch_size:     int,
    num_workers:    int,
    val_fraction:   float = 0.05,
    seed:           int   = 42,
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    import pickle
    print(f"Loading slots from {slots_pkl} …")
    with open(slots_pkl, "rb") as f:
        data = pickle.load(f)

    if "train" in data and "val" in data:
        train_data, val_data = data["train"], data["val"]
    else:
        import random
        keys  = sorted(data.keys())
        rng   = random.Random(seed)
        rng.shuffle(keys)
        n_val      = max(1, int(len(keys) * val_fraction))
        val_keys   = set(keys[:n_val])
        train_data = {k: data[k] for k in keys if k not in val_keys}
        val_data   = {k: data[k] for k in val_keys}

    print(f"  Train videos: {len(train_data)},  Val videos: {len(val_data)}")
    train_ds = ClevrerSlotDataset(train_data, history_frames, pred_frames, frameskip)
    val_ds   = ClevrerSlotDataset(val_data,   history_frames, pred_frames, frameskip)
    print(f"  Train samples: {len(train_ds)},  Val samples: {len(val_ds)}")

    g = torch.Generator().manual_seed(seed)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True, generator=g,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True, drop_last=False,
    )
    return train_loader, val_loader


# ── Online mode (VideoSAUR runs during training) ──────────────────────────────

def make_online_dataloaders(cfg, history_frames: int, pred_frames: int):
    """Build dataloaders that return raw CLEVRER frames (for online slot encoding)."""
    from src.data.clevrer_dataset import make_clevrer_dataloaders

    clevrer_root = cfg.data.get("clevrer_root", "data/clevrer")
    frames_root  = cfg.data.get("frames_dir",   "data/clevrer_frames")
    image_size   = cfg.data.get("image_size",   196)

    # clip_len for the dataloader: we need history + pred frames (after frameskip)
    # CLEVRERClipDataset uses frame_stride internally, so pass total steps
    clip_len     = history_frames + pred_frames
    frame_stride = cfg.data.get("frameskip", 5)

    train_loader, val_loader = make_clevrer_dataloaders(
        clevrer_root = clevrer_root,
        clip_len     = clip_len,
        frame_stride = frame_stride,
        image_size   = image_size,
        batch_size   = cfg.data.batch_size,
        num_workers  = cfg.data.num_workers,
        seed         = cfg.data.get("seed", 42),
        h_flip_prob  = 0.0,
        frames_root  = frames_root if Path(frames_root).exists() else None,
    )
    return train_loader, val_loader


# ── Training steps ────────────────────────────────────────────────────────────

@torch.no_grad()
def encode_frames(slot_encoder: nn.Module, frames: torch.Tensor, device: str) -> torch.Tensor:
    """
    frames: (B, T, 3, H, W)  →  slots: (B, T, N, D)
    Slot encoder always runs in fp32 (GRU doesn't support bf16).
    """
    return slot_encoder(frames.to(device))


def online_step(
    batch:          dict,
    slot_encoder:   nn.Module,
    predictor:      RoboJEPAPredictor,
    device:         str,
    history_frames: int,
) -> dict:
    """Training step from raw frames — encode then predict."""
    frames = batch["frames"].to(device)          # (B, T, 3, H, W)
    slots  = encode_frames(slot_encoder, frames, device)  # (B, T, N, D)

    context = slots[:, :history_frames]           # (B, T_h, N, D)
    target  = slots                               # (B, T_total, N, D)

    loss, info = predictor.training_step(slots=context, target_slots=target, actions=None)
    return {"loss": loss, **info}


def offline_step(
    batch:          dict,
    predictor:      RoboJEPAPredictor,
    device:         str,
    history_frames: int,
) -> dict:
    """Training step from pre-extracted slots."""
    embed   = batch["embed"].to(device)           # (B, T_total, N, D)
    context = embed[:, :history_frames]
    loss, info = predictor.training_step(slots=context, target_slots=embed, actions=None)
    return {"loss": loss, **info}


# ── Optimizer / scheduler ─────────────────────────────────────────────────────

def build_optimizer(model: nn.Module, cfg) -> torch.optim.Optimizer:
    oc    = cfg.optimizer
    name  = oc.get("name", "AdamW")
    lr    = float(oc.lr)
    wd    = float(oc.get("weight_decay", 0.0))
    betas = tuple(oc.get("betas", [0.9, 0.999]))
    if name == "AdamW":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=betas)
    elif name == "Adam":
        return torch.optim.Adam(model.parameters(), lr=lr, betas=betas)
    raise ValueError(f"Unknown optimizer: {name}")


def build_scheduler(opt, cfg, total_steps: int):
    warmup = int(cfg.scheduler.get("warmup_steps", 2000))

    def _warmup_cosine(step: int) -> float:
        import math
        if step < warmup:
            return step / max(warmup, 1)
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, _warmup_cosine)


# ── Main ──────────────────────────────────────────────────────────────────────

def train(cfg_path: str, mode: str, slots_pkl: str | None = None,
          resume_from: str | None = None, cfg_override=None):
    cfg    = cfg_override if cfg_override is not None else OmegaConf.load(cfg_path)
    device = cfg.training.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}  Mode: {mode}")

    pred_cfg       = OmegaConf.to_container(cfg.predictor, resolve=True)
    history_frames = pred_cfg["history_frames"]

    # ── Build predictor ───────────────────────────────────────────────────
    predictor = RoboJEPAPredictor(**pred_cfg).to(device)
    print(f"Predictor parameters: {sum(p.numel() for p in predictor.parameters()):,}")

    opt         = build_optimizer(predictor, cfg)
    total_steps = cfg.training.max_steps
    scheduler   = build_scheduler(opt, cfg, total_steps)
    scaler      = torch.amp.GradScaler("cuda", enabled=False)

    # ── Slot encoder (online mode only) ───────────────────────────────────
    slot_encoder = None
    if mode == "online":
        enc_cfg      = OmegaConf.to_container(cfg.slot_encoder, resolve=True)
        slot_encoder = build_slot_encoder(enc_cfg).to(device)
        slot_encoder.eval()

    # ── DataLoaders ───────────────────────────────────────────────────────
    if mode == "offline":
        pkl_path = slots_pkl or cfg.data.get("slot_cache_dir", "data/clevrer_slots.pkl")
        train_loader, val_loader = make_offline_dataloaders(
            slots_pkl      = pkl_path,
            history_frames = history_frames,
            pred_frames    = pred_cfg["pred_frames"],
            frameskip      = cfg.data.frameskip,
            batch_size     = cfg.data.batch_size,
            num_workers    = cfg.data.num_workers,
            val_fraction   = cfg.data.get("val_fraction", 0.05),
            seed           = cfg.data.get("seed", 42),
        )
    else:  # online
        train_loader, val_loader = make_online_dataloaders(cfg, history_frames, pred_cfg["pred_frames"])

    # ── W&B ───────────────────────────────────────────────────────────────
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
    ckpt_dir  = Path(cfg.training.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log_csv   = ckpt_dir / "loss_log.csv"
    _csv_file = open(log_csv, "a", newline="")
    _csv_w    = csv.writer(_csv_file)
    if log_csv.stat().st_size == 0:
        _csv_w.writerow(["step", "train_loss", "future_loss", "hist_loss", "val_loss", "lr"])

    def _log_row(**kwargs):
        row = {k: None for k in ["step", "train_loss", "future_loss", "hist_loss", "val_loss", "lr"]}
        row.update(kwargs)
        _csv_w.writerow([row[k] for k in ["step", "train_loss", "future_loss", "hist_loss", "val_loss", "lr"]])
        _csv_file.flush()

    def _plot_loss():
        try:
            import matplotlib; matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            steps, train_l, val_steps, val_l = [], [], [], []
            with open(log_csv) as f:
                for row in csv.DictReader(f):
                    s = int(row["step"])
                    if row["train_loss"]: steps.append(s); train_l.append(float(row["train_loss"]))
                    if row["val_loss"]:   val_steps.append(s); val_l.append(float(row["val_loss"]))
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(steps, train_l, alpha=0.6, linewidth=0.8, label="train")
            if val_l: ax.plot(val_steps, val_l, "o-", linewidth=1.5, markersize=4, label="val")
            ax.set_xlabel("step"); ax.set_ylabel("MSE loss")
            ax.set_title("C-JEPA CLEVRER"); ax.legend(); ax.grid(True, alpha=0.3)
            fig.tight_layout(); fig.savefig(ckpt_dir / "loss_curve.png", dpi=120); plt.close(fig)
        except Exception:
            pass

    def save_checkpoint(step: int):
        torch.save({
            "step": step, "predictor": predictor.state_dict(),
            "optimizer": opt.state_dict(), "scheduler": scheduler.state_dict(),
        }, ckpt_dir / f"ckpt_step{step:07d}.pt")
        print(f"  Saved checkpoint at step {step}")

    # ── Resume ────────────────────────────────────────────────────────────
    start_step = 0
    if resume_from:
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        predictor.load_state_dict(ckpt["predictor"])
        opt.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        else:
            for _ in range(ckpt["step"]): scheduler.step()
        start_step = ckpt["step"]
        print(f"  Resumed from {resume_from} at step {start_step}")

    # ── Training loop ─────────────────────────────────────────────────────
    step       = start_step
    log_every  = cfg.training.get("log_every_n_steps", 50)
    val_every  = cfg.training.get("val_every_n_steps", 1000)
    save_every = cfg.training.get("save_every_n_steps", 5000)
    grad_clip  = cfg.training.get("grad_clip", 1.0)
    use_amp    = cfg.training.get("use_amp", True) and device == "cuda"
    amp_dtype  = torch.bfloat16 if use_amp else torch.float32

    t0 = time.time()
    predictor.train()

    while step < total_steps:
        for batch in train_loader:
            if step >= total_steps:
                break

            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                if mode == "online":
                    info = online_step(batch, slot_encoder, predictor, device, history_frames)
                else:
                    info = offline_step(batch, predictor, device, history_frames)

            loss = info["loss"]
            if not torch.isfinite(loss):
                print(f"WARNING: non-finite loss at step {step}, skipping")
                opt.zero_grad(); step += 1; continue

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(predictor.parameters(), grad_clip)
            scaler.step(opt); scaler.update(); scheduler.step()
            step += 1

            if step % log_every == 0:
                lr = scheduler.get_last_lr()[0]
                print(f"step={step:6d}  loss={loss.item():.4f}  "
                      f"future={info['future_loss'].item():.4f}  "
                      f"hist={info['history_loss'].item():.4f}  "
                      f"lr={lr:.2e}  t={time.time()-t0:.0f}s")
                _log_row(step=step, train_loss=loss.item(),
                         future_loss=info["future_loss"].item(),
                         hist_loss=info["history_loss"].item(), lr=lr)
                if use_wandb:
                    import wandb
                    wandb.log({"loss": loss.item(), "lr": lr,
                               "future_loss": info["future_loss"].item()}, step=step)

            if step % val_every == 0:
                predictor.eval()
                val_losses = []
                with torch.no_grad():
                    for vbatch in val_loader:
                        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                            if mode == "online":
                                vi = online_step(vbatch, slot_encoder, predictor, device, history_frames)
                            else:
                                vi = offline_step(vbatch, predictor, device, history_frames)
                        val_losses.append(vi["loss"].item())
                        if len(val_losses) >= 50: break
                val_loss = sum(val_losses) / len(val_losses)
                print(f"  [val] step={step}  val_loss={val_loss:.4f}")
                _log_row(step=step, val_loss=val_loss)
                _plot_loss()
                if use_wandb:
                    import wandb; wandb.log({"val_loss": val_loss}, step=step)
                predictor.train()

            if step % save_every == 0:
                save_checkpoint(step)

    save_checkpoint(step)
    print(f"Training complete. {step} steps, {time.time()-t0:.0f}s elapsed.")
    if use_wandb:
        import wandb; wandb.finish()


def main():
    p = argparse.ArgumentParser(description="Train C-JEPA predictor on CLEVRER")
    p.add_argument("--config", default="configs/train/train_cjepa_clevrer.yaml")
    p.add_argument("--mode",   choices=["online", "offline"], default="online")
    p.add_argument("--slots",  default=None,
                   help="Pre-extracted slots pkl path (offline mode only)")
    p.add_argument("--resume", default=None)
    p.add_argument("--checkpoint_dir", default=None)
    args = p.parse_args()

    cfg = OmegaConf.load(args.config)
    if args.checkpoint_dir:
        cfg.training.checkpoint_dir = args.checkpoint_dir

    train(args.config, args.mode, args.slots, resume_from=args.resume, cfg_override=cfg)


if __name__ == "__main__":
    main()
