#!/usr/bin/env python3
"""
train_cjepa_pusht.py — Train C-JEPA on Push-T using pre-extracted VideoSAUR slots.

Usage:
    # First extract slots (if not done yet):
    python scripts/extract_pusht_slots.py \\
        --pusht_root  data/pusht \\
        --checkpoint  checkpoints/videosaur_pusht/step_0075000.pt \\
        --config      configs/train/videosaur_pusht.yaml \\
        --output      data/pusht_slots

    # Then train:
    python scripts/train_cjepa_pusht.py \\
        --config configs/train/train_cjepa_pusht.yaml \\
        --slot_dir data/pusht_slots

    # Resume:
    python scripts/train_cjepa_pusht.py \\
        --config configs/train/train_cjepa_pusht.yaml \\
        --slot_dir data/pusht_slots \\
        --resume checkpoints/cjepa_pusht/ckpt_step0050000.pt
"""

from __future__ import annotations

import argparse
import copy
import csv
import pickle
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

repo_root = Path(__file__).parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.models.cjepa_predictor_adapter import RoboJEPAPredictor


# ── Push-T Slot Dataset ───────────────────────────────────────────────────────

class PushtSlotDataset(Dataset):
    """
    Dataset over pre-extracted Push-T slot sequences.

    Reads the pkl files produced by extract_pusht_slots.py:
        slot_dir/slots.pkl                     {'train'/'val': {'N_pixels.mp4': (T,N,D)}}
        slot_dir/pusht_expert_action_meta.pkl  {'train'/'val': {'N_pixels.mp4': (T,2)}}
        slot_dir/pusht_expert_proprio_meta.pkl {'train'/'val': {'N_pixels.mp4': (T,4)}}

    Each sample:
        slots:   (clip_len, N, D)             float32   (clip_len = history + pred)
        actions: (clip_len-1, frameskip*2)    float32   consecutive raw actions stacked
        proprio: (clip_len, 4)                float32
    """

    def __init__(
        self,
        slot_dir:       str | Path,
        split:          str,           # 'train' or 'val'
        history_frames: int  = 5,
        pred_frames:    int  = 3,
        frameskip:      int  = 3,
        normalize_actions: bool = True,
    ):
        slot_dir   = Path(slot_dir)
        self.clip_len  = history_frames + pred_frames
        self.frameskip = frameskip

        def _load(name):
            p = slot_dir / name
            if not p.exists():
                raise FileNotFoundError(f"Missing: {p}")
            with open(p, "rb") as f:
                return pickle.load(f)

        slots_all  = _load("slots.pkl").get(split, {})
        action_all = _load("pusht_expert_action_meta.pkl").get(split, {})
        proprio_all = {}
        try:
            proprio_all = _load("pusht_expert_proprio_meta.pkl").get(split, {})
        except FileNotFoundError:
            pass

        if not slots_all:
            raise FileNotFoundError(
                f"No slot data found for split '{split}' in {slot_dir}/slots.pkl"
            )

        # Build per-episode arrays and clip index
        self._slots:   dict[str, np.ndarray] = {}
        self._actions: dict[str, np.ndarray] = {}
        self._proprios: dict[str, np.ndarray] = {}
        self._index: list[tuple[str, int]] = []  # (key, start_frame)

        for key, slots in slots_all.items():
            if key not in action_all:
                continue
            T = slots.shape[0]
            raw_actions = action_all[key]    # (T, 2)
            raw_proprio = proprio_all.get(key)

            # Minimum frames needed: clip_len steps × frameskip frames + 1 extra for
            # the action at the last context step (we need frameskip raw actions after it)
            min_frames = (self.clip_len - 1) * frameskip + frameskip
            if T < min_frames:
                continue

            self._slots[key]   = slots
            self._actions[key] = raw_actions
            if raw_proprio is not None:
                self._proprios[key] = raw_proprio

            # Valid start frames (in raw frame units)
            max_start = T - min_frames
            for s in range(0, max_start + 1, frameskip):
                self._index.append((key, s))

        if not self._index:
            raise ValueError(
                f"No valid clips found for split '{split}' in {slot_dir}. "
                f"Check that videos are long enough (need >= {min_frames} frames)."
            )

        # Action normalization stats (computed over all raw actions in this split)
        self._action_mean: Optional[torch.Tensor] = None
        self._action_std:  Optional[torch.Tensor] = None
        if normalize_actions and self._actions:
            all_acts = np.concatenate(list(self._actions.values()), axis=0)
            self._action_mean = torch.from_numpy(all_acts.mean(0)).float()
            self._action_std  = torch.from_numpy(all_acts.std(0).clip(1e-6)).float()

        print(f"[PushtSlotDataset/{split}] {len(self._slots)} episodes, "
              f"{len(self._index)} clips  "
              f"(clip={self.clip_len} steps × frameskip={frameskip})")

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict:
        key, start = self._index[idx]
        fs = self.frameskip

        # Frame indices for each slot step
        frame_ids = [start + i * fs for i in range(self.clip_len)]

        slots = torch.from_numpy(
            self._slots[key][frame_ids].astype(np.float32)
        )  # (clip_len, N, D)

        # Actions: for step i→i+1, stack raw actions [frame_ids[i], frame_ids[i]+fs)
        raw_act = self._actions[key]   # (T, 2)
        act_chunks = []
        for i in range(self.clip_len - 1):
            f0 = frame_ids[i]
            chunk = raw_act[f0:f0 + fs].flatten().astype(np.float32)  # (fs*2,)
            act_chunks.append(chunk)
        actions = torch.from_numpy(np.stack(act_chunks))  # (clip_len-1, fs*2)

        if self._action_mean is not None:
            # Normalize each raw 2-dim action, then reshape back
            # mean/std are per raw-action-dim (shape: (2,))
            mean = self._action_mean   # (2,)
            std  = self._action_std    # (2,)
            # actions: (clip_len-1, fs*2) → reshape to (clip_len-1, fs, 2), normalize, flatten
            actions = actions.view(self.clip_len - 1, fs, 2)
            actions = (actions - mean) / std
            actions = actions.view(self.clip_len - 1, fs * 2)

        sample = {"slots": slots, "actions": actions, "key": key}

        if key in self._proprios:
            proprio = self._proprios[key][frame_ids].astype(np.float32)
            sample["proprio"] = torch.from_numpy(proprio)  # (clip_len, 4)

        return sample


# ── Utilities shared with train_cjepa_libero ──────────────────────────────────

def normalize_slots(slots: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    norms = slots.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    mean_norm = norms.mean().detach()
    return slots / norms, mean_norm


def offline_step(batch: dict, predictor: RoboJEPAPredictor, device: str,
                 history_frames: int) -> dict:
    slots   = batch["slots"].to(device)    # (B, T_total, N, D)
    actions = batch["actions"].to(device)  # (B, T_total-1, action_dim)
    proprio = batch["proprio"].to(device) if "proprio" in batch else None

    context_slots   = slots[:, :history_frames]
    target_slots    = slots
    context_actions = actions[:, :history_frames]
    context_proprio = proprio[:, :history_frames] if proprio is not None else None

    context_slots, _ = normalize_slots(context_slots)
    target_slots, _  = normalize_slots(target_slots)

    loss, info = predictor.training_step(
        slots=context_slots,
        target_slots=target_slots,
        actions=context_actions,
        proprio=context_proprio,
    )
    return {"loss": loss, **info}


def build_optimizer(model: nn.Module, cfg) -> torch.optim.Optimizer:
    opt_cfg = cfg.optimizer
    name  = opt_cfg.get("name", "AdamW")
    lr    = float(opt_cfg.lr)
    wd    = float(opt_cfg.get("weight_decay", 0.0))
    betas = tuple(opt_cfg.get("betas", [0.9, 0.999]))
    if name in ("AdamW",):
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=betas)
    return torch.optim.Adam(model.parameters(), lr=lr, betas=betas)


def build_scheduler(opt, cfg, total_steps: int):
    sch_cfg  = cfg.scheduler
    warmup   = int(sch_cfg.get("warmup_steps", 2000))

    def warmup_cosine(step):
        if step < warmup:
            return step / max(warmup, 1)
        import math
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine)


# ── Main ──────────────────────────────────────────────────────────────────────

def train(cfg_path: str, slot_dir: str, resume_from: Optional[str] = None):
    cfg    = OmegaConf.load(cfg_path)
    device = cfg.training.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    pred_cfg       = OmegaConf.to_container(cfg.predictor, resolve=True)
    history_frames = pred_cfg["history_frames"]
    frameskip      = cfg.data.get("frameskip", 3)

    # ── Predictor ─────────────────────────────────────────────────────────
    predictor = RoboJEPAPredictor(**pred_cfg).to(device)
    print(f"Predictor parameters: {sum(p.numel() for p in predictor.parameters()):,}")

    opt       = build_optimizer(predictor, cfg)
    total_steps = cfg.training.max_steps
    scheduler = build_scheduler(opt, cfg, total_steps)
    scaler    = torch.cuda.amp.GradScaler(enabled=False)  # bf16 doesn't need scaling
    amp_dtype = torch.bfloat16

    # ── DataLoaders ───────────────────────────────────────────────────────
    train_ds = PushtSlotDataset(
        slot_dir       = slot_dir,
        split          = "train",
        history_frames = history_frames,
        pred_frames    = pred_cfg["pred_frames"],
        frameskip      = frameskip,
        normalize_actions = True,
    )
    val_ds = PushtSlotDataset(
        slot_dir       = slot_dir,
        split          = "val",
        history_frames = history_frames,
        pred_frames    = pred_cfg["pred_frames"],
        frameskip      = frameskip,
        normalize_actions = True,
    )
    kw = dict(
        batch_size      = cfg.data.batch_size,
        num_workers     = cfg.data.get("num_workers", 4),
        pin_memory      = True,
        persistent_workers = cfg.data.get("num_workers", 4) > 0,
    )
    train_loader = DataLoader(train_ds, shuffle=True,  **kw)
    val_loader   = DataLoader(val_ds,   shuffle=False, **kw)

    # ── W&B ───────────────────────────────────────────────────────────────
    use_wandb = cfg.wandb.get("enable", False)
    if use_wandb:
        import wandb
        wandb.init(
            project = cfg.wandb.get("project", "robo-jepa"),
            entity  = cfg.wandb.get("entity") or None,
            name    = cfg.wandb.get("name") or None,
            config  = OmegaConf.to_container(cfg, resolve=True),
        )

    # ── Checkpointing ─────────────────────────────────────────────────────
    ckpt_dir = Path(cfg.training.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_csv  = ckpt_dir / "loss_log.csv"
    _csv_f   = open(log_csv, "a", newline="")
    _csv_w   = csv.writer(_csv_f)
    if log_csv.stat().st_size == 0:
        _csv_w.writerow(["step", "train_loss", "future_loss", "hist_loss", "val_loss", "lr"])

    def _log(step, train_loss=None, future_loss=None, hist_loss=None, val_loss=None, lr=None):
        _csv_w.writerow([step, train_loss, future_loss, hist_loss, val_loss, lr])
        _csv_f.flush()

    def _save(step):
        ckpt = {
            "step":      step,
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
            for _ in range(ckpt["step"]):
                scheduler.step()
        start_step = ckpt["step"]
        print(f"  Resumed from {resume_from} at step {start_step}")

    # ── Training loop ─────────────────────────────────────────────────────
    log_every  = cfg.training.get("log_every_n_steps", 50)
    val_every  = cfg.training.get("val_every_n_steps", 1000)
    save_every = cfg.training.get("save_every_n_steps", 5000)
    grad_clip  = cfg.training.get("grad_clip", 1.0)
    use_amp    = cfg.training.get("use_amp", True) and device == "cuda"

    step = start_step
    t0   = time.time()
    predictor.train()

    while step < total_steps:
        for batch in train_loader:
            if step >= total_steps:
                break

            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
                info = offline_step(batch, predictor, device, history_frames)

            loss = info["loss"]
            if not torch.isfinite(loss):
                print(f"WARNING: non-finite loss ({loss.item()}) at step {step}, skipping")
                opt.zero_grad()
                step += 1
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(predictor.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            scheduler.step()
            step += 1

            if step % log_every == 0:
                lr      = scheduler.get_last_lr()[0]
                elapsed = time.time() - t0
                print(f"step={step:6d}  loss={loss.item():.4f}  "
                      f"future={info['future_loss'].item():.4f}  "
                      f"hist={info['history_loss'].item():.4f}  "
                      f"lr={lr:.2e}  t={elapsed:.0f}s")
                _log(step, train_loss=loss.item(),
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
                    for vb in val_loader:
                        with torch.cuda.amp.autocast(enabled=use_amp, dtype=amp_dtype):
                            vi = offline_step(vb, predictor, device, history_frames)
                        val_losses.append(vi["loss"].item())
                        if len(val_losses) >= 50:
                            break
                vl = sum(val_losses) / len(val_losses)
                print(f"  [val] step={step}  val_loss={vl:.4f}")
                _log(step, val_loss=vl)
                if use_wandb:
                    import wandb
                    wandb.log({"val_loss": vl}, step=step)
                predictor.train()

            if step % save_every == 0:
                _save(step)

    _save(step)
    print(f"Training complete. {step} steps, {time.time()-t0:.0f}s elapsed.")
    if use_wandb:
        import wandb
        wandb.finish()


def main():
    p = argparse.ArgumentParser(description="Train C-JEPA on Push-T")
    p.add_argument("--config",    default="configs/train/train_cjepa_pusht.yaml")
    p.add_argument("--slot_dir",  required=True,
                   help="Directory containing slots.pkl and meta pkl files "
                        "(output of extract_pusht_slots.py)")
    p.add_argument("--resume",    default=None,
                   help="Path to a checkpoint .pt file to resume from")
    args = p.parse_args()
    train(args.config, args.slot_dir, resume_from=args.resume)


if __name__ == "__main__":
    main()
