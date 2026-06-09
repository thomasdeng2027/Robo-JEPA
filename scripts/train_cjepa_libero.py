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
import csv
import sys
import time
from pathlib import Path
from typing import Optional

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

def encode_slots_fp32(
    batch: dict,
    slot_encoder: nn.Module,
    ema: EMAEncoder,
    device: str,
    history_frames: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Encode slots in fp32 (slot encoder contains GRU; bf16 not supported).

    IMPORTANT: encodes the FULL window in a single forward pass so context and
    target slots share the same slot-to-object assignment (same RandomInit sample,
    same SA convergence path).  Splitting into two separate calls risks different
    slot orderings, making index-wise MSE train on mismatched slot pairs.

    Returns: context_slots (B, T_h, N, D), target_slots (B, T_total, N, D),
             context_actions (B, T_h, A)
    """
    frames  = batch["frames"].to(device)   # (B, T_total, 3, H, W)
    actions = batch["actions"].to(device)  # (B, T_total-1, A)

    # Single recurrent encoding for full window — consistent slot ordering
    all_slots       = slot_encoder(frames)           # (B, T_total, N, D) — fp32
    context_slots   = all_slots[:, :history_frames]  # (B, T_h, N, D)
    target_slots    = all_slots                       # (B, T_total, N, D)
    context_actions = actions[:, :history_frames]     # (B, T_h, A)
    return context_slots, target_slots, context_actions, batch


def normalize_slots(
    slots: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    L2-normalize slots to unit vectors and return per-slot norms for loss weighting.

    VideoSAUR slots have L2 norm ≈ 6.  Passing raw slots to the predictor means
    the model must also learn to reproduce the correct magnitude, making training
    harder.  Normalizing to unit vectors lets the predictor focus purely on
    slot *directions* — which is exactly what cosine-sim eval measures.

    Per-slot norms are a cheap proxy for slot spatial extent: small-area slots
    (mug, tool) tend to have smaller raw norms.  When norm_weighted_loss is
    enabled, the caller inverts these norms to upweight small slots in the loss.

    Args:
        slots: (B, T, N, D) or any shape where the last dim is the slot dimension
    Returns:
        normed:         same shape, each slot vector is unit-length
        mean_norm:      scalar — average norm across all slots (use to rescale at inference)
        per_slot_norms: same shape as slots[..., 0] — L2 norm of each slot before normalisation
    """
    norms = slots.norm(dim=-1, keepdim=True).clamp(min=1e-6)   # (..., 1)
    mean_norm = norms.mean().detach()
    per_slot_norms = norms.squeeze(-1).detach()                  # (...) == slots[..., 0].shape
    return slots / norms, mean_norm, per_slot_norms


def _build_slot_weights(
    per_slot_norms: torch.Tensor,
) -> torch.Tensor:
    """
    Compute inverse-norm slot weights from raw per-slot L2 norms.

    Small-area slots (mug, tool) have smaller VideoSAUR feature norms.
    Taking the inverse and normalising to mean=1 amplifies their gradient
    contribution without changing the overall loss scale.

    Args:
        per_slot_norms: (B, T, N) — raw L2 norms before slot normalisation
    Returns:
        weights: (B, T, N) — per-slot loss weights, normalised to mean=1 per frame
    """
    inv = 1.0 / per_slot_norms.clamp(min=1e-6)          # (B, T, N)
    mean_inv = inv.mean(dim=-1, keepdim=True)            # (B, T, 1)
    return inv / mean_inv.clamp(min=1e-8)               # normalised, mean=1 per frame


def online_step(
    context_slots: torch.Tensor,
    target_slots: torch.Tensor,
    context_actions: torch.Tensor,
    predictor: RoboJEPAPredictor,
    context_proprio: Optional[torch.Tensor] = None,
    future_actions: Optional[torch.Tensor] = None,
    future_proprio: Optional[torch.Tensor] = None,
) -> dict:
    """
    Predictor forward+loss given pre-encoded slots (already on device, fp32).
    Run this inside the autocast context for bf16 mixed precision.
    """
    # NaN guard — degenerate VideoSAUR outputs can destabilise training
    if not context_slots.isfinite().all() or not target_slots.isfinite().all():
        import warnings
        n_bad_ctx = (~context_slots.isfinite()).sum().item()
        n_bad_tgt = (~target_slots.isfinite()).sum().item()
        warnings.warn(
            f"online_step: non-finite slots detected "
            f"(context: {n_bad_ctx} elements, target: {n_bad_tgt} elements). "
            "Skipping batch.",
            RuntimeWarning,
            stacklevel=2,
        )
        zero = torch.tensor(0.0, device=context_slots.device, requires_grad=True)
        return {"loss": zero,
                "future_loss": zero,
                "history_loss": zero,
                "persistence_cosine": torch.tensor(float("nan"))}

    context_slots, _, ctx_norms = normalize_slots(context_slots)
    target_slots,  _, tgt_norms = normalize_slots(target_slots)

    # Build slot weights if the predictor uses norm-weighted loss
    slot_weights = None
    if predictor.norm_weighted_loss:
        slot_weights = _build_slot_weights(tgt_norms)  # (B, T_total, N)

    loss, info = predictor.training_step(
        slots=context_slots,
        target_slots=target_slots,
        actions=context_actions,
        proprio=context_proprio,
        slot_weights=slot_weights,
        future_actions=future_actions,
        future_proprio=future_proprio,
    )

    # In-training cosine sim diagnostic (cheap, no extra forward pass).
    # Measures directional alignment between training targets and context slots
    # (persistence baseline) so we can track whether the predictor is improving
    # beyond simply copying context.
    with torch.no_grad():
        T_h = context_slots.shape[1]
        last_ctx = context_slots[:, -1]                    # (B, N, D) unit-norm
        fut_tgt  = target_slots[:, T_h:].mean(dim=1)      # (B, N, D) averaged future
        # Per-slot cosine sim between persistence and future target
        persistence_sim = (last_ctx * fut_tgt).sum(-1).mean().item()
        info["persistence_cosine"] = torch.tensor(persistence_sim)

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
    proprio = batch["proprio"].to(device) if "proprio" in batch else None  # (B, T_total, P)

    T_pred = predictor.pred_frames
    context_slots   = slots[:, :history_frames]
    target_slots    = slots
    context_actions = actions[:, :history_frames]
    context_proprio = proprio[:, :history_frames] if proprio is not None else None
    # actions has T_total-1 entries (no outgoing action for the last frame).
    # Pad with zeros so future_actions always has exactly T_pred steps.
    if predictor.future_action_conditioning:
        fut_act_raw = actions[:, history_frames:history_frames + T_pred]
        if fut_act_raw.shape[1] < T_pred:
            pad = torch.zeros(fut_act_raw.shape[0], T_pred - fut_act_raw.shape[1],
                              fut_act_raw.shape[2], device=fut_act_raw.device)
            fut_act_raw = torch.cat([fut_act_raw, pad], dim=1)
        future_actions = fut_act_raw
        future_proprio = proprio[:, history_frames:history_frames + T_pred] if proprio is not None else None
    else:
        future_actions = None
        future_proprio = None

    context_slots, _, _ctx_norms = normalize_slots(context_slots)
    target_slots,  _, tgt_norms  = normalize_slots(target_slots)

    slot_weights = None
    if predictor.norm_weighted_loss:
        slot_weights = _build_slot_weights(tgt_norms)

    loss, info = predictor.training_step(
        slots=context_slots,
        target_slots=target_slots,
        actions=context_actions,
        proprio=context_proprio,
        slot_weights=slot_weights,
        future_actions=future_actions,
        future_proprio=future_proprio,
    )
    return {"loss": loss, **info}


# ── Main ──────────────────────────────────────────────────────────────────────

def build_optimizer(model: nn.Module, cfg) -> torch.optim.Optimizer:
    opt_cfg = cfg.optimizer
    name    = opt_cfg.get("name", "AdamW")
    lr      = float(opt_cfg.lr)
    wd      = float(opt_cfg.get("weight_decay", 1e-4))
    betas   = tuple(opt_cfg.get("betas", [0.9, 0.95]))
    ae_mult = float(opt_cfg.get("action_encoder_lr_mult", 1.0))

    if ae_mult != 1.0:
        # Separate param group with higher LR for action_encoder (and inverse_model if present)
        action_params, other_params = [], []
        for n, p in model.named_parameters():
            if n.startswith("action_encoder") or n.startswith("inverse_model"):
                action_params.append(p)
            else:
                other_params.append(p)
        param_groups = [
            {"params": other_params,  "lr": lr},
            {"params": action_params, "lr": lr * ae_mult, "name": "action_encoder"},
        ]
    else:
        param_groups = model.parameters()

    if name == "AdamW":
        return torch.optim.AdamW(param_groups, lr=lr, weight_decay=wd, betas=betas)
    elif name == "Adam":
        return torch.optim.Adam(param_groups, lr=lr, betas=betas)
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


def train(cfg_path: str, mode: str, slot_cache_dir: str | None, resume_from: str | None = None,
          cfg_override=None):
    cfg = cfg_override if cfg_override is not None else OmegaConf.load(cfg_path)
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
    # Use bfloat16 for AMP — same exponent range as fp32 (no overflow), no GradScaler needed.
    amp_dtype = torch.bfloat16
    scaler = torch.cuda.amp.GradScaler(enabled=False)  # bf16 doesn't need loss scaling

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

    # ── Checkpointing & loss log ──────────────────────────────────────────
    ckpt_dir = Path(cfg.training.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log_csv = ckpt_dir / "loss_log.csv"
    _csv_file = open(log_csv, "a", newline="")
    _csv_writer = csv.writer(_csv_file)
    if log_csv.stat().st_size == 0:
        _csv_writer.writerow(["step", "train_loss", "future_loss", "hist_loss", "val_loss", "lr", "persistence_cosine"])

    def _log_row(step, train_loss=None, future_loss=None, hist_loss=None, val_loss=None, lr=None, persistence_cosine=None):
        _csv_writer.writerow([step, train_loss, future_loss, hist_loss, val_loss, lr, persistence_cosine])
        _csv_file.flush()

    def _plot_loss():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        steps, train_losses, val_steps, val_losses = [], [], [], []
        with open(log_csv) as f:
            for row in csv.DictReader(f):
                s = int(row["step"])
                if row["train_loss"]:
                    steps.append(s)
                    train_losses.append(float(row["train_loss"]))
                if row["val_loss"]:
                    val_steps.append(s)
                    val_losses.append(float(row["val_loss"]))
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(steps, train_losses, alpha=0.6, linewidth=0.8, label="train")
        if val_losses:
            ax.plot(val_steps, val_losses, "o-", linewidth=1.5, markersize=4, label="val")
        ax.set_xlabel("step")
        ax.set_ylabel("MSE loss")
        ax.set_title("C-JEPA training loss")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(ckpt_dir / "loss_curve.png", dpi=120)
        plt.close(fig)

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
    _autocast_dtype = torch.bfloat16 if use_amp else torch.float32

    t0 = time.time()
    predictor.train()

    while step < total_steps:
        for batch in train_loader:
            if step >= total_steps:
                break

            opt.zero_grad()
            # Slot encoding always in fp32 (GRU doesn't support bf16)
            if mode == "online":
                with torch.no_grad():
                    ctx_slots, tgt_slots, ctx_actions, batch = encode_slots_fp32(
                        batch, slot_encoder, ema, device, history_frames
                    )
                    ctx_proprio = (batch["proprio"][:, :history_frames].to(device)
                                   if "proprio" in batch else None)
                    T_pred = pred_cfg["pred_frames"]
                    if predictor.future_action_conditioning and "actions" in batch:
                        _fa = batch["actions"][:, history_frames:history_frames + T_pred].to(device)
                        if _fa.shape[1] < T_pred:
                            _pad = torch.zeros(_fa.shape[0], T_pred - _fa.shape[1],
                                               _fa.shape[2], device=_fa.device)
                            _fa = torch.cat([_fa, _pad], dim=1)
                        fut_actions = _fa
                        fut_proprio = (batch["proprio"][:, history_frames:history_frames + T_pred].to(device)
                                       if "proprio" in batch else None)
                    else:
                        fut_actions = None
                        fut_proprio = None
                ema.update()
            # Predictor forward in bf16
            with torch.cuda.amp.autocast(enabled=use_amp, dtype=_autocast_dtype):
                if mode == "offline":
                    info = offline_step(batch, predictor, device, history_frames)
                else:
                    info = online_step(ctx_slots, tgt_slots, ctx_actions, predictor,
                                       context_proprio=ctx_proprio,
                                       future_actions=fut_actions,
                                       future_proprio=fut_proprio)

            loss = info["loss"]
            if not torch.isfinite(loss):
                print(f"WARNING: non-finite loss ({loss.item()}) at step {step}, skipping batch")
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
                lr = scheduler.get_last_lr()[0]
                elapsed = time.time() - t0
                persist_cos = info.get("persistence_cosine", float("nan"))
                persist_cos = persist_cos.item() if hasattr(persist_cos, "item") else persist_cos
                print(f"step={step:6d}  loss={loss.item():.4f}  "
                      f"future={info['future_loss'].item():.4f}  "
                      f"hist={info['history_loss'].item():.4f}  "
                      f"persist_cos={persist_cos:.3f}  "
                      f"lr={lr:.2e}  t={elapsed:.0f}s")
                _log_row(step, train_loss=loss.item(),
                         future_loss=info["future_loss"].item(),
                         hist_loss=info["history_loss"].item(), lr=lr,
                         persistence_cosine=persist_cos)
                if use_wandb:
                    import wandb
                    wandb.log({"loss": loss.item(), "lr": lr,
                               "future_loss": info["future_loss"].item()}, step=step)

            if step % val_every == 0:
                predictor.eval()
                val_losses = []
                with torch.no_grad():
                    for vbatch in val_loader:
                        if mode == "online":
                            vctx, vtgt, vact, vbatch = encode_slots_fp32(
                                vbatch, slot_encoder, ema, device, history_frames
                            )
                            vproprio = (vbatch["proprio"][:, :history_frames].to(device)
                                       if "proprio" in vbatch else None)
                        with torch.cuda.amp.autocast(enabled=use_amp, dtype=_autocast_dtype):
                            if mode == "offline":
                                vi = offline_step(vbatch, predictor, device, history_frames)
                            else:
                                vi = online_step(vctx, vtgt, vact, predictor,
                                                 context_proprio=vproprio)
                        val_losses.append(vi["loss"].item())
                        if len(val_losses) >= 50:
                            break
                val_loss = sum(val_losses) / len(val_losses)
                print(f"  [val] step={step}  val_loss={val_loss:.4f}")
                _log_row(step, val_loss=val_loss)
                _plot_loss()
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
    p.add_argument("--checkpoint_dir", default=None,
                   help="Override training.checkpoint_dir from config")
    p.add_argument("--dummy", action="store_true",
                   help="Run a dummy forward pass and exit (no data required)")
    args = p.parse_args()

    if args.dummy:
        run_dummy()
        return

    cfg = OmegaConf.load(args.config)
    if args.checkpoint_dir:
        cfg.training.checkpoint_dir = args.checkpoint_dir

    train(args.config, args.mode, args.slot_cache_dir, resume_from=args.resume,
          cfg_override=cfg)


if __name__ == "__main__":
    main()
