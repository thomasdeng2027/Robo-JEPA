#!/usr/bin/env python3
"""
eval_mpc_sim_libero.py — Simulator-based MPC eval using CEM + C-JEPA world model.

Runs receding-horizon model predictive control in the actual LIBERO simulator
and reports binary task success rates, matching the evaluation methodology
from the C-JEPA paper (Sec 5.2, Push-T planning).

Pipeline per episode:
  1. Reset LIBERO env to a specific init state
  2. Replay first T_h demo actions to warm up the slot encoder context window
  3. Encode the final demo frame as the goal (slot representation)
  4. Receding-horizon MPC loop (until success or max_steps):
       a. CEM optimizes H-step action sequence using the C-JEPA world model
       b. Execute first exec_steps actions in simulator
       c. Encode new frames online, slide the slot context window
       d. Check env.check_success() after every executed step
  5. Record success / failure

Baselines run on the same episodes and init states:
  - Demo replay       — upper bound (execute actual demo actions)
  - Random policy     — lower bound (sample actions uniformly)

Usage:
    python scripts/eval_mpc_sim_libero.py \\
        --predictor_ckpt checkpoints/cjepa_libero/ckpt_step0100000.pt \\
        --vs_ckpt        checkpoints/videosaur_libero/step_0100000.pt \\
        --cfg            configs/train/train_cjepa_libero.yaml \\
        --n_tasks        10 \\
        --n_eval_per_task 3 \\
        --out_dir        outputs/mpc_sim_eval
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

_REPO_ROOT = str(Path(__file__).parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_LIBERO_ROOT = str(Path(__file__).parents[1] / "third_party" / "LIBERO")
if _LIBERO_ROOT not in sys.path:
    sys.path.insert(0, _LIBERO_ROOT)
# Remove the incorrect inner path if it was added by a stale .pth file
_LIBERO_INNER = _LIBERO_ROOT + "/libero"
if _LIBERO_INNER in sys.path:
    sys.path.remove(_LIBERO_INNER)

import h5py
import imageio
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from scipy.optimize import linear_sum_assignment

from src.models.videosaur_world_model import VideoSAURWorldModel
from src.models.cjepa_predictor_adapter import RoboJEPAPredictor

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
ACTION_LOW  = -1.0
ACTION_HIGH =  1.0

CAM_KEY = "agentview_image"


# ── Frame preprocessing ────────────────────────────────────────────────────────

def preprocess_obs(rgb: np.ndarray, image_size: int) -> torch.Tensor:
    """
    Convert raw LIBERO obs image to a model-ready tensor.

    Args:
        rgb: (H, W, 3) uint8 — direct from env (already right-side-up in LIBERO sim)
    Returns:
        (3, H, W) float32, ImageNet-normalised
    """
    t = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)  # (3, H, W)
    if t.shape[-1] != image_size or t.shape[-2] != image_size:
        t = F.interpolate(t.unsqueeze(0), size=(image_size, image_size),
                          mode="bilinear", align_corners=False).squeeze(0)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (t - mean) / std   # (3, H, W)


# ── Online slot encoding ───────────────────────────────────────────────────────

@torch.no_grad()
def encode_frame(vs_model: VideoSAURWorldModel, frame: torch.Tensor,
                 prev_slots: torch.Tensor | None, device: str):
    """
    Encode a single new frame given the previous slot state (recurrent).

    Args:
        frame:       (3, H, W) normalised
        prev_slots:  (1, N, D) or None
    Returns:
        slots:      (1, N, D)
        new_prev:   (1, N, D)  — same tensor, for clarity
    """
    x = frame.unsqueeze(0).unsqueeze(0).to(device)   # (1, 1, 3, H, W)
    slots, _, _ = vs_model.encode_recurrent(x, prev_slots)
    return slots[:, 0, :, :]   # (1, N, D)


# ── Metrics ────────────────────────────────────────────────────────────────────

def hungarian_mse_batch(preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Hungarian-matched MSE for a batch of predictions vs one target.

    Args:
        preds:  (B, N, D)
        target: (N, D)
    Returns:
        scores: (B,) float
    """
    B, N, D = preds.shape
    target_cpu = target.cpu()
    target_np  = F.normalize(target_cpu, dim=-1).numpy()
    scores = torch.zeros(B)
    for i in range(B):
        pred_np = F.normalize(preds[i].cpu(), dim=-1).numpy()
        cost = -(pred_np @ target_np.T)
        row, col = linear_sum_assignment(cost)
        scores[i] = F.mse_loss(preds[i].cpu()[row], target_cpu[col]).item()
    return scores


# ── CEM rollout (same as latent eval) ─────────────────────────────────────────

@torch.no_grad()
def rollout_batch(
    predictor:     RoboJEPAPredictor,
    slot_window:   torch.Tensor,   # (T_h, N, D)
    action_window: torch.Tensor,   # (T_h, A)
    plan_actions:  torch.Tensor,   # (B, H, A)
    device:        str,
) -> torch.Tensor:
    """Autoregressive H-step rollout for B action sequences. Returns (B, N, D)."""
    B, H, A = plan_actions.shape
    T_h = slot_window.shape[0]

    sw = slot_window.unsqueeze(0).expand(B, -1, -1, -1).clone().to(device)
    aw = action_window.unsqueeze(0).expand(B, -1, -1).clone().to(device)
    pa = plan_actions.to(device)

    for j in range(H):
        a_j = pa[:, j, :].unsqueeze(1)
        new_aw = torch.cat([aw[:, 1:, :], a_j], dim=1)
        predicted = predictor.predict(sw, new_aw)
        next_slot = predicted[:, 0, :, :].unsqueeze(1)
        sw = torch.cat([sw[:, 1:, :, :], next_slot], dim=1)
        aw = new_aw

    return sw[:, -1, :, :].cpu()


@torch.no_grad()
def cem_plan(
    predictor:     RoboJEPAPredictor,
    slot_window:   torch.Tensor,
    action_window: torch.Tensor,
    goal_slots:    torch.Tensor,
    H: int, n_samples: int, top_k: int, n_iters: int,
    action_dim: int, device: str,
) -> tuple[float, torch.Tensor]:
    """CEM planning. Returns (best_score, best_actions (H, A))."""
    mean = torch.zeros(H, action_dim, device=device)
    std  = torch.ones(H, action_dim, device=device) * 0.3
    best_score   = float("inf")
    best_actions = mean.clone()

    for _ in range(n_iters):
        noise  = torch.randn(n_samples, H, action_dim, device=device)
        cands  = (mean.unsqueeze(0) + std.unsqueeze(0) * noise).clamp(ACTION_LOW, ACTION_HIGH)
        finals = rollout_batch(predictor, slot_window, action_window, cands, device)
        scores = hungarian_mse_batch(finals, goal_slots)
        elite_idx = scores.topk(top_k, largest=False).indices
        elites    = cands[elite_idx]
        mean = elites.mean(dim=0)
        std  = elites.std(dim=0).clamp(min=1e-3)
        if scores[elite_idx[0]].item() < best_score:
            best_score   = scores[elite_idx[0]].item()
            best_actions = elites[0].cpu()

    return best_score, best_actions


# ── Demo loading ───────────────────────────────────────────────────────────────

def load_demo_actions(hdf5_path: str, demo_key: str) -> np.ndarray:
    """Load demo actions. Returns (T-1, 7) float32."""
    with h5py.File(hdf5_path, "r") as f:
        return f["data"][demo_key]["actions"][:].astype(np.float32)


def load_demo_frames(hdf5_path: str, demo_key: str,
                     image_size: int, camera: str = "agentview",
                     frameskip: int = 1) -> torch.Tensor:
    """
    Load demo frames at model framerate (every frameskip-th frame).
    Returns (T_model, 3, H, W) normalised.
    Note: HDF5 frames are OpenGL-flipped; live sim frames are not — we flip here
    to match training, but do NOT flip live obs in preprocess_obs.
    """
    cam_keys = ["agentview_rgb", "agentview_image"] if camera == "agentview" else [camera]
    with h5py.File(hdf5_path, "r") as f:
        obs = f["data"][demo_key]["obs"]
        cam_key = next((c for c in cam_keys if c in obs), None)
        if cam_key is None:
            raise KeyError(f"Camera key not found. Available: {list(obs.keys())}")
        raw = obs[cam_key][::frameskip]   # (T_model, H, W, 3) uint8
    raw = raw[:, ::-1].copy()   # flip — HDF5-only
    t = torch.from_numpy(raw.astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    if t.shape[-1] != image_size or t.shape[-2] != image_size:
        t = F.interpolate(t, size=(image_size, image_size), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (t - mean) / std


@torch.no_grad()
def encode_full_demo(vs_model: VideoSAURWorldModel, frames: torch.Tensor,
                     device: str, chunk: int = 20) -> torch.Tensor:
    """Encode full demo trajectory. Returns (T, N, D)."""
    T = frames.shape[0]
    all_slots, prev_slots = [], None
    for s in range(0, T, chunk):
        x = frames[s:s + chunk].unsqueeze(0).to(device)
        slots, _, _ = vs_model.encode_recurrent(x, prev_slots)
        prev_slots = slots[:, -1].detach()
        all_slots.append(slots.squeeze(0).cpu())
    return torch.cat(all_slots, dim=0)


# ── Single-episode eval ────────────────────────────────────────────────────────

def _exec_model_step(env, raw_actions_7dim: list[np.ndarray],
                     vs_model, prev_slots_enc, image_size: int, device: str,
                     save_video: bool, video_frames: list):
    """
    Execute frameskip raw 7-dim actions in the sim.  Encodes a slot after the
    last sub-step.  Returns (obs, done, success, new_prev_slots_enc).
    """
    obs, done = None, False
    for a_raw in raw_actions_7dim:
        obs, _, done, _ = env.step(a_raw.astype(np.float64))
        if save_video:
            video_frames.append(obs[CAM_KEY][::-1].copy())
        success = bool(env.check_success())
        if success or done:
            break
    frame = preprocess_obs(obs[CAM_KEY], image_size)
    new_prev = encode_frame(vs_model, frame, prev_slots_enc, device)
    return obs, done, bool(env.check_success()), new_prev


def run_episode(
    env,
    init_obs:         dict,          # obs dict returned by env.reset()
    policy,           # "mpc" | "demo" | "random"
    demo_actions:     np.ndarray,    # (T_raw-1, 7) raw sim actions
    demo_slots:       torch.Tensor,  # (T_model, N, D) — encoded at model framerate
    predictor:        RoboJEPAPredictor,
    vs_model:         VideoSAURWorldModel,
    T_h:              int,
    H:                int,
    exec_steps:       int,           # model steps between re-plans
    max_steps:        int,           # max raw sim steps per episode
    n_samples:        int,
    top_k:            int,
    n_iters:          int,
    action_dim:       int,           # frameskip * 7
    frameskip:        int,
    image_size:       int,
    device:           str,
    save_video:       bool = False,
) -> dict:
    """
    Run one full episode.

    Each "model step" = frameskip raw sim steps.  The slot window and action
    window are maintained at model framerate.  action_window stores (frameskip*7)-dim
    entries (concatenated raw actions) to match the predictor's action_dim.

    Warm-up: execute (T_h-1) model steps using demo actions to seed the context.
    Goal:    last slot from pre-encoded demo (at model framerate).
    """
    raw_7 = 7
    goal_slots     = demo_slots[-1].to(device)   # (N, D)
    video_frames: list[np.ndarray] = []

    # ── Warm-up: (T_h-1) model steps = (T_h-1)*frameskip raw steps ──────────────
    slot_list   = []
    action_list = []   # will hold (T_h-1) entries of shape (action_dim,)
    prev_slots_enc = None

    init_rgb = init_obs[CAM_KEY]
    if save_video:
        video_frames.append(init_rgb[::-1].copy())
    frame0 = preprocess_obs(init_rgb, image_size)
    prev_slots_enc = encode_frame(vs_model, frame0, None, device)
    slot_list.append(prev_slots_enc[0].cpu())

    raw_steps_taken = 0
    for ms in range(T_h - 1):
        raw_chunk = []
        for k in range(frameskip):
            raw_idx = ms * frameskip + k
            a_raw = demo_actions[raw_idx] if raw_idx < len(demo_actions) else np.zeros(raw_7)
            raw_chunk.append(a_raw.astype(np.float32))

        _, done, success, prev_slots_enc = _exec_model_step(
            env, raw_chunk, vs_model, prev_slots_enc, image_size, device,
            save_video, video_frames,
        )
        raw_steps_taken += frameskip
        slot_list.append(prev_slots_enc[0].cpu())
        action_list.append(np.concatenate(raw_chunk))  # (action_dim,)

    # Predictor expects actions (B, T_h, A) aligned with slots (B, T_h, N, D).
    # Append the next demo action chunk as the T_h-th entry (look-ahead convention).
    next_ms = T_h - 1
    next_chunk = [
        (demo_actions[next_ms * frameskip + k] if next_ms * frameskip + k < len(demo_actions)
         else np.zeros(raw_7)).astype(np.float32)
        for k in range(frameskip)
    ]
    action_list.append(np.concatenate(next_chunk))

    slot_window   = torch.stack(slot_list, dim=0)                          # (T_h, N, D)
    action_window = torch.from_numpy(np.stack(action_list, axis=0)).float()  # (T_h, action_dim)

    # ── Main loop (in model steps) ───────────────────────────────────────────────
    success = bool(env.check_success())
    done    = False

    while not success and not done and raw_steps_taken < max_steps:
        remaining_model = (max_steps - raw_steps_taken) // frameskip
        if remaining_model <= 0:
            break

        # ── Build this window's raw action plan ────────────────────────────────
        if policy == "demo":
            plan_model = min(exec_steps, remaining_model)
            raw_start  = raw_steps_taken
            window_raw: list[list[np.ndarray]] = []
            for ms in range(plan_model):
                chunk = []
                for k in range(frameskip):
                    raw_idx = raw_start + ms * frameskip + k
                    a_raw = demo_actions[raw_idx] if raw_idx < len(demo_actions) else np.zeros(raw_7)
                    chunk.append(a_raw.astype(np.float32))
                window_raw.append(chunk)
            if not window_raw:
                break

        elif policy == "random":
            plan_model = min(exec_steps, remaining_model)
            window_raw = [
                [np.random.uniform(ACTION_LOW, ACTION_HIGH, size=raw_7).astype(np.float32)
                 for _ in range(frameskip)]
                for _ in range(plan_model)
            ]

        else:  # mpc
            plan_model = min(H, remaining_model)
            _, cem_acts = cem_plan(
                predictor, slot_window, action_window, goal_slots,
                H=plan_model, n_samples=n_samples, top_k=top_k, n_iters=n_iters,
                action_dim=action_dim, device=device,
            )
            exec_model = min(exec_steps, plan_model)
            cem_np     = cem_acts[:exec_model].numpy()   # (exec_model, action_dim)
            # Split each action_dim-dim vector into frameskip raw 7-dim chunks
            window_raw = [
                [cem_np[ms, k * raw_7:(k + 1) * raw_7] for k in range(frameskip)]
                for ms in range(exec_model)
            ]

        # ── Execute model steps ────────────────────────────────────────────────
        for raw_chunk in window_raw:
            _, done, success, prev_slots_enc = _exec_model_step(
                env, raw_chunk, vs_model, prev_slots_enc, image_size, device,
                save_video, video_frames,
            )
            raw_steps_taken += frameskip

            if success or done or raw_steps_taken >= max_steps:
                break

            # Update windows at model framerate
            new_slot       = prev_slots_enc[0].cpu()
            new_action_28  = torch.from_numpy(np.concatenate(raw_chunk)).float().unsqueeze(0)
            slot_window    = torch.cat([slot_window[1:],   new_slot.unsqueeze(0)], dim=0)
            action_window  = torch.cat([action_window[1:], new_action_28],         dim=0)

        if done:
            break

    result: dict = {"success": success, "steps": raw_steps_taken, "policy": policy}
    if save_video:
        result["frames"] = video_frames
    return result


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Simulator-based MPC eval on LIBERO")
    p.add_argument("--predictor_ckpt", required=True)
    p.add_argument("--vs_ckpt",        required=True)
    p.add_argument("--cfg",            default="configs/train/train_cjepa_libero.yaml")
    p.add_argument("--n_tasks",        type=int, default=10,
                   help="Number of LIBERO-100 tasks to evaluate")
    p.add_argument("--n_eval_per_task", type=int, default=3,
                   help="Init states (demos) per task")
    p.add_argument("--horizon",        type=int, default=10,
                   help="CEM planning horizon (steps)")
    p.add_argument("--exec_steps",     type=int, default=3,
                   help="Steps to execute between re-plans")
    p.add_argument("--max_steps",      type=int, default=200,
                   help="Max steps per episode")
    p.add_argument("--n_samples",      type=int, default=300)
    p.add_argument("--top_k",          type=int, default=30)
    p.add_argument("--n_iters",        type=int, default=30)
    p.add_argument("--camera",         default="agentview")
    p.add_argument("--out_dir",        default="outputs/mpc_sim_eval")
    p.add_argument("--n_viz",          type=int, default=1,
                   help="Number of MPC episodes per task to save as GIFs (0=none)")
    p.add_argument("--gif_fps",        type=int, default=10,
                   help="FPS for saved GIFs")
    args = p.parse_args()

    cfg    = OmegaConf.load(args.cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vid_dir = out_dir / "videos"
    if args.n_viz > 0:
        vid_dir.mkdir(parents=True, exist_ok=True)

    T_h        = cfg.predictor.history_frames
    action_dim = cfg.predictor.action_dim
    image_size = cfg.data.image_size
    frameskip  = cfg.data.get("frameskip", 1)

    # ── Load VideoSAUR ──────────────────────────────────────────────────────────
    print(f"Loading VideoSAUR: {args.vs_ckpt}")
    vs_cfg   = OmegaConf.to_container(cfg, resolve=True)
    vs_model = VideoSAURWorldModel.from_config(vs_cfg).to(device)
    vs_ckpt  = torch.load(args.vs_ckpt, map_location=device)
    vs_model.load_state_dict(VideoSAURWorldModel.remap_state_dict(vs_ckpt["model"]))
    vs_model.eval()
    for param in vs_model.parameters():
        param.requires_grad_(False)
    print(f"  VideoSAUR loaded  (num_slots={vs_model.num_slots})")

    # ── Load predictor ──────────────────────────────────────────────────────────
    print(f"Loading predictor: {args.predictor_ckpt}")
    pred_cfg  = OmegaConf.to_container(cfg.predictor, resolve=True)
    predictor = RoboJEPAPredictor(**pred_cfg).to(device)
    pred_ckpt = torch.load(args.predictor_ckpt, map_location=device)
    predictor.load_state_dict(pred_ckpt["predictor"])
    predictor.eval()
    print(f"  Predictor loaded  (step={pred_ckpt['step']})")

    # ── LIBERO benchmark setup ──────────────────────────────────────────────────
    from libero.libero import benchmark as libero_benchmark
    from libero.libero.envs import OffScreenRenderEnv

    libero_root = cfg.data.get("libero_root") or os.environ.get("LIBERO_DATASETS_DIR")

    # libero_100 = libero_90 + libero_10; libero_90 covers our training distribution
    suite = libero_benchmark.get_benchmark_dict()["libero_90"]()
    n_tasks_total = suite.get_num_tasks()
    n_tasks = min(args.n_tasks, n_tasks_total)
    print(f"\nEvaluating {n_tasks} tasks × {args.n_eval_per_task} init states "
          f"= {n_tasks * args.n_eval_per_task} episodes per policy")
    print(f"MPC: H={args.horizon}  exec={args.exec_steps}  "
          f"CEM({args.n_samples}s/{args.top_k}k/{args.n_iters}i)\n")

    all_results = []

    for task_idx in range(n_tasks):
        task      = suite.get_task(task_idx)
        task_bddl = suite.get_task_bddl_file_path(task_idx)
        task_name = task.name

        # ── Find the matching HDF5 demo file ────────────────────────────────────
        # LIBERO-100 stores all HDF5s flat in libero_root as {task_name}_demo.hdf5
        demo_hdf5 = Path(libero_root) / f"{task_name}_demo.hdf5"
        if not demo_hdf5.exists():
            print(f"[SKIP] Task {task_idx} — HDF5 not found: {demo_hdf5.name}")
            continue

        # List available demo keys
        with h5py.File(str(demo_hdf5), "r") as f:
            demo_keys = sorted(f["data"].keys())
        n_eval = min(args.n_eval_per_task, len(demo_keys))

        # ── Load init states ────────────────────────────────────────────────────
        try:
            init_states = suite.get_task_init_states(task_idx)
        except Exception as e:
            print(f"[SKIP] Task {task_idx} — init states unavailable: {e}")
            continue

        print(f"Task {task_idx:3d}: {task_name[:70]}")

        # ── Create env once per task ────────────────────────────────────────────
        env = OffScreenRenderEnv(**{
            "bddl_file_name":  task_bddl,
            "camera_names":    [args.camera],
            "camera_heights":  image_size,
            "camera_widths":   image_size,
            "render_gpu_device_id": 0,
        })

        task_results = {p: [] for p in ["mpc", "demo", "random"]}

        for ep_idx in range(n_eval):
            demo_key   = demo_keys[ep_idx]
            init_state = init_states[ep_idx] if ep_idx < len(init_states) else init_states[0]

            # Pre-encode full demo to get goal slots
            try:
                demo_frames  = load_demo_frames(str(demo_hdf5), demo_key,
                                                image_size, args.camera,
                                                frameskip=frameskip)
                demo_slots   = encode_full_demo(vs_model, demo_frames, device)
                demo_actions = load_demo_actions(str(demo_hdf5), demo_key)
            except Exception as e:
                print(f"  ep {ep_idx}: [WARN] failed to load demo: {e}")
                continue

            # Run each policy on same init state
            for policy in ["mpc", "demo", "random"]:
                env.reset()
                env.set_init_state(init_state)
                init_obs = env.reset()

                # Always collect frames for MPC (to catch any success)
                do_collect = (policy == "mpc") and (args.n_viz > 0)

                try:
                    result = run_episode(
                        env=env,
                        init_obs=init_obs,
                        policy=policy,
                        demo_actions=demo_actions,
                        demo_slots=demo_slots,
                        predictor=predictor,
                        vs_model=vs_model,
                        T_h=T_h,
                        H=args.horizon,
                        exec_steps=args.exec_steps,
                        max_steps=args.max_steps,
                        n_samples=args.n_samples,
                        top_k=args.top_k,
                        n_iters=args.n_iters,
                        action_dim=action_dim,
                        frameskip=frameskip,
                        image_size=image_size,
                        device=device,
                        save_video=do_collect,
                    )
                except Exception as e:
                    import traceback
                    print(f"  ep {ep_idx} [{policy}]: [WARN] {e}")
                    traceback.print_exc()
                    result = {"success": False, "steps": 0, "policy": policy}

                # Save GIF for: first episode (always) OR any success
                if do_collect and "frames" in result and result["frames"]:
                    if ep_idx == 0 or result["success"]:
                        suc_tag = "success" if result["success"] else "fail"
                        gif_path = vid_dir / f"task{task_idx:03d}_ep{ep_idx}_mpc_{suc_tag}.gif"
                        imageio.mimsave(str(gif_path), result["frames"], fps=args.gif_fps, loop=0)
                        print(f"  ep {ep_idx} [mpc   ]: saved GIF → {gif_path.name}")

                task_results[policy].append(result["success"])
                suc = "✓" if result["success"] else "✗"
                print(f"  ep {ep_idx} [{policy:6s}]: {suc}  ({result['steps']} steps)")

                all_results.append({
                    "task_idx":  task_idx,
                    "task_name": task_name,
                    "ep_idx":    ep_idx,
                    **{k: v for k, v in result.items() if k != "frames"},
                })

        env.close()

        # Per-task summary
        for pol in ["mpc", "demo", "random"]:
            sr = np.mean(task_results[pol]) if task_results[pol] else float("nan")
            print(f"  [{pol:6s}] task SR: {sr:.0%}")
        print()

    # ── Aggregate results ────────────────────────────────────────────────────────
    if not all_results:
        print("No results.")
        return

    policies = ["demo", "mpc", "random"]

    # Collect unique tasks in order
    seen, task_order = set(), []
    for r in all_results:
        key = (r["task_idx"], r["task_name"])
        if key not in seen:
            seen.add(key)
            task_order.append(key)

    col_w = 10  # width of each policy column
    header_pol = "".join(f"{'  ' + p:>{col_w}}" for p in policies)
    sep = "=" * (60 + col_w * len(policies))

    print(sep)
    print(f"FINAL RESULTS — per-task success rate  ({args.n_eval_per_task} eps/task)")
    print(sep)
    print(f"{'Task':>5}  {'Task name':<55}" + header_pol)
    print("-" * (60 + col_w * len(policies)))

    total_counts = {p: [] for p in policies}

    for task_idx, task_name in task_order:
        row = f"{task_idx:>5}  {task_name[:55]:<55}"
        for pol in policies:
            eps = [r for r in all_results
                   if r["task_idx"] == task_idx and r["policy"] == pol]
            if eps:
                sr = np.mean([r["success"] for r in eps])
                total_counts[pol].extend([r["success"] for r in eps])
                row += f"{sr:>{col_w}.0%}"
            else:
                row += f"{'N/A':>{col_w}}"
        print(row)

    print("-" * (60 + col_w * len(policies)))
    total_row = f"{'TOTAL':>5}  {f'{len(task_order)} tasks × {args.n_eval_per_task} eps':<55}"
    for pol in policies:
        if total_counts[pol]:
            sr = np.mean(total_counts[pol])
            total_row += f"{sr:>{col_w}.1%}"
        else:
            total_row += f"{'N/A':>{col_w}}"
    print(total_row)
    print(sep)

    # avg steps per policy
    for pol in policies:
        pol_results = [r for r in all_results if r["policy"] == pol]
        if pol_results:
            mean_steps = np.mean([r["steps"] for r in pol_results])
            print(f"  {pol:8s}  avg_steps={mean_steps:.0f}")
    print(sep)

    out_path = out_dir / "mpc_sim_metrics.json"
    with open(out_path, "w") as f:
        # Strip non-serialisable fields (frames) and convert numpy bools
        clean = [
            {k: (bool(v) if k == "success" else v)
             for k, v in r.items() if k != "frames"}
            for r in all_results
        ]
        json.dump({"config": vars(args), "results": clean}, f, indent=2)
    print(f"\nResults saved → {out_path}")


if __name__ == "__main__":
    main()
