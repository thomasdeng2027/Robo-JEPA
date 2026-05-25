#!/usr/bin/env python3
"""
visualize_libero_rollout.py — Visualize a LIBERO-100 expert demonstration.

Reads directly from LIBERO HDF5 demo files (no simulation needed).

Usage:
    # List all available tasks
    python scripts/visualize_libero_rollout.py --list

    # Visualize the first demo of a task (auto-find LIBERO-100 files)
    python scripts/visualize_libero_rollout.py \
        --task KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet \
        --demo_id 0 \
        --output viz/demo.mp4

    # Explicit HDF5 file path
    python scripts/visualize_libero_rollout.py \
        --file /path/to/KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet_demo.hdf5 \
        --demo_id 0 \
        --output viz/demo.mp4

    # Both cameras side-by-side
    python scripts/visualize_libero_rollout.py \
        --task KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet \
        --camera both \
        --output viz/both_cams.mp4

    # GIF with action overlay
    python scripts/visualize_libero_rollout.py \
        --task KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet \
        --output viz/demo.gif \
        --overlay \
        --fps 8

    # Plot action trajectory instead of video
    python scripts/visualize_libero_rollout.py \
        --task KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet \
        --plot_actions \
        --output viz/actions.png

    # Specific frame range
    python scripts/visualize_libero_rollout.py \
        --task KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet \
        --start_frame 10 --end_frame 60 \
        --output viz/clip.mp4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import imageio
import numpy as np


ACTION_LABELS = ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"]
JOINT_LABELS  = ["J0", "J1", "J2", "J3", "J4", "J5", "J6"]
# Approximate Franka Panda joint limits [lo, hi] in radians
JOINT_LIMITS  = [
    (-2.897,  2.897),
    (-1.763,  1.763),
    (-2.897,  2.897),
    (-3.072, -0.070),
    (-2.897,  2.897),
    (-0.018,  3.753),
    (-2.897,  2.897),
]
CAM_KEYS = {
    "agentview": "agentview_rgb",
    "hand":      "eye_in_hand_rgb",
    "frontview": "frontview_rgb",
}


# ── Discovery ────────────────────────────────────────────────────────────────

def find_all_demos(root: Path | None = None) -> list[Path]:
    """Find all LIBERO-100 HDF5 demo files."""
    from src.data.libero100_dataset import find_libero100_demos
    return find_libero100_demos(root)


def find_task_file(task_name: str, root: Path | None = None) -> Path:
    demos = find_all_demos(root)
    # Exact match
    exact = [d for d in demos if d.stem == f"{task_name}_demo" or d.stem == task_name]
    if exact:
        return exact[0]
    # Substring match
    partial = [d for d in demos if task_name.lower() in d.stem.lower()]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        names = [d.stem for d in partial]
        raise ValueError(f"Ambiguous task name '{task_name}'. Matches: {names}")
    avail = [d.stem.replace("_demo", "") for d in demos[:20]]
    raise FileNotFoundError(
        f"Task '{task_name}' not found. Available (first 20): {avail}"
    )


# ── HDF5 reading ──────────────────────────────────────────────────────────────

def list_demos(demo_file: Path) -> list[str]:
    with h5py.File(demo_file, "r") as f:
        return sorted([k for k in f["data"].keys() if k.startswith("demo_")])


def load_demo(
    demo_file: Path,
    demo_id: int | str,
    camera: str,
    start_frame: int = 0,
    end_frame: int | None = None,
) -> dict:
    """
    Load a single demo from an HDF5 file.

    Returns dict with:
        rgb      : (T, H, W, 3) uint8  — frame(s) from selected camera
        actions  : (T_a, 7)    float32
        rewards  : (T,)        float32
        dones    : (T,)        bool
        proprio  : (T, 9)      float32
        obj_states: (T, D)     float32 | None
        task_name: str
        demo_key : str
        env_args : dict
    """
    demo_key = f"demo_{demo_id}" if isinstance(demo_id, int) else demo_id

    with h5py.File(demo_file, "r") as f:
        if "data" not in f or demo_key not in f["data"]:
            available = list_demos(demo_file)
            raise KeyError(f"'{demo_key}' not found. Available: {available}")

        demo = f["data"][demo_key]
        obs  = demo["obs"]
        T_full = demo["actions"].shape[0]

        ef = end_frame if end_frame is not None else T_full
        ef = min(ef, T_full)
        frame_slice = slice(start_frame, ef)

        # ── Frames ────────────────────────────────────────────────────────
        if camera == "both":
            keys = [CAM_KEYS["agentview"], CAM_KEYS["hand"]]
        else:
            key = CAM_KEYS.get(camera, f"{camera}_rgb")
            keys = [key]

        parts = []
        for k in keys:
            if k in obs:
                parts.append(obs[k][frame_slice])          # (T, H, W, 3)
            else:
                # Try without _rgb suffix
                alt = k.replace("_rgb", "")
                if alt in obs:
                    parts.append(obs[alt][frame_slice])

        if not parts:
            avail_obs = list(obs.keys())
            raise KeyError(f"Camera '{camera}' not found. obs keys: {avail_obs}")

        if len(parts) == 1:
            rgb = parts[0]
        else:
            # Side-by-side (same H, concatenate W)
            min_H = min(p.shape[1] for p in parts)
            resized = []
            for p in parts:
                if p.shape[1] != min_H:
                    import cv2
                    ratio = min_H / p.shape[1]
                    new_W = int(p.shape[2] * ratio)
                    p = np.stack([cv2.resize(f, (new_W, min_H)) for f in p])
                resized.append(p)
            rgb = np.concatenate(resized, axis=2)   # (T, H, 2W, 3)

        # LIBERO frames are stored upside-down; flip vertically
        rgb = rgb[:, ::-1, :, :].copy()

        # ── Actions ───────────────────────────────────────────────────────
        T = rgb.shape[0]
        actions = demo["actions"][start_frame : start_frame + T].astype(np.float32)

        # ── Rewards / dones ───────────────────────────────────────────────
        rewards = (demo["rewards"][frame_slice].astype(np.float32)
                   if "rewards" in demo else np.zeros(T, np.float32))
        dones   = (demo["dones"][frame_slice].astype(bool)
                   if "dones" in demo else np.zeros(T, bool))

        # ── Proprio ────────────────────────────────────────────────────────
        proprio_parts = []
        for k in ["ee_pos", "ee_ori", "gripper_states"]:
            if k in obs:
                proprio_parts.append(obs[k][frame_slice])
        proprio = (np.concatenate(proprio_parts, axis=-1).astype(np.float32)
                   if proprio_parts else np.zeros((T, 8), np.float32))

        # ── Joint states ──────────────────────────────────────────────────
        joint_states = (obs["joint_states"][frame_slice].astype(np.float32)
                        if "joint_states" in obs else np.zeros((T, 7), np.float32))

        # ── Object states ─────────────────────────────────────────────────
        obj_states = (obs["object"][frame_slice].astype(np.float32)
                      if "object" in obs else None)

        # ── Env / task info ───────────────────────────────────────────────
        env_args = json.loads(f.attrs.get("env_args", "{}"))
        task_name = demo_file.stem.replace("_demo", "")

    return {
        "rgb": rgb,
        "actions": actions,
        "rewards": rewards,
        "dones": dones,
        "proprio": proprio,
        "joint_states": joint_states,
        "obj_states": obj_states,
        "task_name": task_name,
        "demo_key": demo_key,
        "env_args": env_args,
    }


# ── Overlay helpers ───────────────────────────────────────────────────────────

def put_text(frame: np.ndarray, lines: list[str], color=(255, 255, 255)) -> np.ndarray:
    try:
        import cv2
        frame = frame.copy()
        y = 16
        for line in lines:
            cv2.putText(frame, line, (5, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.38, color, 1, cv2.LINE_AA)
            y += 15
    except ImportError:
        pass
    return frame


def draw_action_bar(
    frame: np.ndarray,
    action: np.ndarray,
    bar_height: int = 20,
) -> np.ndarray:
    """Append a color-coded action bar below the frame."""
    H, W, C = frame.shape
    bar = np.zeros((bar_height, W, C), dtype=np.uint8)
    n = len(action)
    seg_w = max(1, W // n)
    colors = [
        (220, 60,  60),   # dx
        (60,  180, 60),   # dy
        (60,  60,  220),  # dz
        (200, 130, 30),   # droll
        (130, 30,  200),  # dpitch
        (30,  200, 200),  # dyaw
        (200, 200, 30),   # gripper
    ]
    # Normalize action to bar fill (0..1 = 0..bar_height)
    a_norm = (action.clip(-1, 1) + 1) / 2.0  # [0, 1]
    for i, (val, col) in enumerate(zip(a_norm, colors)):
        x0 = i * seg_w
        x1 = min(x0 + seg_w - 1, W - 1)
        fill = int(val * bar_height)
        bar[bar_height - fill :, x0:x1] = col
    return np.concatenate([frame, bar], axis=0)


def draw_joint_panel(frame: np.ndarray, joints: np.ndarray, panel_w: int = 128) -> np.ndarray:
    """
    Append a right-side panel showing current joint angles as horizontal bars.

    Each row shows: label | filled bar (scaled to joint limits) | numeric value.
    Returns frame with panel concatenated on the right: (H, W + panel_w, 3).
    """
    H, W, C = frame.shape
    panel = np.full((H, panel_w, C), 30, dtype=np.uint8)  # dark grey background

    n = len(JOINT_LABELS)
    row_h = H // (n + 1)   # +1 for top padding
    bar_max_w = panel_w - 4

    joint_colors = [
        (220,  80,  80),  # J0 red
        ( 80, 200,  80),  # J1 green
        ( 80, 120, 220),  # J2 blue
        (220, 180,  50),  # J3 yellow
        (180,  80, 220),  # J4 purple
        ( 50, 210, 210),  # J5 cyan
        (220, 140,  60),  # J6 orange
    ]

    try:
        import cv2
        for i, (lbl, val, col, (lo, hi)) in enumerate(
            zip(JOINT_LABELS, joints, joint_colors, JOINT_LIMITS)
        ):
            y_center = int((i + 0.9) * row_h)
            norm = float(np.clip((val - lo) / (hi - lo), 0.0, 1.0))
            bar_w = max(1, int(norm * bar_max_w))

            # Filled bar
            y0 = y_center - row_h // 3
            y1 = y_center + row_h // 3
            panel[y0:y1, 2 : 2 + bar_w] = col

            # Label + value text
            text = f"{lbl}:{val:+.2f}"
            cv2.putText(panel, text, (2, y_center - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.30, (240, 240, 240), 1, cv2.LINE_AA)
    except ImportError:
        pass

    return np.concatenate([frame, panel], axis=1)


# ── Video / plot generation ───────────────────────────────────────────────────

def make_video(demo: dict, output: Path, fps: int, overlay: bool, action_bar: bool,
               joints: bool = False):
    rgb          = demo["rgb"]          # (T, H, W, 3) uint8
    actions      = demo["actions"]      # (T_a, 7)
    rewards      = demo["rewards"]
    joint_states = demo["joint_states"] # (T, 7)
    task         = demo["task_name"]

    frames = []
    T = len(rgb)
    for t in range(T):
        frame = rgb[t]
        act   = actions[t] if t < len(actions) else actions[-1]
        jts   = joint_states[t]

        if overlay:
            lines = [f"{task[:35]}", f"t={t}/{T-1}  r={rewards[t]:.3f}"]
            for i, lbl in enumerate(ACTION_LABELS):
                lines.append(f"{lbl}: {act[i]:+.3f}")
            if joints:
                for i, lbl in enumerate(JOINT_LABELS):
                    lines.append(f"{lbl}: {jts[i]:+.3f}")
            frame = put_text(frame, lines)

        if action_bar:
            frame = draw_action_bar(frame, act)

        if joints:
            frame = draw_joint_panel(frame, jts)

        frames.append(frame)

    output.parent.mkdir(parents=True, exist_ok=True)
    suf = output.suffix.lower()
    if suf in (".mp4", ".avi", ".mov"):
        writer = imageio.get_writer(str(output), fps=fps, codec="libx264",
                                    quality=8, pixelformat="yuv420p")
        for fr in frames:
            writer.append_data(fr)
        writer.close()
    elif suf == ".gif":
        imageio.mimsave(str(output), frames, fps=fps)
    else:
        raise ValueError(f"Unknown format '{suf}'. Use .mp4 or .gif")
    return output


def plot_actions(demo: dict, output: Path):
    import matplotlib.pyplot as plt

    actions = demo["actions"]   # (T, 7)
    rewards = demo["rewards"]
    task    = demo["task_name"]
    T = len(actions)

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)

    # Action plot
    ax = axes[0]
    for i, lbl in enumerate(ACTION_LABELS):
        ax.plot(actions[:, i], label=lbl)
    ax.set_ylabel("Action value")
    ax.set_title(f"{task}  —  {demo['demo_key']}  (T={T})")
    ax.legend(loc="upper right", fontsize=8, ncol=4)
    ax.axhline(0, color="k", linewidth=0.5, linestyle="--")
    ax.grid(True, alpha=0.3)

    # Reward plot
    ax2 = axes[1]
    ax2.plot(rewards, color="orange", label="reward")
    ax2.fill_between(range(len(rewards)), rewards, alpha=0.3, color="orange")
    ax2.set_xlabel("Timestep")
    ax2.set_ylabel("Reward")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output), dpi=150, bbox_inches="tight")
    plt.close()
    return output


def show_grid(demo: dict, output: Path, n_frames: int = 16):
    """Save an evenly-spaced grid of frames as a PNG."""
    import matplotlib.pyplot as plt

    rgb = demo["rgb"]           # (T, H, W, 3)
    T = len(rgb)
    indices = np.linspace(0, T - 1, n_frames, dtype=int)

    cols = 8
    rows = (n_frames + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))
    axes = np.array(axes).flatten()

    for ax, idx in zip(axes, indices):
        ax.imshow(rgb[idx])
        ax.set_title(f"t={idx}", fontsize=7)
        ax.axis("off")
    for ax in axes[len(indices):]:
        ax.axis("off")

    task = demo["task_name"]
    fig.suptitle(f"{task}  —  {demo['demo_key']}", fontsize=10)
    plt.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(output), dpi=120, bbox_inches="tight")
    plt.close()
    return output


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Visualize a LIBERO-100 expert demonstration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument("--task", help="Task name (substring match against HDF5 filenames)")
    src.add_argument("--file", help="Explicit path to a demo HDF5 file")

    p.add_argument("--libero_root", default=None,
                   help="Root directory containing LIBERO-100 HDF5 files. "
                        "Defaults to LIBERO_DATASETS_DIR env var or LIBERO package path.")
    p.add_argument("--demo_id", type=int, default=0,
                   help="Demo index within the task file (default: 0)")
    p.add_argument("--camera", default="agentview",
                   choices=["agentview", "hand", "frontview", "both"],
                   help="Camera view to visualize. 'both' = agentview + hand side-by-side.")
    p.add_argument("--start_frame", type=int, default=0)
    p.add_argument("--end_frame", type=int, default=None)
    p.add_argument("--output", default="viz/rollout.mp4",
                   help="Output file (.mp4 | .gif | .png for grid/plot)")
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--overlay", action="store_true",
                   help="Overlay task name, timestep, reward, and action values")
    p.add_argument("--action_bar", action="store_true",
                   help="Append a color-coded action bar below each frame")
    p.add_argument("--joints", action="store_true",
                   help="Append a joint-state panel to the right of each frame "
                        "showing per-joint angle as a scaled bar + numeric value")
    p.add_argument("--plot_actions", action="store_true",
                   help="Plot action & reward time-series instead of video")
    p.add_argument("--frame_grid", action="store_true",
                   help="Save an evenly-spaced frame grid as PNG")
    p.add_argument("--list", action="store_true",
                   help="List all available tasks and exit")
    p.add_argument("--list_demos", action="store_true",
                   help="List demo IDs within --task / --file and exit")
    return p.parse_args()


def main():
    # Make sure src is importable when run as a script
    repo_root = Path(__file__).parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    args = parse_args()
    libero_root = Path(args.libero_root) if args.libero_root else None

    if args.list:
        demos = find_all_demos(libero_root)
        print(f"Found {len(demos)} LIBERO-100 demo files:")
        for d in demos:
            with h5py.File(d, "r") as f:
                n = len([k for k in f["data"].keys() if k.startswith("demo_")])
            print(f"  {d.stem.replace('_demo','')}  ({n} demos)")
        return

    # Resolve demo file
    if args.file:
        demo_file = Path(args.file)
    elif args.task:
        demo_file = find_task_file(args.task, libero_root)
    else:
        # Use first available file
        demos = find_all_demos(libero_root)
        demo_file = demos[0]
        print(f"No --task or --file specified. Using: {demo_file.name}")

    if args.list_demos:
        keys = list_demos(demo_file)
        print(f"{demo_file.name}: {len(keys)} demos")
        for k in keys:
            print(f"  {k}")
        return

    print(f"Loading: {demo_file.name}  /  demo_{args.demo_id}  [camera={args.camera}]")
    demo = load_demo(
        demo_file,
        demo_id=args.demo_id,
        camera=args.camera,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
    )

    T = len(demo["rgb"])
    print(f"  Task:   {demo['task_name']}")
    print(f"  Frames: {T}  rgb shape: {demo['rgb'].shape}")
    print(f"  Actions: {demo['actions'].shape}  "
          f"mean_abs={np.abs(demo['actions']).mean():.4f}")
    print(f"  Total reward: {demo['rewards'].sum():.3f}")
    if args.joints:
        js = demo["joint_states"]
        print(f"  Joint states: shape={js.shape}  "
              f"(range per joint shown below)")
        for i, lbl in enumerate(JOINT_LABELS):
            lo, hi = js[:, i].min(), js[:, i].max()
            print(f"    {lbl}: [{lo:+.3f}, {hi:+.3f}] rad")

    output = Path(args.output)
    suf = output.suffix.lower()

    if args.plot_actions:
        out = plot_actions(demo, output.with_suffix(".png") if suf != ".png" else output)
        print(f"Saved action plot: {out}")

    elif args.frame_grid:
        out = show_grid(demo, output.with_suffix(".png") if suf != ".png" else output)
        print(f"Saved frame grid: {out}")

    else:
        out = make_video(demo, output, fps=args.fps,
                         overlay=args.overlay, action_bar=args.action_bar,
                         joints=args.joints)
        print(f"Saved video: {out}")


if __name__ == "__main__":
    main()
