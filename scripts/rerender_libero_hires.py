#!/usr/bin/env python3
"""
rerender_libero_hires.py — Re-render LIBERO-100 demos at higher resolution.

The original LIBERO-100 HDF5 files store 128×128 frames. This script replays
each demo's actions through the MuJoCo simulation and captures new frames at
the requested resolution (default 256×256), writing output HDF5 files that are
drop-in replacements for the originals.

Output HDF5 structure is identical to the originals:
    data/
        demo_N/
            actions         (T, 7)
            obs/
                agentview_rgb       (T, H, W, 3)  uint8  ← new resolution
                eye_in_hand_rgb     (T, H, W, 3)  uint8  ← new resolution
                ee_pos              (T, 3)
                ee_ori              (T, 3)
                gripper_states      (T, 2)
                joint_states        (T, 7)
                object              (T, D)         if present
            rewards         (T,)
            dones           (T,)
            states          (T, state_dim)
    attrs: env_args, env_name, problem_info, macros

Usage:
    # Single task file
    python scripts/rerender_libero_hires.py \\
        --input  /path/to/TASK_demo.hdf5 \\
        --output /path/to/output/TASK_demo.hdf5 \\
        --resolution 256

    # Whole LIBERO-100 dataset (parallel across tasks)
    python scripts/rerender_libero_hires.py \\
        --input_dir  /path/to/libero_100 \\
        --output_dir /path/to/libero_100_256px \\
        --resolution 256 \\
        --workers 4

    # Dry run — print what would be done without rendering
    python scripts/rerender_libero_hires.py \\
        --input_dir /path/to/libero_100 \\
        --output_dir /tmp/out \\
        --dry_run

Notes:
    - Completed output files are skipped automatically (resume support).
    - The script replays stored actions step-by-step; it does NOT use stored
      states to teleport (action replay preserves the full physics trajectory).
    - Requires: libero, robosuite, h5py, numpy, tqdm
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import h5py
import numpy as np

repo_root = Path(__file__).parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))


# ── Environment construction ───────────────────────────────────────────────────

def make_env(env_args: dict, resolution: int, cameras: list[str]):
    """
    Build a LIBERO/robosuite environment at the requested resolution.

    Tries LIBERO's env_utils first; falls back to raw robosuite.make().
    Camera height/width and has_renderer/offscreen are overridden.
    """
    cfg = dict(env_args)

    # Override camera resolution
    cfg["camera_heights"] = resolution
    cfg["camera_widths"]  = resolution
    cfg["camera_names"]   = cameras
    cfg["has_renderer"]   = False
    cfg["has_offscreen_renderer"] = True
    cfg["use_camera_obs"] = True
    cfg["render_gpu_device_id"] = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])

    # Try LIBERO's wrapper first
    try:
        from libero.libero.env_utils import make_libero_env  # type: ignore
        env_name = cfg.pop("env_name", None) or cfg.pop("problem_info", {}).get("problem_name")
        env = make_libero_env(
            env_name,
            camera_heights=resolution,
            camera_widths=resolution,
        )
        return env
    except Exception:
        pass

    # Fall back to robosuite directly
    import robosuite  # type: ignore
    # robosuite.make() doesn't accept all LIBERO-specific keys — filter to known ones
    _ROBOSUITE_KEYS = {
        "env_name", "robots", "controller_configs", "gripper_types",
        "has_renderer", "has_offscreen_renderer", "use_camera_obs",
        "camera_names", "camera_heights", "camera_widths",
        "camera_depths", "render_gpu_device_id", "control_freq",
        "horizon", "ignore_done", "hard_reset",
    }
    rs_cfg = {k: v for k, v in cfg.items() if k in _ROBOSUITE_KEYS}
    env_name = rs_cfg.pop("env_name", cfg.get("env_name", ""))
    env = robosuite.make(env_name, **rs_cfg)
    return env


# ── Single demo replay ─────────────────────────────────────────────────────────

_CAM_OBS_KEYS = {
    "agentview":  "agentview_image",
    "eye_in_hand": "eye_in_hand_image",
    "frontview":  "frontview_image",
}
# Some LIBERO builds use _rgb suffix; we check both
_CAM_OBS_KEYS_ALT = {
    "agentview":  "agentview_rgb",
    "eye_in_hand": "eye_in_hand_rgb",
    "frontview":  "frontview_rgb",
}

def _resolve_cam_key(obs: dict, cam: str) -> str | None:
    for keys in (_CAM_OBS_KEYS, _CAM_OBS_KEYS_ALT):
        k = keys.get(cam)
        if k and k in obs:
            return k
    # Last resort: scan obs keys
    for k in obs:
        if cam in k and ("rgb" in k or "image" in k):
            return k
    return None


def replay_demo(
    env,
    actions: np.ndarray,     # (T, 7)
    init_state: np.ndarray,  # flattened MuJoCo state at t=0
    cameras: list[str],
    resolution: int,
) -> dict:
    """
    Replay one demo. Returns dict of arrays ready to write to HDF5.

    Returns:
        frames_per_cam: {cam_name: (T+1, H, W, 3) uint8}
        proprio:        {key: (T+1, D) float32}
        rewards:        (T,) float32
        dones:          (T,) bool
    """
    # Reset environment and set initial state
    env.reset()
    env.sim.set_state_from_flattened(init_state)
    env.sim.forward()

    obs = env._get_observations()

    T = len(actions)
    # Pre-allocate frame buffers (T+1 frames: one before first action)
    frame_bufs: dict[str, list[np.ndarray]] = {cam: [] for cam in cameras}
    proprio_bufs: dict[str, list[np.ndarray]] = {
        "ee_pos": [], "ee_ori": [], "gripper_states": [], "joint_states": [], "object": []
    }
    reward_buf: list[float] = []
    done_buf: list[bool] = []

    def _collect_obs(obs_dict):
        for cam in cameras:
            key = _resolve_cam_key(obs_dict, cam)
            if key:
                frame_bufs[cam].append(obs_dict[key].copy())
        for pkey in ["ee_pos", "ee_ori", "gripper_states", "joint_states", "object"]:
            if pkey in obs_dict:
                proprio_bufs[pkey].append(obs_dict[pkey].copy().astype(np.float32))

    # Collect observation at t=0 (before any action)
    _collect_obs(obs)

    for t in range(T):
        obs, reward, done, _ = env.step(actions[t])
        _collect_obs(obs)
        reward_buf.append(float(reward))
        done_buf.append(bool(done))

    # Stack
    frames_out = {cam: np.stack(frame_bufs[cam], axis=0) for cam in cameras
                  if frame_bufs[cam]}
    # LIBERO stores frames upside-down in its HDF5 but renders them right-side-up
    # from robosuite. Flip to match original convention.
    frames_out = {cam: arr[:, ::-1, :, :].copy() for cam, arr in frames_out.items()}

    proprio_out = {k: np.stack(v, axis=0) for k, v in proprio_bufs.items() if v}

    return {
        "frames": frames_out,      # {cam: (T+1, H, W, 3)}
        "proprio": proprio_out,    # {key: (T+1, D)}
        "rewards": np.array(reward_buf, dtype=np.float32),
        "dones":   np.array(done_buf,   dtype=bool),
    }


# ── HDF5 writing ───────────────────────────────────────────────────────────────

_CAM_HDF5_KEY = {
    "agentview":   "agentview_rgb",
    "eye_in_hand": "eye_in_hand_rgb",
    "frontview":   "frontview_rgb",
}

def write_demo(
    out_grp: h5py.Group,
    demo_key: str,
    actions: np.ndarray,
    states: np.ndarray,
    result: dict,
    src_demo: h5py.Group,
):
    """Write one re-rendered demo into the output HDF5 group."""
    grp = out_grp.require_group(demo_key)

    T_actions = len(actions)
    T_obs = T_actions + 1  # we collected one extra frame at t=0

    # Actions and states (copied as-is from source)
    grp.create_dataset("actions", data=actions, compression="gzip", compression_opts=4)
    grp.create_dataset("states",  data=states,  compression="gzip", compression_opts=4)

    # Rewards / dones (T_actions length)
    grp.create_dataset("rewards", data=result["rewards"], compression="gzip", compression_opts=4)
    grp.create_dataset("dones",   data=result["dones"],   compression="gzip", compression_opts=4)

    obs_grp = grp.require_group("obs")

    # Camera frames — trim to T_actions (drop last obs to match original shape)
    for cam, frames in result["frames"].items():
        hdf5_key = _CAM_HDF5_KEY.get(cam, f"{cam}_rgb")
        obs_grp.create_dataset(
            hdf5_key,
            data=frames[:T_actions],   # (T, H, W, 3) uint8
            compression="gzip", compression_opts=4,
            chunks=(1, frames.shape[1], frames.shape[2], 3),
        )

    # Proprio — trim to T_actions
    for pkey, arr in result["proprio"].items():
        if pkey == "object":
            hdf5_key = "object"
        else:
            hdf5_key = pkey
        obs_grp.create_dataset(
            hdf5_key,
            data=arr[:T_actions],
            compression="gzip", compression_opts=4,
        )

    # Copy any obs keys we didn't re-render (e.g. object states if not in proprio_out)
    if "obs" in src_demo:
        src_obs = src_demo["obs"]
        _rendered_obs = set(obs_grp.keys())
        for k in src_obs.keys():
            if k not in _rendered_obs:
                obs_grp.create_dataset(k, data=src_obs[k][:T_actions],
                                       compression="gzip", compression_opts=4)


# ── Per-file processing ────────────────────────────────────────────────────────

def process_file(
    src_path: Path,
    dst_path: Path,
    resolution: int,
    cameras: list[str],
    dry_run: bool = False,
    verbose: bool = True,
) -> bool:
    """
    Re-render all demos in src_path and write to dst_path.
    Returns True on success.
    """
    if dst_path.exists():
        print(f"  [skip] {dst_path.name} already exists")
        return True

    if dry_run:
        print(f"  [dry]  {src_path.name} → {dst_path.name}")
        return True

    dst_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        with h5py.File(src_path, "r") as src:
            env_args_str = src.attrs.get("env_args", "{}")
            env_args = json.loads(env_args_str) if isinstance(env_args_str, str) else dict(env_args_str)
            env_name = src.attrs.get("env_name", "")

            demo_keys = sorted([k for k in src["data"].keys() if k.startswith("demo_")])
            n_demos = len(demo_keys)

            if verbose:
                print(f"  {src_path.name}: {n_demos} demos → {dst_path.name}")

            # Build environment once per file (same task = same env)
            env = make_env(env_args, resolution, cameras)

            with h5py.File(dst_path, "w") as dst:
                # Copy top-level attrs
                for k, v in src.attrs.items():
                    dst.attrs[k] = v
                # Update env_args with new resolution
                env_args_out = dict(env_args)
                env_args_out["camera_heights"] = resolution
                env_args_out["camera_widths"]  = resolution
                dst.attrs["env_args"] = json.dumps(env_args_out)

                data_grp = dst.require_group("data")
                # Copy mask if present
                if "mask" in src:
                    src.copy("mask", dst)

                t0 = time.time()
                for i, demo_key in enumerate(demo_keys):
                    src_demo = src["data"][demo_key]
                    actions  = src_demo["actions"][:]
                    states   = src_demo["states"][:]

                    init_state = states[0]

                    result = replay_demo(env, actions, init_state, cameras, resolution)

                    write_demo(data_grp, demo_key, actions, states, result, src_demo)

                    if verbose and (i % 5 == 0 or i == n_demos - 1):
                        elapsed = time.time() - t0
                        rate = (i + 1) / elapsed
                        eta = (n_demos - i - 1) / max(rate, 1e-6)
                        print(f"    {i+1:3d}/{n_demos}  {elapsed:.0f}s elapsed  ETA {eta:.0f}s")

            env.close()
        return True

    except Exception as e:
        print(f"  [ERROR] {src_path.name}: {e}")
        traceback.print_exc()
        if dst_path.exists():
            dst_path.unlink()  # remove partial output
        return False


# ── Parallel processing ────────────────────────────────────────────────────────

def _worker(args):
    src, dst, resolution, cameras = args
    return process_file(src, dst, resolution, cameras, dry_run=False, verbose=False)


def process_directory(
    input_dir: Path,
    output_dir: Path,
    resolution: int,
    cameras: list[str],
    workers: int,
    dry_run: bool,
):
    hdf5_files = sorted(input_dir.glob("*.hdf5"))
    if not hdf5_files:
        raise FileNotFoundError(f"No .hdf5 files found in {input_dir}")

    print(f"Found {len(hdf5_files)} task files in {input_dir}")
    print(f"Output dir: {output_dir}  resolution: {resolution}px  cameras: {cameras}")

    if dry_run:
        for src in hdf5_files:
            dst = output_dir / src.name
            process_file(src, dst, resolution, cameras, dry_run=True)
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (src, output_dir / src.name, resolution, cameras)
        for src in hdf5_files
    ]

    if workers > 1:
        from multiprocessing import Pool
        with Pool(processes=workers) as pool:
            results = pool.map(_worker, tasks)
    else:
        results = [process_file(src, dst, resolution, cameras) for src, dst, _, _ in tasks]

    n_ok  = sum(results)
    n_err = len(results) - n_ok
    print(f"\nDone: {n_ok}/{len(results)} files OK, {n_err} errors.")


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Re-render LIBERO-100 demos at higher resolution.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Input: single file or directory
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input",     type=Path, help="Single source .hdf5 file")
    src.add_argument("--input_dir", type=Path, help="Directory of .hdf5 files (LIBERO-100 root)")

    # Output
    p.add_argument("--output",      type=Path, default=None,
                   help="Output .hdf5 path (required with --input)")
    p.add_argument("--output_dir",  type=Path, default=None,
                   help="Output directory (required with --input_dir)")

    p.add_argument("--resolution", type=int, default=256,
                   help="Output image resolution in pixels (square). Default: 256. "
                        "For DINOv2: 224 → 16×16=256 patches, 256 → 18×18=324 patches.")
    p.add_argument("--cameras", nargs="+",
                   default=["agentview", "eye_in_hand"],
                   choices=["agentview", "eye_in_hand", "frontview"],
                   help="Cameras to render. Default: agentview eye_in_hand")
    p.add_argument("--workers", type=int, default=1,
                   help="Number of parallel worker processes (one env per worker). "
                        "Default 1. Set >1 only if you have multiple GPUs or CPUs "
                        "with enough VRAM.")
    p.add_argument("--dry_run", action="store_true",
                   help="Print what would be done without actually rendering.")
    p.add_argument("--gpu", type=int, default=0,
                   help="GPU device ID for MuJoCo offscreen rendering. Default: 0.")

    args = p.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    if args.input is not None:
        if args.output is None:
            p.error("--output required with --input")
        process_file(
            args.input, args.output,
            resolution=args.resolution,
            cameras=args.cameras,
            dry_run=args.dry_run,
        )
    else:
        if args.output_dir is None:
            p.error("--output_dir required with --input_dir")
        process_directory(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            resolution=args.resolution,
            cameras=args.cameras,
            workers=args.workers,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
