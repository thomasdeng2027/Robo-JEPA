#!/usr/bin/env python3
"""
extract_clevrer_frames.py — pre-extract CLEVRER mp4 frames to JPEG files.

Converts all mp4 videos to per-frame JPEG images so the training dataset
can do fast random-access loading instead of slow mp4 seeking.

Usage:
    python scripts/extract_clevrer_frames.py \
        --clevrer data/clevrer \
        --out     data/clevrer_frames \
        --size    196 \
        --workers 16

Output layout:
    data/clevrer_frames/
        video_train/
            video_00001/
                frame_000000.jpg
                frame_000001.jpg
                ...
        video_validation/
            video_10001/
                frame_000000.jpg
                ...

After extraction, set data.frames_root in your config (or pass --frames to train script).
Typical: 10k train videos × ~125 frames × 196×196 ≈ ~15GB JPEG on disk.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np


def extract_video(args: tuple[Path, Path, int]) -> tuple[str, int]:
    """Extract all frames of one video. Returns (video_path, n_frames)."""
    video_path, out_dir, size = args
    out_dir.mkdir(parents=True, exist_ok=True)

    # Skip if already extracted (check first frame exists)
    if (out_dir / "frame_000000.jpg").exists():
        cap = cv2.VideoCapture(str(video_path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return str(video_path), n

    cap = cv2.VideoCapture(str(video_path))
    n_frames = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Resize
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if size > 0 and (frame_rgb.shape[0] != size or frame_rgb.shape[1] != size):
            frame_rgb = cv2.resize(frame_rgb, (size, size), interpolation=cv2.INTER_LINEAR)
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        out_path = out_dir / f"frame_{n_frames:06d}.jpg"
        cv2.imwrite(str(out_path), frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        n_frames += 1
    cap.release()
    return str(video_path), n_frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clevrer",  required=True, help="CLEVRER root — either video_train/+video_validation/ layout or batched video_XXXXX-YYYYY/ layout")
    parser.add_argument("--out",      required=True, help="Output directory for extracted frames")
    parser.add_argument("--size",     type=int, default=196, help="Resize frames to this square (0=no resize)")
    parser.add_argument("--workers",  type=int, default=16, help="Parallel worker processes")
    parser.add_argument("--split",    default="both", choices=["train", "val", "both"])
    args = parser.parse_args()

    clevrer = Path(args.clevrer)
    out_root = Path(args.out)

    train_dir = clevrer / "video_train"
    val_dir   = clevrer / "video_validation"

    if train_dir.exists() or val_dir.exists():
        # Standard layout: video_train/ and video_validation/
        split_map: list[tuple[Path, str]] = []
        if args.split in ("train", "both") and train_dir.exists():
            split_map.append((train_dir, "video_train"))
        if args.split in ("val", "both") and val_dir.exists():
            split_map.append((val_dir, "video_validation"))
        all_mp4s: list[tuple[Path, str]] = []
        for src_dir, dst_split in split_map:
            for mp4 in sorted(src_dir.glob("*.mp4")):
                all_mp4s.append((mp4, dst_split))
    else:
        # Batched layout: video_XXXXX-YYYYY/video_ZZZZZ.mp4
        # Split by video ID: <=10000 → train, >10000 → val
        all_mp4s = []
        for mp4 in sorted(clevrer.glob("**/*.mp4")):
            try:
                vid_id = int(mp4.stem.split("_")[-1])
            except ValueError:
                continue
            if args.split in ("train", "both") and vid_id <= 10000:
                all_mp4s.append((mp4, "video_train"))
            elif args.split in ("val", "both") and vid_id > 10000:
                all_mp4s.append((mp4, "video_validation"))

    tasks = []
    for mp4, dst_split in all_mp4s:
        out_dir = out_root / dst_split / mp4.stem
        tasks.append((mp4, out_dir, args.size))

    print(f"Extracting {len(tasks)} videos with {args.workers} workers …")

    done = 0
    total_frames = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(extract_video, t): t for t in tasks}
        for fut in as_completed(futs):
            try:
                path, n = fut.result()
                total_frames += n
                done += 1
                if done % 500 == 0 or done == len(tasks):
                    print(f"  {done}/{len(tasks)} videos  ({total_frames:,} frames total)")
            except Exception as e:
                print(f"  ERROR {futs[fut][0]}: {e}")

    print(f"\nDone. {done} videos, {total_frames:,} frames → {out_root}")
    print(f"Disk usage: {_dir_size_gb(out_root):.1f} GB")


def _dir_size_gb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return total / 1e9


if __name__ == "__main__":
    main()
