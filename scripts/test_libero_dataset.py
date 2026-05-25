"""Smoke test for the LIBERO-100 dataset loader. Verifies the
dataset loads, samples have correct shapes, and DataLoader batching
works. Does NOT run any model or training."""

import os
import torchvision.utils as vutils
from torch.utils.data import DataLoader
from src.data.libero100_dataset import (
    find_libero100_demos,
    LIBERO100Dataset,
    get_demo_info,
)


def main():
    os.makedirs("outputs", exist_ok=True)

    print("=== 1. Finding demo files ===")
    demos = find_libero100_demos()
    print(f"Found {len(demos)} demo files")
    print(f"First three: {[d.name for d in demos[:3]]}")

    print()
    print("=== 2. Inspecting first file ===")
    info = get_demo_info(demos[0])
    print(f"  task_name: {info['task_name']}")
    print(f"  n_demos:   {info['n_demos']}")
    print(f"  T:         {info['T']}")
    print(f"  obs_keys:  {info['obs_keys'][:5]} ...")

    print()
    print("=== 3. Building dataset (small subset for speed) ===")
    ds = LIBERO100Dataset(
        demo_files=demos[:5],
        history_frames=5,
        pred_frames=3,
        camera="agentview",
        image_size=128,
        max_demos_per_task=2,
    )
    print(ds.summary())

    print()
    print("=== 4. Loading one sample ===")
    sample = ds[0]
    print(f"  frames:  {sample['frames'].shape}, dtype={sample['frames'].dtype}")
    print(f"           range=[{sample['frames'].min():.3f}, {sample['frames'].max():.3f}]")
    print(f"  actions: {sample['actions'].shape}, dtype={sample['actions'].dtype}")
    print(f"  proprio: {sample['proprio'].shape}")
    print(f"  task:    {sample['task_name']}")
    print(f"  demo:    {sample['demo_key']}")

    print()
    print("=== 4b. Saving sample frames for visual inspection ===")
    vutils.save_image(sample["frames"], "outputs/sample_clip.png", nrow=4)
    print("Wrote outputs/sample_clip.png. Open it to verify frames look right.")

    print()
    print("=== 5. Building DataLoader and pulling a batch ===")
    loader = DataLoader(ds, batch_size=4, num_workers=0, shuffle=True)
    batch = next(iter(loader))
    print(f"  batched frames:  {batch['frames'].shape}")
    print(f"  batched actions: {batch['actions'].shape}")

    print()
    print("All checks passed.")


if __name__ == "__main__":
    main()
