"""
libero_vqa_dataset.py — Task-match VQA dataset for LIBERO-100.

Evaluation question: given a slot trajectory, which task is being performed?

Each sample is a multiple-choice question:
  - Slot trajectory (T, N, C) from VideoSAUR
  - K candidate task descriptions (tokenized)
  - One correct description, K-1 distractors

This reuses the ALOE MC head from clevrer_aloe.py and the same collate_fn pattern.
The output format is identical to CLEVRERSlotsVQADataset (mc-only), so train_libero_vqa.py
can share most code with train_clevrer_vqa.py.

Slot cache layout (from scripts/extract_slots.py):
    slot_cache_dir/
        {task_name}/
            demo_0_slots.npy   (T, N, D) float32
            demo_1_slots.npy
            ...

Usage:
    from src.data.libero_vqa_dataset import build_libero_vqa_datasets

    train_ds, val_ds = build_libero_vqa_datasets(
        slot_cache_dir = "slot_cache/libero100_videosaur",
        n_sample_frames = 10,
        n_distractors   = 3,   # K-1 wrong choices per question
        val_fraction    = 0.1,
    )
"""

from __future__ import annotations

import copy
import os
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# ── Vocabulary builder ────────────────────────────────────────────────────────

def build_libero_vocab(task_names: list[str]) -> dict[str, int]:
    """
    Build word-level vocabulary from LIBERO task descriptions.

    Task names use underscores: "pick_up_the_red_cup_and_place_it_on_the_plate"
    → split into words: ["pick", "up", "the", "red", "cup", "and", ...]

    Returns:
        {word: id, ..., "PAD": 0}
    """
    vocab = {"PAD": 0}
    idx   = 1
    for name in sorted(set(task_names)):
        for word in name.replace("_", " ").lower().split():
            if word not in vocab:
                vocab[word] = idx
                idx += 1
    return vocab


def tokenize_task(task_name: str, vocab: dict[str, int], max_len: int) -> tuple:
    """
    Tokenize a task_name (underscore-separated) to a fixed-length int array.

    Returns:
        tokens:   int32 array of shape (max_len,)
        pad_mask: bool array  of shape (max_len,)  — True = padding
    """
    words    = task_name.replace("_", " ").lower().split()
    ids      = [vocab.get(w, 0) for w in words]
    pad_mask = np.ones(max_len, dtype=bool)
    pad_mask[:len(ids)] = False
    ids      += [0] * (max_len - len(ids))
    return np.array(ids[:max_len], dtype=np.int32), pad_mask


# ── Dataset ───────────────────────────────────────────────────────────────────

class LiberoSlotsVQADataset(Dataset):
    """
    Task-matching VQA dataset for LIBERO-100.

    Each item is one MC question:
      - mc_video_emb:  (n_sample_frames, N, C)   slot trajectory
      - q_tokens:      (n_distractors+1, max_task_len) tokenized choices
      - q_pad_mask:    (n_distractors+1, max_task_len)
      - a_label:       (n_distractors+1,)  — one 1, rest 0
      - mc_flag:       (n_distractors+1,)  — all zeros (offset added in collate)
      - mc_choice_id:  (n_distractors+1,)
      - mc_subtype:    0 (task match)

    Args:
        trajectories:    list of dicts with keys "task_name", "slots_path"
        task_names:      full list of all task names (for distractors)
        vocab:           {word: id} vocabulary
        max_task_len:    max tokens per task description
        n_sample_frames: frames to uniformly sample from trajectory
        n_distractors:   number of incorrect task descriptions per question (K-1)
        seed:            RNG seed for distractor sampling
    """

    def __init__(
        self,
        trajectories:    list[dict],
        task_names:      list[str],
        vocab:           dict[str, int],
        max_task_len:    int  = 20,
        n_sample_frames: int  = 10,
        n_distractors:   int  = 3,
        num_slots:       int  = None,
        seed:            int  = 42,
    ):
        super().__init__()
        self.trajectories    = trajectories
        self.all_task_names  = sorted(set(task_names))
        self.vocab           = vocab
        self.max_task_len    = max_task_len
        self.n_sample_frames = n_sample_frames
        self.n_distractors   = n_distractors
        self.num_slots       = num_slots
        self._rng            = np.random.default_rng(seed)

    def __len__(self):
        return len(self.trajectories)

    def _sample_frames(self, slots: np.ndarray) -> np.ndarray:
        """Uniformly sample n_sample_frames indices from T-length trajectory."""
        T = slots.shape[0]
        if T >= self.n_sample_frames:
            indices = np.linspace(0, T - 1, self.n_sample_frames, dtype=int)
        else:
            indices = np.arange(T)
            # Repeat last frame to pad
            pad_idx = np.full(self.n_sample_frames - T, T - 1)
            indices = np.concatenate([indices, pad_idx])
        return slots[indices]  # (n_sample_frames, N, C)

    def __getitem__(self, idx: int) -> dict:
        traj      = self.trajectories[idx]
        task_name = traj["task_name"]

        # Load slots
        slots = np.load(traj["slots_path"])                 # (T, N, C)
        if self.num_slots is not None:
            slots = slots[:, :self.num_slots]               # truncate N if needed
        sampled = self._sample_frames(slots)                # (n_sample_frames, N, C)
        video_emb = torch.from_numpy(sampled.astype(np.float32))

        # Sample distractors (unique, different from correct task)
        other_tasks  = [t for t in self.all_task_names if t != task_name]
        distractor_names = self._rng.choice(
            other_tasks, size=min(self.n_distractors, len(other_tasks)), replace=False
        ).tolist()
        candidate_names = [task_name] + distractor_names    # correct first

        # Shuffle candidates so correct answer is at random position
        perm    = self._rng.permutation(len(candidate_names))
        candidates = [candidate_names[i] for i in perm]
        correct_pos = int(np.where(perm == 0)[0][0])

        # Tokenize
        q_tokens_list, q_pad_list = [], []
        for name in candidates:
            tok, pad = tokenize_task(name, self.vocab, self.max_task_len)
            q_tokens_list.append(tok)
            q_pad_list.append(pad)

        n = len(candidates)
        a_label = np.zeros(n, dtype=np.int32)
        a_label[correct_pos] = 1

        return {
            "video_emb":   video_emb,                                  # (T, N, C)
            "q_tokens":    np.stack(q_tokens_list),                    # (n, max_len)
            "q_pad_mask":  np.stack(q_pad_list),                       # (n, max_len)
            "a_label":     a_label,                                    # (n,)
            "mc_flag":     np.zeros(n, dtype=np.int32),
            "mc_choice_id":np.arange(n, dtype=np.int32),
            "mc_subtype":  np.int32(0),
            # metadata
            "task_name":   task_name,
            "scene_index": np.int32(idx),
            "question_id": np.int32(0),
        }


# ── Collate function ──────────────────────────────────────────────────────────

def libero_vqa_collate_fn(list_data: list[dict]) -> dict:
    """
    Collate batch of LiberoSlotsVQADataset items into ALOE-compatible dict.

    All items are MC questions (no cls head needed).
    mc_flag offsets identify which video embedding to use for each choice.
    """
    B = len(list_data)

    # mc_flag: offset each item's zeros by its batch index
    mc_flag = np.concatenate([list_data[i]["mc_flag"] + i for i in range(B)])

    batch = {
        "scene_index":  torch.tensor(np.stack([d["scene_index"] for d in list_data])),
        "question_id":  torch.tensor(np.stack([d["question_id"] for d in list_data])),
        # mc only
        "mc_video_emb": torch.stack([d["video_emb"] for d in list_data]),       # (B, T, N, C)
        "mc_q_tokens":  torch.tensor(np.concatenate([d["q_tokens"]   for d in list_data])),
        "mc_q_pad_mask":torch.tensor(np.concatenate([d["q_pad_mask"] for d in list_data])).bool(),
        "mc_label":     torch.tensor(np.concatenate([d["a_label"]    for d in list_data])).float(),
        "mc_flag":      torch.tensor(mc_flag),
        "mc_choice_id": torch.tensor(np.concatenate([d["mc_choice_id"] for d in list_data])),
        "mc_subtype":   torch.tensor(np.stack([d["mc_subtype"] for d in list_data])),
        # empty cls fields (model checks for zero-length tensors)
        "cls_q_tokens":  torch.zeros(0, dtype=torch.long),
        "cls_q_pad_mask":torch.zeros(0, dtype=torch.bool),
        "cls_label":     torch.zeros(0, dtype=torch.long),
        "cls_video_emb": torch.zeros(0, dtype=torch.float32),
    }
    return batch


# ── Discovery and splitting ───────────────────────────────────────────────────

def _discover_trajectories(slot_cache_dir: str | Path) -> list[dict]:
    """
    Walk slot_cache_dir and return list of:
        {"task_name": str, "slots_path": str}
    """
    root   = Path(slot_cache_dir)
    trajs  = []
    for task_dir in sorted(root.iterdir()):
        if not task_dir.is_dir():
            continue
        task_name = task_dir.name
        for npy_file in sorted(task_dir.glob("*_slots.npy")):
            trajs.append({"task_name": task_name, "slots_path": str(npy_file)})
    return trajs


def build_libero_vqa_datasets(
    slot_cache_dir:  str,
    n_sample_frames: int   = 10,
    n_distractors:   int   = 3,
    max_task_len:    int   = 20,
    val_fraction:    float = 0.1,
    num_slots:       int   = None,
    seed:            int   = 42,
) -> tuple[LiberoSlotsVQADataset, LiberoSlotsVQADataset]:
    """
    Build train/val task-match VQA datasets from a pre-extracted slot cache.

    Args:
        slot_cache_dir:  root of slot cache (from scripts/extract_slots.py)
        n_sample_frames: frames to uniformly sample per trajectory
        n_distractors:   wrong task descriptions per question (paper uses 3→4 choices)
        max_task_len:    max tokens for task description
        val_fraction:    fraction of trajectories per task held out for val
        seed:            RNG seed

    Returns:
        (train_dataset, val_dataset)
    """
    trajs      = _discover_trajectories(slot_cache_dir)
    task_names = sorted(set(t["task_name"] for t in trajs))

    if not trajs:
        raise FileNotFoundError(
            f"No slot .npy files found under {slot_cache_dir}. "
            "Run scripts/extract_slots.py first."
        )

    print(f"[build_libero_vqa_datasets] Found {len(trajs)} trajectories "
          f"across {len(task_names)} tasks")

    vocab = build_libero_vocab(task_names)
    print(f"[build_libero_vqa_datasets] Vocabulary size: {len(vocab)}")

    # Per-task stratified split
    rng = np.random.default_rng(seed)
    train_trajs, val_trajs = [], []
    from collections import defaultdict
    by_task = defaultdict(list)
    for t in trajs:
        by_task[t["task_name"]].append(t)

    for task, task_trajs in sorted(by_task.items()):
        n_val = max(1, int(len(task_trajs) * val_fraction))
        perm  = rng.permutation(len(task_trajs))
        val_trajs  += [task_trajs[i] for i in perm[:n_val]]
        train_trajs += [task_trajs[i] for i in perm[n_val:]]

    print(f"[build_libero_vqa_datasets] train={len(train_trajs)}, val={len(val_trajs)}")

    kw = dict(
        task_names      = task_names,
        vocab           = vocab,
        max_task_len    = max_task_len,
        n_sample_frames = n_sample_frames,
        n_distractors   = n_distractors,
        num_slots       = num_slots,
    )
    train_ds = LiberoSlotsVQADataset(train_trajs, seed=seed,     **kw)
    val_ds   = LiberoSlotsVQADataset(val_trajs,   seed=seed+1,   **kw)
    return train_ds, val_ds


def make_libero_vqa_dataloaders(
    slot_cache_dir: str,
    batch_size:     int = 64,
    num_workers:    int = 4,
    **kwargs,
) -> tuple[DataLoader, DataLoader]:
    """Return (train_loader, val_loader)."""
    train_ds, val_ds = build_libero_vqa_datasets(slot_cache_dir, **kwargs)
    kw = dict(collate_fn=libero_vqa_collate_fn, num_workers=num_workers,
              pin_memory=True, drop_last=False)
    return (DataLoader(train_ds, batch_size=batch_size, shuffle=True,  **kw),
            DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **kw))
