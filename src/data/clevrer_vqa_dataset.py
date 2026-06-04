"""
clevrer_vqa_dataset.py — Self-contained CLEVRER VQA dataset.

Reimplements CLEVRERSlotsVQADataset from C-JEPA's slotformer/clevrer_vqa/datasets/clevrer.py
with no dependency on the `nerv` library.

Requires:
  - CLEVRER question annotation JSON files (train/val/test).
    Download: http://clevrer.csail.mit.edu/
      Train:  http://data.csail.mit.edu/clevrer/questions/questions_train.json
      Val:    http://data.csail.mit.edu/clevrer/questions/questions_validation.json
      Test:   http://data.csail.mit.edu/clevrer/questions/questions_test.json
  - Pre-computed slot pickle: {split: {video_fn: array(T, N, C)}}
    T=128 for observed slots, T=160 for world-model rollout slots.

Usage:
    from src.data.clevrer_vqa_dataset import build_clevrer_vqa_datasets

    train_ds, val_ds = build_clevrer_vqa_datasets(
        data_root   = "data/clevrer",       # must contain questions/{train,validation,test}.json
        slots_pkl   = "clevrer_slots.pkl",  # {split: {video_fn: array(T, N, C)}}
        vocab_file  = "CLEVRER_vocab.json", # q_vocab + a_vocab dicts
    )
"""

from __future__ import annotations

import copy
import json
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# ── Vocabulary (fallback if vocab_file not found) ─────────────────────────────

_DEFAULT_Q_VOCAB = {
    "PAD": 0, "after": 1, "and": 2, "any": 3, "are": 4, "before": 5,
    "begins": 6, "between": 7, "blue": 8, "brown": 9, "collide": 10,
    "collides": 11, "colliding": 12, "collision": 13, "collisions": 14,
    "color": 15, "cube": 16, "cube's": 17, "cube,": 18, "cubes": 19,
    "cyan": 20, "cylinder": 21, "cylinder's": 22, "cylinder,": 23,
    "cylinders": 24, "ends": 25, "enter": 26, "entering": 27, "enters": 28,
    "entrance": 29, "event": 30, "exit": 31, "exiting": 32, "exits": 33,
    "first": 34, "following": 35, "for": 36, "gray": 37, "green": 38,
    "happen": 39, "how": 40, "if": 41, "is": 42, "last": 43, "many": 44,
    "material": 45, "metal": 46, "moving": 47, "next": 48, "not": 49,
    "object": 50, "object's": 51, "object,": 52, "objects": 53, "of": 54,
    "presence": 55, "purple": 56, "red": 57, "removed": 58, "removed,": 59,
    "responsible": 60, "rubber": 61, "scene": 62, "second": 63, "shape": 64,
    "sphere": 65, "sphere's": 66, "sphere,": 67, "spheres": 68, "stationary": 69,
    "that": 70, "the": 71, "there": 72, "to": 73, "video": 74, "what": 75,
    "when": 76, "which": 77, "will": 78, "with": 79, "without": 80, "yellow": 81,
}

_DEFAULT_A_VOCAB = {
    "PAD": 0, "0": 1, "1": 2, "2": 3, "3": 4, "4": 5, "5": 6,
    "blue": 7, "brown": 8, "cube": 9, "cyan": 10, "cylinder": 11,
    "gray": 12, "green": 13, "metal": 14, "no": 15, "purple": 16,
    "red": 17, "rubber": 18, "sphere": 19, "yellow": 20, "yes": 21,
}


# ── Dataset ───────────────────────────────────────────────────────────────────

class CLEVRERSlotsVQADataset(Dataset):
    """
    CLEVRER VQA dataset using pre-computed slot embeddings.

    Each item is either a descriptive (cls) or multiple-choice (mc) question paired
    with T=25 sampled frames' slot embeddings of shape (25, N, C).

    Args:
        questions_json: path to the per-split annotation JSON
                        (list of scene dicts with 'video_filename' and 'questions')
        video_slots:    {video_fn: ndarray(T, N, C)} — pre-computed slots for this split
        vocab_file:     path to vocabulary JSON (q_vocab + a_vocab dicts).
                        Defaults to C-JEPA's cache; falls back to built-in vocab.
        split:          "train" | "val" | "test"
        video_len:      length of each observed slot trajectory (default 128)
        n_sample_frames: number of frames to sample uniformly (default 25)
        max_question_len: max tokens for question text (default 20)
        max_choice_len: max tokens for choice text (default 12)
        shuffle_obj:    whether to permute slot order (not recommended for VideoSAUR)
    """

    Q_SUBTYPE2ID = {"descriptive": 0, "explanatory": 1, "predictive": 2, "counterfactual": 3}

    def __init__(
        self,
        questions_json:   str,
        video_slots:      dict,                    # {video_fn: ndarray(T, N, C)}
        vocab_file:       Optional[str] = None,
        split:            str  = "train",
        video_len:        int  = 128,
        n_sample_frames:  int  = 25,
        max_question_len: int  = 20,
        max_choice_len:   int  = 12,
        shuffle_obj:      bool = False,
    ):
        super().__init__()
        self.split            = split
        self.video_len        = video_len
        self.n_sample_frames  = n_sample_frames
        self.frame_offset     = video_len // n_sample_frames  # 5
        self.max_question_len = max_question_len
        self.max_choice_len   = max_choice_len
        self.shuffle_obj      = shuffle_obj
        self.video_slots      = video_slots

        # Load vocabulary
        if vocab_file and Path(vocab_file).exists():
            with open(vocab_file) as f:
                vocabs = json.load(f)
            self.q_vocab       = vocabs["q_vocab"]
            self.answer2label  = vocabs["a_vocab"]
        else:
            if vocab_file:
                print(f"[CLEVRERSlotsVQADataset] vocab_file not found: {vocab_file}, "
                      f"using built-in vocab.")
            self.q_vocab      = _DEFAULT_Q_VOCAB
            self.answer2label = _DEFAULT_A_VOCAB
        self.label2answer = {v: k for k, v in self.answer2label.items()}

        # Parse question/answer pairs
        with open(questions_json) as f:
            json_data = json.load(f)
        self.cls_questions, self.mc_questions = self._parse_questions(json_data)

        n_cls = len(self.cls_questions)
        n_mc  = len(self.mc_questions)
        print(f"[CLEVRERSlotsVQADataset] {split}: {n_cls} descriptive + {n_mc} MC questions")

    # ── Text tokenization ────────────────────────────────────────────────────

    def _tokenize(self, text: str, pad_len: int):
        tokens = [self.q_vocab.get(w, 0)
                  for w in text.lower().replace("?", "").split() if w]
        pad_mask = np.ones(pad_len, dtype=bool)
        pad_mask[:len(tokens)] = False
        tokens += [0] * (pad_len - len(tokens))
        return np.array(tokens[:pad_len], dtype=np.int32), pad_mask

    # ── Question parsing ─────────────────────────────────────────────────────

    def _parse_questions(self, json_data):
        cls_qs, mc_qs = [], []
        for scene in json_data:
            for q in scene["questions"]:
                base = {
                    "scene_index":    scene["scene_index"],
                    "video_filename": scene["video_filename"],
                    "question_id":    q["question_id"],
                    "q_subtype":      self.Q_SUBTYPE2ID[q["question_type"]],
                }
                if q["question_type"] == "descriptive":
                    # Pad choice space with zeros so token length matches MC
                    q_tokens, q_pad = self._tokenize(
                        q["question"], self.max_question_len + self.max_choice_len)
                    base.update({"q_tokens": q_tokens, "q_pad_mask": q_pad})
                    base["a_label"] = int(self.answer2label.get(
                        q.get("answer", ""), 0))
                    cls_qs.append(base)
                else:
                    q_tokens, q_pad = self._tokenize(q["question"], self.max_question_len)
                    base.update({"q_tokens": q_tokens, "q_pad_mask": q_pad})
                    base["c_tokens"], base["c_pad_mask"] = [], []
                    base["choice_id"], base["c_label"]   = [], []
                    for ch in q.get("choices", []):
                        ct, cp = self._tokenize(ch["choice"], self.max_choice_len)
                        base["c_tokens"].append(ct)
                        base["c_pad_mask"].append(cp)
                        base["choice_id"].append(ch["choice_id"])
                        if "answer" in ch:
                            base["c_label"].append(ch["answer"] == "correct")
                        else:
                            base["c_label"].append(True)  # test set: assume correct
                    mc_qs.append(base)
        return cls_qs, mc_qs

    # ── Slot retrieval ───────────────────────────────────────────────────────

    def _get_slots(self, video_fn: str, start_idx: int, q_subtype: int) -> torch.Tensor:
        """Return (n_sample_frames, N, C) slot tensor."""
        embs = self.video_slots[video_fn]   # (T, N, C)
        # Predictive questions use later frames if world-model rollout is available
        if q_subtype == 2 and embs.shape[0] > 150:
            start_idx += (embs.shape[0] - self.video_len)
        indices = np.array([start_idx + n * self.frame_offset
                            for n in range(self.n_sample_frames)])
        embs = embs[indices]               # (n_sample_frames, N, C)
        if self.shuffle_obj:
            perm = np.random.permutation(embs.shape[1])
            embs = embs[:, perm]
        return torch.from_numpy(embs.astype(np.float32))

    def _sample_start_idx(self, video_fn: str) -> int:
        max_start = self.video_len - (self.n_sample_frames - 1) * self.frame_offset
        return int(np.random.randint(0, max(1, max_start)))

    # ── __getitem__ ──────────────────────────────────────────────────────────

    def __len__(self):
        return len(self.cls_questions) + len(self.mc_questions)

    def __getitem__(self, idx: int) -> dict:
        if idx < len(self.cls_questions):
            q   = copy.deepcopy(self.cls_questions[idx])
            q_type = 0
        else:
            q   = copy.deepcopy(self.mc_questions[idx - len(self.cls_questions)])
            q_type = 1

        video_fn  = q["video_filename"]
        start_idx = self._sample_start_idx(video_fn)

        d = {
            "scene_index": q["scene_index"],
            "question_id": q["question_id"],
            "q_subtype":   q["q_subtype"],
            "q_type":      q_type,
        }

        if q_type == 0:
            d["q_tokens"]    = q["q_tokens"]
            d["q_pad_mask"]  = q["q_pad_mask"]
            d["a_label"]     = q["a_label"]
        else:
            # Concatenate question tokens + choice tokens for each choice
            d["q_tokens"]    = np.stack([
                np.concatenate([q["q_tokens"], ct])
                for ct in q["c_tokens"]
            ])                                            # (n_choices, L)
            d["q_pad_mask"]  = np.stack([
                np.concatenate([q["q_pad_mask"], cp])
                for cp in q["c_pad_mask"]
            ])
            d["a_label"]     = np.array(q["c_label"], dtype=np.int32)
            d["mc_flag"]     = np.zeros(len(q["c_label"]), dtype=np.int32)
            d["mc_choice_id"]= np.array(q["choice_id"], dtype=np.int32)

        # Get slot embeddings
        if video_fn in self.video_slots:
            d["video_emb"] = self._get_slots(video_fn, start_idx, q["q_subtype"])
        else:
            # Missing video: random embedding as fallback
            n_slots = next(iter(self.video_slots.values())).shape[1]
            d_slot  = next(iter(self.video_slots.values())).shape[2]
            d["video_emb"] = torch.zeros(self.n_sample_frames, n_slots, d_slot)

        d["start_idx"] = start_idx
        return d


# ── Collate function ──────────────────────────────────────────────────────────

def clevrer_collate_fn(list_data: list[dict]) -> dict:
    """
    Separate cls and mc questions into two sub-batches.

    Returns dict with:
        cls_video_emb:  (B1, T, N, C)
        cls_q_tokens:   (B1, L)
        cls_q_pad_mask: (B1, L)
        cls_label:      (B1,)

        mc_video_emb:   (B2, T, N, C)
        mc_q_tokens:    (Bn, L)   concatenated choices
        mc_q_pad_mask:  (Bn, L)
        mc_label:       (Bn,)
        mc_flag:        (Bn,)     e.g. [0,0,0,1,1,1,1,2,2,...]
        mc_choice_id:   (Bn,)
        mc_subtype:     (B2,)
    """
    cls_data = [d for d in list_data if d["q_type"] == 0]
    mc_data  = [d for d in list_data if d["q_type"] == 1]

    def _np_stack(arrays):
        return np.stack(arrays, axis=0)

    def _np_concat(arrays):
        return np.concatenate(arrays, axis=0)

    # Build mc_flag: offset each question's zero-flag by its batch index
    num_mc  = len(mc_data)
    mc_flag = _np_concat([mc_data[i]["mc_flag"] + i for i in range(num_mc)]) \
              if num_mc else np.array([], dtype=np.int32)

    batch = {
        "scene_index":   torch.tensor(_np_stack([d["scene_index"] for d in list_data])),
        "question_id":   torch.tensor(_np_stack([d["question_id"] for d in list_data])),
        # cls
        "cls_q_tokens":   torch.tensor(_np_stack([d["q_tokens"]   for d in cls_data]))
                          if cls_data else torch.zeros(0, dtype=torch.long),
        "cls_q_pad_mask": torch.tensor(_np_stack([d["q_pad_mask"] for d in cls_data])).bool()
                          if cls_data else torch.zeros(0, dtype=torch.bool),
        "cls_label":      torch.tensor(_np_stack([d["a_label"]    for d in cls_data]))
                          if cls_data else torch.zeros(0, dtype=torch.long),
        # mc
        "mc_subtype":     torch.tensor(_np_stack([d["q_subtype"] for d in mc_data]))
                          if mc_data else torch.zeros(0, dtype=torch.long),
        "mc_q_tokens":    torch.tensor(_np_concat([d["q_tokens"]   for d in mc_data]))
                          if mc_data else torch.zeros(0, dtype=torch.long),
        "mc_q_pad_mask":  torch.tensor(_np_concat([d["q_pad_mask"] for d in mc_data])).bool()
                          if mc_data else torch.zeros(0, dtype=torch.bool),
        "mc_label":       torch.tensor(_np_concat([d["a_label"]    for d in mc_data])).float()
                          if mc_data else torch.zeros(0),
        "mc_flag":        torch.tensor(mc_flag),
        "mc_choice_id":   torch.tensor(_np_concat([d["mc_choice_id"] for d in mc_data]))
                          if mc_data else torch.zeros(0, dtype=torch.long),
    }

    if cls_data and "video_emb" in cls_data[0]:
        batch["cls_video_emb"] = torch.stack([d["video_emb"] for d in cls_data])
    if mc_data and "video_emb" in mc_data[0]:
        batch["mc_video_emb"]  = torch.stack([d["video_emb"] for d in mc_data])

    return batch


# ── Factory ───────────────────────────────────────────────────────────────────

def build_clevrer_vqa_datasets(
    data_root:        str,
    slots_pkl:        str,
    vocab_file:       Optional[str] = None,
    n_sample_frames:  int  = 25,
    max_question_len: int  = 20,
    max_choice_len:   int  = 12,
    video_len:        int  = 128,
    shuffle_obj:      bool = False,
    test_only:        bool = False,
) -> tuple:
    """
    Build train/val or test CLEVRER VQA datasets from pre-computed slots.

    Args:
        data_root:   directory containing questions/{train,validation,test}.json
        slots_pkl:   path to pickle file: {split: {video_fn: array(T, N, C)}}
                     split keys: "train", "val", "test"
        vocab_file:  path to CLEVRER_vocab.json; defaults to C-JEPA's cache
        test_only:   if True, return only test_dataset

    Returns:
        (train_ds, val_ds) or test_ds
    """
    root = Path(data_root)

    # Default vocab_file from C-JEPA path
    if vocab_file is None:
        cjepa_vocab = Path(__file__).parents[3] / "cjepa" / "src" / "third_party" / \
                      "slotformer" / "clevrer_vqa" / "datasets" / "cache" / "CLEVRER_vocab.json"
        if cjepa_vocab.exists():
            vocab_file = str(cjepa_vocab)

    # Load pre-computed slots
    print(f"[build_clevrer_vqa_datasets] Loading slots from {slots_pkl} …")
    with open(slots_pkl, "rb") as f:
        all_slots = pickle.load(f)

    kw = dict(
        vocab_file       = vocab_file,
        n_sample_frames  = n_sample_frames,
        max_question_len = max_question_len,
        max_choice_len   = max_choice_len,
        video_len        = video_len,
        shuffle_obj      = shuffle_obj,
    )

    if test_only:
        test_json = root / "questions" / "test.json"
        # Some CLEVRER downloads use 'questions_test.json' at root level
        if not test_json.exists():
            test_json = root / "questions_test.json"
        return CLEVRERSlotsVQADataset(
            str(test_json), all_slots.get("test", all_slots), split="test", **kw)

    train_json = root / "questions" / "train.json"
    val_json   = root / "questions" / "validation.json"
    # Handle alternate naming
    if not train_json.exists():
        train_json = root / "questions_train.json"
    if not val_json.exists():
        val_json = root / "questions_validation.json"

    train_ds = CLEVRERSlotsVQADataset(
        str(train_json), all_slots["train"], split="train", **kw)
    val_ds = CLEVRERSlotsVQADataset(
        str(val_json), all_slots["val"], split="val", **kw)

    return train_ds, val_ds


def make_clevrer_vqa_dataloaders(
    data_root:     str,
    slots_pkl:     str,
    vocab_file:    Optional[str] = None,
    batch_size:    int = 128,
    num_workers:   int = 4,
    **kwargs,
) -> tuple[DataLoader, DataLoader]:
    """Return (train_loader, val_loader)."""
    train_ds, val_ds = build_clevrer_vqa_datasets(
        data_root=data_root, slots_pkl=slots_pkl, vocab_file=vocab_file, **kwargs)
    kw = dict(
        collate_fn   = clevrer_collate_fn,
        num_workers  = num_workers,
        pin_memory   = True,
        drop_last    = False,
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  **kw)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **kw)
    return train_loader, val_loader
