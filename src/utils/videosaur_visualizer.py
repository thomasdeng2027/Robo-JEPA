"""
videosaur_visualizer.py — visualization utilities for VideoSAUR training.

Saves slot masks, attention overlays, prediction comparisons, and animated GIFs
to outputs/videosaur_runs/<run_id>/ during training validation passes.

Usage:
    viz = VideoSAURVisualizer(run_dir=Path("outputs/videosaur_runs/run_001"),
                               num_slots=7, patch_h=16, patch_w=16, image_size=224)
    viz.save_slot_masks(frames, attn, step=1000)
    viz.save_gif(frames, attn, step=1000)
    viz.save_prediction_comparison(frames, pred_feats, target_feats, step=1000, offset_k=1)
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import imageio
import numpy as np
import seaborn as sns
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


class VideoSAURVisualizer:
    """
    Handles all visualization output for a training run.

    Args:
        run_dir:    root directory for this run's outputs
        num_slots:  N
        patch_h:    patch grid height (e.g. 16 for 224px / patch14)
        patch_w:    patch grid width
        image_size: frame pixel size
        palette:    seaborn palette name for slot colors
    """

    def __init__(
        self,
        run_dir:    Path,
        num_slots:  int,
        patch_h:    int,
        patch_w:    int,
        image_size: int = 224,
        palette:    str = "deep",
    ):
        self.run_dir    = Path(run_dir)
        self.num_slots  = num_slots
        self.patch_h    = patch_h
        self.patch_w    = patch_w
        self.image_size = image_size

        self.run_dir.mkdir(parents=True, exist_ok=True)

        raw_palette = sns.color_palette(palette, num_slots)
        self.slot_colors = np.array(raw_palette, dtype=np.float32)  # (N, 3) [0,1]

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _attn_to_seg(self, attn: np.ndarray, H: int, W: int) -> np.ndarray:
        """
        Bilinear upsample each slot's attention to full resolution, then argmax.
        attn: (N, P) float — raw attention weights
        Returns: (H, W) int — pixel slot assignment
        """
        N = attn.shape[0]
        attn_2d = attn.reshape(N, self.patch_h, self.patch_w)  # (N, H_p, W_p)
        upsampled = np.stack([
            cv2.resize(attn_2d[n], (W, H), interpolation=cv2.INTER_LINEAR)
            for n in range(N)
        ])  # (N, H, W)
        return upsampled.argmax(axis=0)  # (H, W)

    def _overlay_seg(
        self, frame: np.ndarray, seg: np.ndarray, alpha: float = 0.55
    ) -> np.ndarray:
        """frame: (H,W,3), seg: (H,W) int → (H,W,3) blended"""
        color_map = self.slot_colors[seg]
        return np.clip((1 - alpha) * frame + alpha * color_map, 0, 1)

    def _slot_attention_overlay(
        self, frame: np.ndarray, attn_1slot: np.ndarray,
        color: np.ndarray, H: int, W: int, alpha: float = 0.75,
    ) -> np.ndarray:
        """attn_1slot: (H_p, W_p) — one slot's attention, bilinear upsampled."""
        a = cv2.resize(attn_1slot, (W, H), interpolation=cv2.INTER_LINEAR)
        a = (a - a.min()) / (a.max() - a.min() + 1e-8)
        colored = a[..., None] * color[None, None, :]
        return np.clip((1 - alpha) * frame + alpha * colored, 0, 1)

    def _pca_feats_to_rgb(
        self, feats: np.ndarray, pca=None
    ) -> tuple[np.ndarray, object]:
        """
        Project (P, D) features to (P, 3) RGB via PCA.
        If pca is None, fit on these feats. Returns (rgb, fitted_pca).
        """
        from sklearn.decomposition import PCA
        if pca is None:
            pca = PCA(n_components=3)
            pca.fit(feats)
        projected = pca.transform(feats)            # (P, 3)
        # Normalize each component to [0,1]
        lo = projected.min(axis=0, keepdims=True)
        hi = projected.max(axis=0, keepdims=True)
        rgb = (projected - lo) / (hi - lo + 1e-8)  # (P, 3)
        return rgb, pca

    def _frames_np(self, frames: torch.Tensor) -> np.ndarray:
        """frames: (T, 3, H, W) → (T, H, W, 3) float [0,1], undoing ImageNet normalization."""
        t = frames.cpu().float()
        mean = t.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std  = t.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        t = (t * std + mean).clamp(0.0, 1.0)
        return t.permute(0, 2, 3, 1).numpy()

    def _attn_np(self, attn: torch.Tensor) -> np.ndarray:
        """attn: (T, N, P) → numpy"""
        return attn.cpu().numpy()

    # ── Public API ────────────────────────────────────────────────────────────

    def save_slot_masks(
        self,
        frames:  torch.Tensor,  # (T, 3, H, W)
        attn:    torch.Tensor,  # (T, N, P)
        step:    int,
        tag:     str   = "val",
        alpha:   float = 0.55,
    ) -> Path:
        """
        Save a PNG grid:
          Row 0: original frames
          Row 1: segmentation mask (smooth VideoSAUR-style)
          Rows 2..N+1: per-slot attention in slot color
        """
        frames_np = self._frames_np(frames)
        attn_np   = self._attn_np(attn)
        T = frames.shape[0]
        N = self.num_slots
        H, W = frames_np.shape[1:3]

        n_rows = 2 + N
        fig, axes = plt.subplots(n_rows, T, figsize=(T * 2.2, n_rows * 2.2), squeeze=False)
        fig.patch.set_facecolor("#1a1a1a")

        for t in range(T):
            # Row 0: frame
            axes[0][t].imshow(frames_np[t])
            axes[0][t].set_title(f"t={t}", fontsize=6, color="white", pad=2)
            _clean_ax(axes[0][t])

            # Row 1: segmentation mask
            seg     = self._attn_to_seg(attn_np[t], H, W)
            overlay = self._overlay_seg(frames_np[t], seg, alpha)
            axes[1][t].imshow(overlay)
            _clean_ax(axes[1][t])

            # Rows 2..N+1: per-slot
            attn_2d = attn_np[t].reshape(N, self.patch_h, self.patch_w)
            for n in range(N):
                img = self._slot_attention_overlay(
                    frames_np[t], attn_2d[n], self.slot_colors[n], H, W, alpha=0.75,
                )
                axes[2 + n][t].imshow(img)
                _clean_ax(axes[2 + n][t],
                          border_color=self.slot_colors[n], lw=1.5)

        axes[0][0].set_ylabel("frame",    fontsize=7, color="white",
                               rotation=0, labelpad=40, va="center")
        axes[1][0].set_ylabel("seg mask", fontsize=7, color="white",
                               rotation=0, labelpad=40, va="center")

        # Legend
        patches = [mpatches.Patch(color=self.slot_colors[n], label=f"slot {n}")
                   for n in range(N)]
        axes[1][T - 1].legend(handles=patches, fontsize=5, loc="upper right",
                               framealpha=0.5, ncol=1, labelcolor="white",
                               facecolor="#333333", edgecolor="none")
        for n in range(N):
            axes[2 + n][0].set_ylabel(
                f"slot {n}", fontsize=6, rotation=0,
                labelpad=40, va="center", color=self.slot_colors[n],
            )
        for row in axes:
            for ax in row:
                ax.set_facecolor("#1a1a1a")

        plt.tight_layout(pad=0.3)
        out = self.run_dir / f"step{step:07d}_slot_masks_{tag}.png"
        fig.savefig(out, dpi=100, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        return out

    def save_prediction_comparison(
        self,
        frames:       torch.Tensor,  # (T, 3, H, W)
        pred_feats:   torch.Tensor,  # (T, P, feat_dim) — model predictions
        target_feats: torch.Tensor,  # (T, P, feat_dim) — DINOv2 targets
        step:         int,
        offset_k:     int,
        tag:          str = "val",
    ) -> Path:
        """
        Visualize prediction quality via PCA-projected feature maps.
        Side-by-side: original frame | target PCA | predicted PCA | error map.
        """
        frames_np = self._frames_np(frames)  # (T, H, W, 3)
        T = frames.shape[0]
        H, W = frames_np.shape[1:3]

        pred_np   = pred_feats.cpu().float().numpy()    # (T, P, D)
        target_np = target_feats.cpu().float().numpy()  # (T, P, D)

        fig, axes = plt.subplots(T, 4, figsize=(10, T * 2.5), squeeze=False)
        fig.suptitle(f"Prediction offset k={offset_k} | step={step}",
                     fontsize=8, color="white")
        fig.patch.set_facecolor("#1a1a1a")

        # Fit PCA on target at t=0 to keep colorspace consistent
        pca = None
        for t in range(T):
            target_rgb, pca = self._pca_feats_to_rgb(target_np[t], pca)
            pred_rgb,   _   = self._pca_feats_to_rgb(pred_np[t],   pca)

            target_img = target_rgb.reshape(self.patch_h, self.patch_w, 3)
            pred_img   = pred_rgb.reshape(self.patch_h, self.patch_w, 3)

            # Upsample to frame resolution
            target_img = cv2.resize(target_img, (W, H), interpolation=cv2.INTER_LINEAR)
            pred_img   = cv2.resize(pred_img,   (W, H), interpolation=cv2.INTER_LINEAR)

            # Error map (L2 distance per patch, upsampled)
            err = np.linalg.norm(target_np[t] - pred_np[t], axis=-1)  # (P,)
            err = err.reshape(self.patch_h, self.patch_w)
            err = (err - err.min()) / (err.max() - err.min() + 1e-8)
            err_img = cv2.resize(err, (W, H), interpolation=cv2.INTER_LINEAR)

            axes[t][0].imshow(frames_np[t])
            axes[t][0].set_title("frame", fontsize=6, color="white")
            axes[t][1].imshow(np.clip(target_img, 0, 1))
            axes[t][1].set_title("target (PCA)", fontsize=6, color="white")
            axes[t][2].imshow(np.clip(pred_img, 0, 1))
            axes[t][2].set_title(f"pred (k={offset_k})", fontsize=6, color="white")
            axes[t][3].imshow(err_img, cmap="hot", vmin=0, vmax=1)
            axes[t][3].set_title("error", fontsize=6, color="white")
            for ax in axes[t]:
                _clean_ax(ax)
                ax.set_facecolor("#1a1a1a")

        plt.tight_layout(pad=0.3)
        out = self.run_dir / f"step{step:07d}_pred_k{offset_k}_{tag}.png"
        fig.savefig(out, dpi=100, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        return out

    def _hungarian_match_slots(
        self, attn_t: np.ndarray, attn_prev: np.ndarray
    ) -> np.ndarray:
        """
        Reorder slots in attn_t to best match attn_prev via Hungarian algorithm.
        attn_t, attn_prev: (N, P)
        Returns permuted attn_t: (N, P)
        """
        from scipy.optimize import linear_sum_assignment
        # Cost = negative dot product (higher overlap = lower cost)
        cost = -(attn_prev @ attn_t.T)  # (N, N)
        _, col_ind = linear_sum_assignment(cost)
        return attn_t[col_ind]

    def save_gif(
        self,
        frames: torch.Tensor,  # (T, 3, H, W)
        attn:   torch.Tensor,  # (T, N, P)
        step:   int,
        tag:    str   = "val",
        fps:    int   = 12,
        alpha:  float = 0.55,
    ) -> Path:
        """
        Save animated GIF showing segmentation mask overlay over time.
        Hungarian matching keeps slot colors consistent across frames.
        """
        frames_np = self._frames_np(frames)
        attn_np   = self._attn_np(attn)
        T = frames.shape[0]
        H, W = frames_np.shape[1:3]

        gif_frames = []
        prev_attn = None
        for t in range(T):
            a = attn_np[t]  # (N, P)
            if prev_attn is not None:
                a = self._hungarian_match_slots(a, prev_attn)
            prev_attn = a
            seg     = self._attn_to_seg(a, H, W)
            overlay = self._overlay_seg(frames_np[t], seg, alpha)
            img_uint8 = (overlay * 255).astype(np.uint8)
            gif_frames.append(img_uint8)

        out = self.run_dir / f"step{step:07d}_slot_gif_{tag}.gif"
        imageio.mimsave(str(out), gif_frames, fps=fps, loop=0)
        return out


# ── Axis helpers ──────────────────────────────────────────────────────────────

def _clean_ax(ax, border_color=None, lw: float = 1.5):
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        if border_color is not None:
            spine.set_visible(True)
            spine.set_edgecolor(border_color)
            spine.set_linewidth(lw)
        else:
            spine.set_visible(False)
