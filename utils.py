"""
utils.py — Evaluation metrics, reproducibility utilities, and plotting.
"""

import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import os
import config


# ─── Reproducibility ───────────────────────────────────────────────────────────

def seed_everything(seed: int = 42):
    """Set all random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"All seeds set to {seed}")


# ─── Core Metric ──────────────────────────────────────────────────────────────

def pearson_correlation(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """
    Compute per-vertex Pearson correlation between predictions and targets.

    Args:
        pred   : [N_samples, N_vertices]
        target : [N_samples, N_vertices]
    Returns:
        corr   : [N_vertices] — correlation per vertex
    """
    # Vectorized Pearson r across samples dimension
    pred_z   = pred   - pred.mean(axis=0, keepdims=True)
    target_z = target - target.mean(axis=0, keepdims=True)

    num = (pred_z * target_z).sum(axis=0)
    denom = np.sqrt((pred_z**2).sum(axis=0) * (target_z**2).sum(axis=0)) + 1e-8

    return num / denom   # [N_vertices]


def noise_normalized_correlation(
    pred: np.ndarray,
    target: np.ndarray,
    noise_ceiling: np.ndarray
) -> float:
    """
    Official metric: mean(R(G,P)^2 / NC)

    Computes per-vertex Pearson R, squares it, and divides by the noise ceiling.
    Without noise ceiling files, NC defaults to 1.0 so this returns raw mean R^2.

    Args:
        pred          : [N_samples, N_vertices]
        target        : [N_samples, N_vertices]
        noise_ceiling : [N_vertices] — per-vertex NC values

    Returns:
        score : float (higher = better)
    """
    r = pearson_correlation(pred, target)      # [N_vertices]
    r2 = r ** 2                                # squared correlation
    nc_score = r2 / np.clip(noise_ceiling, 0.01, 1.0)  # normalize by NC
    return float(np.mean(nc_score))

def compute_lh_rh_scores(
    lh_pred, lh_target, lh_nc,
    rh_pred, rh_target, rh_nc
):
    """Returns (lh_score, rh_score, combined_score)."""
    lh_score = noise_normalized_correlation(lh_pred, lh_target, lh_nc)
    rh_score = noise_normalized_correlation(rh_pred, rh_target, rh_nc)
    return lh_score, rh_score, (lh_score + rh_score) / 2


# ─── NC-Weighted Loss ─────────────────────────────────────────────────────────

def nc_weighted_mse(pred, target, nc_weights):
    """
    MSE loss weighted by per-vertex noise ceiling.

    Args:
        pred       : [B, N_vertices]
        target     : [B, N_vertices]
        nc_weights : [N_vertices] — reused across batch

    Why: Vertices with low NC are inherently unpredictable (noisy measurements).
    Weighting by NC focuses model capacity on reliably measurable vertices.
    """
    if not config.USE_NC_LOSS_WEIGHT:
        return torch.nn.functional.mse_loss(pred, target)

    # Normalize weights so mean = 1 (preserves loss scale)
    w = nc_weights / (nc_weights.mean() + 1e-8)        # [N_vertices]
    w = w.unsqueeze(0)                                  # [1, N_vertices]
    loss = ((pred - target) ** 2 * w).mean()
    return loss


# ─── ROI-level Analysis ───────────────────────────────────────────────────────

def compute_roi_scores(
    pred: np.ndarray,
    target: np.ndarray,
    nc: np.ndarray,
    roi_indices: dict,
    hemisphere: str
) -> dict:
    """
    Compute noise-normalised correlation per ROI.

    Args:
        pred        : [N_samples, N_vertices]
        target      : [N_samples, N_vertices]
        nc          : [N_vertices]
        roi_indices : {roi_name: np.array of vertex indices}
        hemisphere  : 'lh' or 'rh'

    Returns:
        scores : {roi_name: float}
    """
    scores = {}
    for roi_name, indices in roi_indices.items():
        if len(indices) == 0:
            continue
        roi_pred   = pred[:, indices]
        roi_target = target[:, indices]
        roi_nc     = nc[indices]
        scores[f"{hemisphere}_{roi_name}"] = noise_normalized_correlation(
            roi_pred, roi_target, roi_nc
        )
    return scores


# ─── Plotting ─────────────────────────────────────────────────────────────────

def plot_training_curves(train_losses, val_scores, save_path=None):
    """Plot training loss and validation score curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(train_losses, color="#4C72B0", linewidth=2)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE Loss")
    ax1.set_title("Training Loss")
    ax1.grid(True, alpha=0.3)

    ax2.plot(val_scores, color="#DD8452", linewidth=2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Noise-Normalised Correlation")
    ax2.set_title("Validation Score (Official Metric)")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved training curves to {save_path}")
    plt.show()


def plot_roi_comparison(baseline_scores: dict, model_scores: dict, save_path=None):
    """Bar chart comparing baseline vs model across ROIs."""
    rois = list(model_scores.keys())
    x = np.arange(len(rois))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 5))
    bars1 = ax.bar(x - width/2, [baseline_scores.get(r, 0) for r in rois],
                   width, label="AlexNet Baseline", color="#4C72B0", alpha=0.8)
    bars2 = ax.bar(x + width/2, [model_scores.get(r, 0) for r in rois],
                   width, label="DINOv2 (Ours)", color="#DD8452", alpha=0.8)

    ax.set_xlabel("ROI")
    ax.set_ylabel("Noise-Normalised Correlation")
    ax.set_title("Per-ROI Performance: Baseline vs DINOv2")
    ax.set_xticks(x)
    ax.set_xticklabels(rois, rotation=45, ha="right")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved ROI comparison to {save_path}")
    plt.show()


def plot_ablation_table(results: dict, save_path=None):
    """Plot ablation results as a horizontal bar chart."""
    names  = list(results.keys())
    scores = list(results.values())

    colors = ["#DD8452" if "DINOv2 Full (Ours)" in n else "#4C72B0" for n in names]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(names, scores, color=colors, alpha=0.85, edgecolor="white")
    ax.set_xlabel("Noise-Normalised Correlation (Combined LH+RH)")
    ax.set_title("Ablation Study")
    ax.set_xlim(0, max(scores) * 1.15)
    for bar, score in zip(bars, scores):
        ax.text(score + 0.002, bar.get_y() + bar.get_height()/2,
                f"{score:.4f}", va="center", fontsize=9)
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved ablation plot to {save_path}")
    plt.show()
