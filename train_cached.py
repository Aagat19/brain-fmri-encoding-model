"""
train_cached.py — Train MLP decoder on pre-extracted DINOv2 features.

Requires: python extract_features.py (run first)

This trains ONLY the MLP decoder on cached features.
~50x faster than train.py because no DINOv2 forward pass per epoch.
Expect ~2-5 min per epoch on CPU.

Run: python train_cached.py
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import torchvision.transforms.functional as TF

import config
from model import SubjectConditionedMLP
from utils import nc_weighted_mse, compute_lh_rh_scores, plot_training_curves, seed_everything


# ─── Cached Feature Dataset ──────────────────────────────────────────────────

def _find_max_vertices(subjects):
    """Scan all subjects to find the max LH and RH vertex counts."""
    max_lh, max_rh = 0, 0
    for sid in subjects:
        subj_dir = os.path.join(config.DATA_DIR, f"subj0{sid}")
        lh = np.load(os.path.join(subj_dir, "training_split", "training_fmri", "lh_training_fmri.npy"))
        rh = np.load(os.path.join(subj_dir, "training_split", "training_fmri", "rh_training_fmri.npy"))
        max_lh = max(max_lh, lh.shape[1])
        max_rh = max(max_rh, rh.shape[1])
    return max_lh, max_rh

# Global max vertex counts (computed once)
MAX_LH, MAX_RH = _find_max_vertices(range(1, config.NUM_SUBJECTS + 1))
print(f"Max vertices — LH: {MAX_LH}, RH: {MAX_RH}")


def _pad(arr, target_len, val=0.0):
    """Pad 1D array to target_len."""
    if len(arr) >= target_len:
        return arr[:target_len]
    return np.pad(arr, (0, target_len - len(arr)), constant_values=val)


def _pad2d(arr, target_cols, val=0.0):
    """Pad 2D array columns to target_cols."""
    if arr.shape[1] >= target_cols:
        return arr[:, :target_cols]
    pad_width = ((0, 0), (0, target_cols - arr.shape[1]))
    return np.pad(arr, pad_width, constant_values=val)


class CachedFeatureDataset(Dataset):
    """Loads pre-extracted features + fMRI targets, padded to uniform size."""

    def __init__(self, subject_id, split="train", augment=True):
        self.subject_id = subject_id - 1  # 0-indexed
        self.augment = augment and (split == "train")

        subj_dir = os.path.join(config.DATA_DIR, f"subj0{subject_id}")

        # Load cached DINOv2 features
        cache_file = os.path.join(subj_dir, "cached_features", f"{config.BACKBONE}_features.npy")
        self.features = np.load(cache_file).astype(np.float32)  # [N, 1536]

        # Load fMRI and pad to max vertex count
        lh_raw = np.load(os.path.join(subj_dir, "training_split", "training_fmri", "lh_training_fmri.npy"))
        rh_raw = np.load(os.path.join(subj_dir, "training_split", "training_fmri", "rh_training_fmri.npy"))
        self.n_lh_real = lh_raw.shape[1]  # actual vertex count for this subject
        self.n_rh_real = rh_raw.shape[1]
        self.lh_fmri = _pad2d(lh_raw, MAX_LH)
        self.rh_fmri = _pad2d(rh_raw, MAX_RH)

        # Load noise ceilings and pad
        nc_lh_path = os.path.join(subj_dir, "roi_masks", "lh.noise_ceiling.npy")
        if os.path.exists(nc_lh_path):
            nc_lh_raw = np.clip(np.load(nc_lh_path), 0.01, 1.0).astype(np.float32)
            nc_rh_raw = np.clip(np.load(os.path.join(subj_dir, "roi_masks", "rh.noise_ceiling.npy")), 0.01, 1.0).astype(np.float32)
        else:
            nc_lh_raw = np.ones(self.n_lh_real, dtype=np.float32)
            nc_rh_raw = np.ones(self.n_rh_real, dtype=np.float32)
        self.nc_lh = _pad(nc_lh_raw, MAX_LH, val=0.0)  # padded vertices get 0 weight
        self.nc_rh = _pad(nc_rh_raw, MAX_RH, val=0.0)

        # Validity masks (1 for real vertices, 0 for padded)
        self.mask_lh = np.zeros(MAX_LH, dtype=np.float32)
        self.mask_lh[:self.n_lh_real] = 1.0
        self.mask_rh = np.zeros(MAX_RH, dtype=np.float32)
        self.mask_rh[:self.n_rh_real] = 1.0

        # Split
        N = len(self.features)
        train_ids, val_ids = train_test_split(np.arange(N), test_size=config.VAL_SPLIT, random_state=config.RANDOM_SEED)
        self.indices = train_ids if split == "train" else val_ids

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]
        feat = self.features[real_idx]
        lh = self.lh_fmri[real_idx].astype(np.float32)
        rh = self.rh_fmri[real_idx].astype(np.float32)

        # NOTE: LH/RH swap is disabled in cached mode because hemispheres
        # have different vertex counts (19004 vs 20544). Swapping would
        # break batching. The flip augmentation is only effective with
        # the full pipeline (train.py) where images are actually flipped.

        return {
            "features": torch.from_numpy(feat),
            "lh_fmri": torch.from_numpy(lh),
            "rh_fmri": torch.from_numpy(rh),
            "subject_id": self.subject_id,
            "nc_lh": torch.from_numpy(self.nc_lh),
            "nc_rh": torch.from_numpy(self.nc_rh),
            "mask_lh": torch.from_numpy(self.mask_lh),
            "mask_rh": torch.from_numpy(self.mask_rh),
        }


class CachedMultiSubjectDataset(Dataset):
    def __init__(self, subjects, split="train", augment=True):
        self.datasets = [CachedFeatureDataset(s, split, augment) for s in subjects]
        self.index = []
        for d_idx, ds in enumerate(self.datasets):
            for i in range(len(ds)):
                self.index.append((d_idx, i))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        d_idx, local_idx = self.index[idx]
        return self.datasets[d_idx][local_idx]


# ─── Masked loss ──────────────────────────────────────────────────────────────

def masked_mse(pred, target, nc_weights, mask):
    """MSE loss that ignores padded vertices via mask."""
    if not config.USE_NC_LOSS_WEIGHT:
        diff = (pred - target) ** 2 * mask.unsqueeze(0)
        return diff.sum() / (mask.sum() * pred.shape[0] + 1e-8)
    w = nc_weights / (nc_weights.mean() + 1e-8)
    w = w.unsqueeze(0) * mask.unsqueeze(0)
    loss = ((pred - target) ** 2 * w).sum() / (mask.sum() * pred.shape[0] + 1e-8)
    return loss


# ─── Training ────────────────────────────────────────────────────────────────

def run_epoch(model, loader, device, is_train=True, optimizer=None):
    model.train() if is_train else model.eval()
    total_loss = 0.0
    n_batches = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in loader:
            features = batch["features"].to(device)
            lh_target = batch["lh_fmri"].to(device)
            rh_target = batch["rh_fmri"].to(device)
            subject_ids = batch["subject_id"].to(device)
            nc_lh_mean = batch["nc_lh"].to(device).mean(dim=0)
            nc_rh_mean = batch["nc_rh"].to(device).mean(dim=0)
            mask_lh = batch["mask_lh"].to(device).mean(dim=0)
            mask_rh = batch["mask_rh"].to(device).mean(dim=0)

            lh_pred, rh_pred = model(features, subject_ids)

            loss = (masked_mse(lh_pred, lh_target, nc_lh_mean, mask_lh) +
                    masked_mse(rh_pred, rh_target, nc_rh_mean, mask_rh)) / 2

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(n_batches, 1)


def eval_subject_score(model, subject_id, device):
    """Evaluate on a single subject's val set (avoids OOM from all-subject concat)."""
    ds = CachedFeatureDataset(subject_id, split="val", augment=False)
    loader = DataLoader(ds, batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0)

    lh_preds, rh_preds, lh_tgts, rh_tgts = [], [], [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            features = batch["features"].to(device)
            sids = batch["subject_id"].to(device)
            lh_pred, rh_pred = model(features, sids)
            # Only keep real (non-padded) vertices
            n_lh_real = ds.n_lh_real
            n_rh_real = ds.n_rh_real
            lh_preds.append(lh_pred[:, :n_lh_real].cpu().numpy())
            rh_preds.append(rh_pred[:, :n_rh_real].cpu().numpy())
            lh_tgts.append(batch["lh_fmri"][:, :n_lh_real].numpy())
            rh_tgts.append(batch["rh_fmri"][:, :n_rh_real].numpy())

    nc_lh = ds.nc_lh[:n_lh_real]
    nc_rh = ds.nc_rh[:n_rh_real]
    lh_s, rh_s, comb = compute_lh_rh_scores(
        np.concatenate(lh_preds), np.concatenate(lh_tgts), nc_lh,
        np.concatenate(rh_preds), np.concatenate(rh_tgts), nc_rh)
    return lh_s, rh_s, comb


def eval_all_subjects(model, device):
    """Mean score across all subjects."""
    scores = []
    for sid in range(1, config.NUM_SUBJECTS + 1):
        _, _, comb = eval_subject_score(model, sid, device)
        scores.append(comb)
    return np.mean(scores)


def train_cached():
    seed_everything(config.RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    subjects = list(range(1, config.NUM_SUBJECTS + 1))

    print("Loading cached features...")
    train_ds = CachedMultiSubjectDataset(subjects, split="train", augment=True)
    print(f"Train: {len(train_ds)}")

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(
        CachedMultiSubjectDataset(subjects, split="val", augment=False),
        batch_size=config.BATCH_SIZE, shuffle=False, num_workers=0)

    # Get vertex counts (padded max)
    n_lh = MAX_LH
    n_rh = MAX_RH
    print(f"LH vertices: {n_lh} | RH vertices: {n_rh}")

    # MLP decoder only (no backbone!)
    model = SubjectConditionedMLP(n_lh, n_rh).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {n_params:,}")

    optimizer = AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.EPOCHS)

    best_val_score = -1.0
    patience_count = 0
    train_losses, val_scores = [], []

    print(f"\n{'='*60}")
    print(f"Training MLP Decoder (cached features) | {config.EPOCHS} epochs")
    print(f"{'='*60}\n")

    for epoch in range(1, config.EPOCHS + 1):
        t0 = time.time()

        train_loss = run_epoch(model, train_loader, device, True, optimizer)
        val_loss = run_epoch(model, val_loader, device, False)
        scheduler.step()

        train_losses.append(train_loss)

        # Compute full val score every 5 epochs (or first/last) to save time
        if epoch % 5 == 0 or epoch == 1 or epoch == config.EPOCHS:
            val_comb = eval_all_subjects(model, device)
            val_scores.append(val_comb)

            marker = ""
            if val_comb > best_val_score:
                best_val_score = val_comb
                patience_count = 0
                torch.save({
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "opt_state": optimizer.state_dict(),
                    "val_score": val_comb,
                    "config": {"backbone": config.BACKBONE, "n_lh": n_lh, "n_rh": n_rh},
                    "cached_training": True,
                }, os.path.join(config.CHECKPOINT_DIR, "best_model.pt"))
                marker = " (new best)"
            else:
                patience_count += 1

            elapsed = time.time() - t0
            print(f"Epoch {epoch:3d}/{config.EPOCHS} | Train: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | Val Score: {val_comb:.4f} | "
                  f"{elapsed:.1f}s{marker}")
        else:
            elapsed = time.time() - t0
            print(f"Epoch {epoch:3d}/{config.EPOCHS} | Train: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | {elapsed:.1f}s")

        if patience_count >= config.PATIENCE:
            print(f"\nEarly stopping at epoch {epoch}")
            break

    print(f"\nBest validation score: {best_val_score:.4f}")
    plot_training_curves(train_losses, val_scores,
                         save_path=os.path.join(config.OUTPUT_DIR, "training_curves.png"))
    return best_val_score


if __name__ == "__main__":
    train_cached()
