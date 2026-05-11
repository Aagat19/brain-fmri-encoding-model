"""
dataset.py — brain imaging dataset/brain imaging dataset dataloader.

Key design decisions:
1. Split at image/sample level (not random row) to prevent leakage
2. Horizontal flip with LH/RH target swap (contralateral processing)
3. Returns noise ceiling per vertex for loss weighting
"""

import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.transforms.functional as TF

import config


def _worker_init_fn(worker_id: int):
    """Seed each DataLoader worker so augmentation is reproducible across runs."""
    np.random.seed(config.RANDOM_SEED + worker_id)


# ─── Single-subject brain imaging dataset dataset ───────────────────────────────────────────────

class BrainSubjectDataset(Dataset):
    """
    Loads fMRI responses and stimulus images for one brain imaging dataset subject.

    Args:
        subject_id  : int, 1–8
        split       : 'train' | 'val'
        augment     : bool (only applies to train split)
    """

    def __init__(self, subject_id: int, split: str = "train", augment: bool = True):
        super().__init__()
        self.subject_id = subject_id - 1   # 0-indexed for embedding lookup
        self.split      = split
        self.augment    = augment and (split == "train")

        subj_dir = os.path.join(config.DATA_DIR, f"subj0{subject_id}")

        # ── Load fMRI responses ──────────────────────────────────────────────
        # Shape: (N_images, N_vertices)
        self.lh_fmri = np.load(os.path.join(subj_dir, "training_split", "training_fmri", "lh_training_fmri.npy"))
        self.rh_fmri = np.load(os.path.join(subj_dir, "training_split", "training_fmri", "rh_training_fmri.npy"))

        # ── Load image file paths ────────────────────────────────────────────
        img_dir = os.path.join(subj_dir, "training_split", "training_images")
        all_imgs = sorted(os.listdir(img_dir))
        self.img_paths = [os.path.join(img_dir, f) for f in all_imgs]

        # ── Load noise ceilings ─────────────────────────────────────────────
        # NC per vertex; clamp to [0.01, 1] to avoid division by zero
        nc_lh_path = os.path.join(subj_dir, "roi_masks", "lh.noise_ceiling.npy")
        nc_rh_path = os.path.join(subj_dir, "roi_masks", "rh.noise_ceiling.npy")
        if os.path.exists(nc_lh_path):
            self.nc_lh = np.clip(np.load(nc_lh_path), 0.01, 1.0).astype(np.float32)
            self.nc_rh = np.clip(np.load(nc_rh_path), 0.01, 1.0).astype(np.float32)
        else:
            # Fallback: uniform weights (no NC available)
            self.nc_lh = np.ones(self.lh_fmri.shape[1], dtype=np.float32)
            self.nc_rh = np.ones(self.rh_fmri.shape[1], dtype=np.float32)

        # ── Train/val split at image level ───────────────────────────────
        # Split at image/sample level to avoid leakage.
        # Some images are shown to multiple subjects; mixing rows
        # naively would put the same image in both train and val.
        N = len(self.img_paths)
        all_ids = np.arange(N)
        train_ids, val_ids = train_test_split(
            all_ids, test_size=config.VAL_SPLIT, random_state=config.RANDOM_SEED
        )
        self.indices = train_ids if split == "train" else val_ids

        # ── Transforms ───────────────────────────────────────────────────────
        self.base_transform = T.Compose([
            T.Resize(config.IMG_SIZE),
            T.CenterCrop(config.IMG_SIZE),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        self.color_jitter = T.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05
        )

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        real_idx = self.indices[idx]

        # ── Load image ───────────────────────────────────────────────────────
        img = Image.open(self.img_paths[real_idx]).convert("RGB")
        lh  = self.lh_fmri[real_idx].astype(np.float32)
        rh  = self.rh_fmri[real_idx].astype(np.float32)

        # ── Augmentation ─────────────────────────────────────────────────────
        if self.augment:
            # Color jitter (doesn't affect brain targets)
            if config.USE_COLOR_JITTER and torch.rand(1).item() > 0.5:
                img = self.color_jitter(img)

            # Horizontal flip WITH LH/RH swap
            # Rationale: visual cortex is contralateral — left field → right hemi
            # Flipping the image swaps left/right visual field → must swap targets
            if config.USE_HFLIP and torch.rand(1).item() > 0.5:
                img = TF.hflip(img)
                if config.USE_FLIP_SWAP:
                    lh, rh = rh, lh   # swap hemispheres to match flipped image

        img = self.base_transform(img)

        return {
            "image"     : img,                               # [3, H, W]
            "lh_fmri"   : torch.from_numpy(lh),             # [N_lh_vertices]
            "rh_fmri"   : torch.from_numpy(rh),             # [N_rh_vertices]
            "subject_id": self.subject_id,                   # int (0-indexed)
            "nc_lh"     : torch.from_numpy(self.nc_lh),     # [N_lh_vertices]
            "nc_rh"     : torch.from_numpy(self.nc_rh),     # [N_rh_vertices]
        }


# ─── Multi-subject combined dataset ───────────────────────────────────────────

class MultiSubjectDataset(Dataset):
    """
    Combines data from all subjects into one dataset.
    Each sample carries a subject_id so the model can condition on it.
    """

    def __init__(self, subjects: list, split: str = "train", augment: bool = True):
        self.datasets = [
            BrainSubjectDataset(s, split=split, augment=augment) for s in subjects
        ]
        # Build flat index: (dataset_idx, local_idx)
        self.index = []
        for d_idx, ds in enumerate(self.datasets):
            for i in range(len(ds)):
                self.index.append((d_idx, i))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        d_idx, local_idx = self.index[idx]
        return self.datasets[d_idx][local_idx]


# ─── DataLoader factory ───────────────────────────────────────────────────────

def get_dataloaders(subjects=None, batch_size=None):
    """Returns (train_loader, val_loader) for given subjects."""
    if subjects is None:
        subjects = list(range(1, config.NUM_SUBJECTS + 1))
    if batch_size is None:
        batch_size = config.BATCH_SIZE

    train_ds = MultiSubjectDataset(subjects, split="train", augment=True)
    val_ds   = MultiSubjectDataset(subjects, split="val",   augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True,
        worker_init_fn=_worker_init_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
        worker_init_fn=_worker_init_fn,
    )
    return train_loader, val_loader


if __name__ == "__main__":
    # Quick sanity check
    ds = BrainSubjectDataset(subject_id=1, split="train")
    sample = ds[0]
    print("Image shape :", sample["image"].shape)
    print("LH fMRI shape:", sample["lh_fmri"].shape)
    print("RH fMRI shape:", sample["rh_fmri"].shape)
    print("Subject ID  :", sample["subject_id"])
    print("NC LH shape :", sample["nc_lh"].shape)
    print("Train size  :", len(ds))
