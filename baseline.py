"""
baseline.py — AlexNet + Ridge Regression baseline.

Reproduces the organiser baseline:
  frozen AlexNet features → per-vertex ridge regression → fMRI predictions

Run: python baseline.py

Simple frozen features + ridge regression for comparison.
"""

import os
import numpy as np
import torch
import torchvision.models as tvm
import torchvision.transforms as T
from PIL import Image
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import config
from utils import compute_lh_rh_scores


# ─── Feature extractor ────────────────────────────────────────────────────────

class AlexNetExtractor:
    """Extract features from frozen AlexNet (avgpool output, dim=9216)."""

    def __init__(self, device="cpu"):
        self.device = device
        alexnet = tvm.alexnet(weights=tvm.AlexNet_Weights.IMAGENET1K_V1)
        # Use up to avgpool
        self.model = torch.nn.Sequential(*list(alexnet.children())[:-1])
        self.model.eval().to(device)

        self.transform = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    @torch.no_grad()
    def extract(self, img_paths: list) -> np.ndarray:
        features = []
        for path in tqdm(img_paths, desc="Extracting AlexNet features"):
            img = Image.open(path).convert("RGB")
            img = self.transform(img).unsqueeze(0).to(self.device)
            feat = self.model(img).flatten().cpu().numpy()
            features.append(feat)
        return np.stack(features)   # [N, 9216]


# ─── Per-subject baseline ─────────────────────────────────────────────────────

def run_baseline_subject(subject_id: int, device="cpu"):
    """
    Run AlexNet + Ridge Regression for one subject.
    Returns (lh_score, rh_score, combined_score).
    """
    print(f"\n{'='*50}")
    print(f"Running baseline for Subject {subject_id}")

    subj_dir = os.path.join(config.DATA_DIR, f"subj0{subject_id}")
    img_dir  = os.path.join(subj_dir, "training_split", "training_images")

    # Load fMRI
    lh_fmri = np.load(os.path.join(subj_dir, "training_split", "training_fmri", "lh_training_fmri.npy"))
    rh_fmri = np.load(os.path.join(subj_dir, "training_split", "training_fmri", "rh_training_fmri.npy"))

    # Load NC
    nc_lh_path = os.path.join(subj_dir, "roi_masks", "lh.noise_ceiling.npy")
    nc_rh_path = os.path.join(subj_dir, "roi_masks", "rh.noise_ceiling.npy")
    nc_lh = np.clip(np.load(nc_lh_path), 0.01, 1.0) if os.path.exists(nc_lh_path) else np.ones(lh_fmri.shape[1])
    nc_rh = np.clip(np.load(nc_rh_path), 0.01, 1.0) if os.path.exists(nc_rh_path) else np.ones(rh_fmri.shape[1])

    # Image paths
    img_paths = sorted([os.path.join(img_dir, f) for f in os.listdir(img_dir)])
    N = len(img_paths)

    # Split at image/sample level to avoid leakage
    all_ids = np.arange(N)
    train_ids, val_ids = train_test_split(all_ids, test_size=config.VAL_SPLIT, random_state=config.RANDOM_SEED)

    # Extract features
    extractor = AlexNetExtractor(device=device)
    all_features = extractor.extract(img_paths)   # [N, 9216]

    X_train, X_val = all_features[train_ids], all_features[val_ids]
    lh_train, lh_val = lh_fmri[train_ids], lh_fmri[val_ids]
    rh_train, rh_val = rh_fmri[train_ids], rh_fmri[val_ids]

    # Ridge regression per hemisphere
    print("Fitting Ridge Regression (LH)...")
    ridge_lh = Ridge(alpha=50000)
    ridge_lh.fit(X_train, lh_train)
    lh_pred = ridge_lh.predict(X_val)

    print("Fitting Ridge Regression (RH)...")
    ridge_rh = Ridge(alpha=50000)
    ridge_rh.fit(X_train, rh_train)
    rh_pred = ridge_rh.predict(X_val)

    lh_score, rh_score, combined = compute_lh_rh_scores(
        lh_pred, lh_val, nc_lh,
        rh_pred, rh_val, nc_rh
    )

    print(f"Subject {subject_id}: LH={lh_score:.4f} | RH={rh_score:.4f} | Combined={combined:.4f}")
    return lh_score, rh_score, combined


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    all_scores = []
    for sid in range(1, config.NUM_SUBJECTS + 1):
        try:
            lh, rh, comb = run_baseline_subject(sid, device=device)
            all_scores.append(comb)
        except Exception as e:
            print(f"Skipping subject {sid}: {e}")

    if all_scores:
        print(f"\nBaseline — Mean Combined Score: {np.mean(all_scores):.4f}")
        print(f"(Organiser reported ~0.40 on full test set)")
