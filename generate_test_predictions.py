"""
generate_test_predictions.py

Trains DINOv2 + Ridge on the FULL training set (no validation holdout)
and generates predictions for the test images in the competition format.

Output: outputs/test_predictions/subj0X/lh_pred_test.npy and rh_pred_test.npy
"""

import os
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.linear_model import Ridge
from tqdm import tqdm
import config


def extract_test_features(subj_dir, dino, transform, device="cpu"):
    """Extract DINOv2 features for test images."""
    test_img_dir = os.path.join(subj_dir, "test_split", "test_images")
    cache_dir = os.path.join(subj_dir, "cached_features")
    cache_file = os.path.join(cache_dir, f"{config.BACKBONE}_test_features.npy")

    if os.path.exists(cache_file):
        feats = np.load(cache_file)
        print(f"  Test features cached: {feats.shape}")
        return feats

    os.makedirs(cache_dir, exist_ok=True)
    img_files = sorted(os.listdir(test_img_dir))
    print(f"  Extracting test features for {len(img_files)} images...")

    batch_size = 16
    all_features = []
    for i in tqdm(range(0, len(img_files), batch_size), desc="  test"):
        batch_files = img_files[i:i+batch_size]
        batch_imgs = []
        for f in batch_files:
            img = Image.open(os.path.join(test_img_dir, f)).convert("RGB")
            batch_imgs.append(transform(img))

        batch_tensor = torch.stack(batch_imgs).to(device)
        with torch.no_grad():
            out = dino.forward_features(batch_tensor)
            cls_token = out["x_norm_clstoken"]
            patch_mean = out["x_norm_patchtokens"].mean(dim=1)
            features = torch.cat([cls_token, patch_mean], dim=-1)
        all_features.append(features.numpy())

    all_features = np.concatenate(all_features, axis=0)
    np.save(cache_file, all_features)
    print(f"  Saved test features: {all_features.shape}")
    return all_features


def main():
    device = "cpu"

    # Load DINOv2 once
    print("Loading DINOv2 backbone...")
    dino = torch.hub.load("facebookresearch/dinov2", config.BACKBONE, pretrained=True)
    dino.eval().to(device)

    transform = T.Compose([
        T.Resize(config.IMG_SIZE),
        T.CenterCrop(config.IMG_SIZE),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    pred_dir = "outputs/test_predictions"
    os.makedirs(pred_dir, exist_ok=True)

    for sid in range(1, config.NUM_SUBJECTS + 1):
        subj = f"subj0{sid}"
        subj_dir = os.path.join(config.DATA_DIR, subj)
        print(f"\n{'='*50}")
        print(f"Processing {subj}")

        # Load ALL training features (no holdout)
        train_cache = os.path.join(subj_dir, "cached_features", f"{config.BACKBONE}_features.npy")
        x_train = np.load(train_cache).astype(np.float32)
        print(f"  Train features: {x_train.shape}")

        # Load ALL training fMRI
        lh_train = np.load(os.path.join(subj_dir, "training_split", "training_fmri", "lh_training_fmri.npy"))
        rh_train = np.load(os.path.join(subj_dir, "training_split", "training_fmri", "rh_training_fmri.npy"))
        print(f"  Train fMRI: LH={lh_train.shape}, RH={rh_train.shape}")

        # Extract test features
        x_test = extract_test_features(subj_dir, dino, transform, device)

        # Train Ridge on FULL training set
        print(f"  Fitting Ridge (LH: {lh_train.shape[1]} vertices)...")
        ridge_lh = Ridge(alpha=60000)
        ridge_lh.fit(x_train, lh_train)
        lh_pred = ridge_lh.predict(x_test)

        print(f"  Fitting Ridge (RH: {rh_train.shape[1]} vertices)...")
        ridge_rh = Ridge(alpha=60000)
        ridge_rh.fit(x_train, rh_train)
        rh_pred = ridge_rh.predict(x_test)

        # Save predictions
        subj_pred_dir = os.path.join(pred_dir, subj)
        os.makedirs(subj_pred_dir, exist_ok=True)
        np.save(os.path.join(subj_pred_dir, "lh_pred_test.npy"), lh_pred.astype(np.float32))
        np.save(os.path.join(subj_pred_dir, "rh_pred_test.npy"), rh_pred.astype(np.float32))
        print(f"  Saved: LH={lh_pred.shape}, RH={rh_pred.shape}")

    print(f"\nAll predictions saved to {pred_dir}/")
    print("These files can be submitted to the competition evaluation server.")


if __name__ == "__main__":
    main()
