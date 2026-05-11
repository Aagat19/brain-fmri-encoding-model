"""
extract_features.py

Extracts and caches DINOv2 representations for the fMRI brain imaging dataset dataset.
Caching features allows for rapid training of downstream decoders without
requiring a full forward pass through the Vision Transformer.
"""

import os
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm
import time

import config


def extract_features():
    device = "cpu"
    print("Initializing DINOv2 backbone...")
    t0 = time.time()
    dino = torch.hub.load("facebookresearch/dinov2", config.BACKBONE, pretrained=True)
    dino.eval().to(device)
    print(f"Loaded in {time.time()-t0:.1f}s")

    transform = T.Compose([
        T.Resize(config.IMG_SIZE),
        T.CenterCrop(config.IMG_SIZE),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    for sid in range(1, config.NUM_SUBJECTS + 1):
        subj = f"subj0{sid}"
        img_dir = os.path.join(config.DATA_DIR, subj, "training_split", "training_images")
        cache_dir = os.path.join(config.DATA_DIR, subj, "cached_features")
        cache_file = os.path.join(cache_dir, f"{config.BACKBONE}_features.npy")

        if os.path.exists(cache_file):
            feat = np.load(cache_file)
            print(f"{subj}: Features already cached, shape: {feat.shape}")
            continue

        os.makedirs(cache_dir, exist_ok=True)
        img_files = sorted(os.listdir(img_dir))
        n_images = len(img_files)
        print(f"\nProcessing {subj} ({n_images} images)")

        batch_size = 16
        all_features = []

        for i in tqdm(range(0, n_images, batch_size), desc=subj):
            batch_files = img_files[i:i+batch_size]
            batch_imgs = []
            for f in batch_files:
                img = Image.open(os.path.join(img_dir, f)).convert("RGB")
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
        print(f"{subj}: Saved features to {cache_file}")

    print("\nFeature extraction complete.")


if __name__ == "__main__":
    extract_features()
