import os
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
import config
from utils import compute_lh_rh_scores

def run_ridge_dinov2(subject_id: int):
    print(f"Processing Subject {subject_id}...")
    subj_dir = os.path.join(config.DATA_DIR, f"subj0{subject_id}")
    
    cache_file = os.path.join(subj_dir, "cached_features", f"{config.BACKBONE}_features.npy")
    features = np.load(cache_file).astype(np.float32)
    
    lh_fmri = np.load(os.path.join(subj_dir, "training_split", "training_fmri", "lh_training_fmri.npy"))
    rh_fmri = np.load(os.path.join(subj_dir, "training_split", "training_fmri", "rh_training_fmri.npy"))

    nc_lh_path = os.path.join(subj_dir, "roi_masks", "lh.noise_ceiling.npy")
    nc_rh_path = os.path.join(subj_dir, "roi_masks", "rh.noise_ceiling.npy")
    nc_lh = np.clip(np.load(nc_lh_path), 0.01, 1.0) if os.path.exists(nc_lh_path) else np.ones(lh_fmri.shape[1])
    nc_rh = np.clip(np.load(nc_rh_path), 0.01, 1.0) if os.path.exists(nc_rh_path) else np.ones(rh_fmri.shape[1])

    all_ids = np.arange(len(features))
    train_ids, val_ids = train_test_split(all_ids, test_size=config.VAL_SPLIT, random_state=config.RANDOM_SEED)

    x_train, x_val = features[train_ids], features[val_ids]
    lh_train, lh_val = lh_fmri[train_ids], lh_fmri[val_ids]
    rh_train, rh_val = rh_fmri[train_ids], rh_fmri[val_ids]

    ridge_lh = Ridge(alpha=60000)
    ridge_lh.fit(x_train, lh_train)
    lh_pred = ridge_lh.predict(x_val)

    ridge_rh = Ridge(alpha=60000)
    ridge_rh.fit(x_train, rh_train)
    rh_pred = ridge_rh.predict(x_val)

    lh_score, rh_score, combined = compute_lh_rh_scores(
        lh_pred, lh_val, nc_lh,
        rh_pred, rh_val, nc_rh
    )

    print(f"Subj {subject_id} results: LH={lh_score:.4f}, RH={rh_score:.4f}, Combined={combined:.4f}")
    return lh_score, rh_score, combined


if __name__ == "__main__":
    scores = []
    for sid in range(1, config.NUM_SUBJECTS + 1):
        try:
            _, _, comb = run_ridge_dinov2(sid)
            scores.append(comb)
        except Exception as e:
            print(f"Failed on subj {sid}: {e}")

    if scores:
        print(f"\nFinal Mean Score (DINOv2 + Ridge): {np.mean(scores):.4f}")
