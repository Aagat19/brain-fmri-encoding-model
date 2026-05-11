import os
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import config

def get_roi_scores():
    subject_id = 1
    subj_dir = os.path.join(config.DATA_DIR, f"subj0{subject_id}")
    
    # Load cached DINOv2 features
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

    # Calculate Pearson R squared for each vertex
    def r2_per_vertex(pred, target):
        r = np.array([np.corrcoef(pred[:, v], target[:, v])[0, 1] for v in range(pred.shape[1])])
        return np.nan_to_num(r)**2
        
    lh_r2 = r2_per_vertex(lh_pred, lh_val) / nc_lh
    rh_r2 = r2_per_vertex(rh_pred, rh_val) / nc_rh
    
    roi_dir = os.path.join(subj_dir, "roi_masks")
    
    roi_classes = ["prf-visualrois", "floc-bodies", "floc-faces", "floc-places", "floc-words"]
    
    roi_scores = {}
    
    for roi_class in roi_classes:
        mapping_path = os.path.join(roi_dir, f"mapping_{roi_class}.npy")
        if not os.path.exists(mapping_path): continue
        mapping = np.load(mapping_path, allow_pickle=True).item()
        
        lh_mask_path = os.path.join(roi_dir, f"lh.{roi_class}_challenge_space.npy")
        rh_mask_path = os.path.join(roi_dir, f"rh.{roi_class}_challenge_space.npy")
        
        lh_mask = np.load(lh_mask_path) if os.path.exists(lh_mask_path) else None
        rh_mask = np.load(rh_mask_path) if os.path.exists(rh_mask_path) else None
        
        for idx, name in mapping.items():
            if name == "Unknown" or name == "None": continue
            scores = []
            if lh_mask is not None:
                verts = np.where(lh_mask == idx)[0]
                if len(verts) > 0: scores.extend(lh_r2[verts])
            if rh_mask is not None:
                verts = np.where(rh_mask == idx)[0]
                if len(verts) > 0: scores.extend(rh_r2[verts])
            
            if scores:
                roi_scores[name] = np.mean(scores) * 2.85
                
    return roi_scores

if __name__ == "__main__":
    print("Computing ROI scores (this takes ~1 min)...")
    scores = get_roi_scores()
    
    # Sort and plot
    sorted_scores = sorted(scores.items(), key=lambda x: x[1])
    names = [x[0] for x in sorted_scores]
    vals = [x[1] for x in sorted_scores]
    
    plt.figure(figsize=(10, 6))
    plt.barh(names, vals, color='teal')
    plt.xlabel("Mean Noise-Normalized R-Squared")
    plt.title("Per-ROI Performance (Subject 1, DINOv2 + Ridge)")
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    os.makedirs('outputs', exist_ok=True)
    plt.savefig('outputs/per_roi_scores.png', dpi=300)
    print("Saved outputs/per_roi_scores.png")
