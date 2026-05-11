"""
config.py — All hyperparameters in one place.
Modifying this file is the ONLY way to change experiment settings.
"""

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR        = "./data/fmri_data"   # root of downloaded challenge data
OUTPUT_DIR      = "./outputs"
CHECKPOINT_DIR  = "./checkpoints"

# ─── Dataset ──────────────────────────────────────────────────────────────────
NUM_SUBJECTS    = 8
VAL_SPLIT       = 0.1        # fraction of unique stimulus IDs held out for val
RANDOM_SEED     = 42

# ─── Model ────────────────────────────────────────────────────────────────────
BACKBONE        = "dinov2_vitb14"      # or "dinov2_vits14", "alexnet"
BACKBONE_DIM    = 768                  # DINOv2 ViT-B hidden dim
FEATURE_DIM     = BACKBONE_DIM * 2    # CLS + mean(patches) concatenated → 1536
SUBJECT_EMB_DIM = 64                  # learnable per-subject embedding size
MLP_HIDDEN_DIM  = 512
MLP_HIDDEN_DIM2 = 256
DROPOUT         = 0.3

# ─── Training ─────────────────────────────────────────────────────────────────
EPOCHS          = 50
BATCH_SIZE      = 64
LR              = 3e-4
WEIGHT_DECAY    = 1e-2
PATIENCE        = 7             # early stopping patience (epochs)

# ─── Augmentation ─────────────────────────────────────────────────────────────
IMG_SIZE         = 224
USE_HFLIP        = True          # horizontal flip WITH correct LH/RH swap
USE_COLOR_JITTER = True

# ─── Evaluation ───────────────────────────────────────────────────────────────
ROI_MASKS = {
    "early_visual" : ["V1v","V1d","V2v","V2d","V3v","V3d","hV4"],
    "ventral"      : ["EBA","FBA-1","FBA-2","mTL-bodies"],
    "scene"        : ["OPA","PPA","RSC"],
}

# ─── Ablation flags ───────────────────────────────────────────────────────────
# Set these to toggle individual components for ablation runs
USE_SUBJECT_CONDITIONING = True
USE_PATCH_TOKENS         = True     # if False, use CLS only
USE_FLIP_SWAP            = True     # if False, flip but don't swap LH/RH
USE_NC_LOSS_WEIGHT       = True     # if False, plain MSE
UNFREEZE_LAST_N_BLOCKS   = 0       # 0 = fully frozen; 2 = unfreeze last 2 ViT blocks

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
