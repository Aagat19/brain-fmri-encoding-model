"""
model.py — DINOv2 + Subject-Conditioned MLP for fMRI prediction.

Architecture:
  DINOv2 ViT-B/14 (FROZEN)
      ↓ CLS token + mean(patch tokens) → [B, 1536]
  Subject Embedding (learnable, 8 × 64)
      ↓ concatenate → [B, 1600]
  Shared MLP → [B, 256]
  LH head → [B, N_lh]
  RH head → [B, N_rh]

Key design choices:
- Backbone is FROZEN: avoids overfitting on small per-subject fMRI data (~9k images)
- CLS + mean(patches): CLS = global semantics, patches = local spatial detail
- Subject embedding: shared backbone, subject-specific decoding
- Separate LH/RH heads: different vertex counts, different cortical anatomy
"""

import torch
import torch.nn as nn
import config


class DINOv2Backbone(nn.Module):
    """
    Wraps facebook/dinov2-vitb14 from torch.hub.
    Returns concatenation of [CLS token, mean(patch tokens)] → dim = 768*2 = 1536.
    """

    def __init__(self, model_name: str = "dinov2_vitb14"):
        super().__init__()
        self.dino = torch.hub.load("facebookresearch/dinov2", model_name, pretrained=True)

        # Freeze all backbone parameters by default
        for param in self.dino.parameters():
            param.requires_grad = False

        # Optionally unfreeze last N transformer blocks for partial finetuning.
        # Ablation 3: tests whether task-specific backbone adaptation helps
        # without the catastrophic overfitting risk of full finetuning.
        if config.UNFREEZE_LAST_N_BLOCKS > 0:
            blocks = list(self.dino.blocks)  # list of transformer blocks
            for block in blocks[-config.UNFREEZE_LAST_N_BLOCKS:]:
                for param in block.parameters():
                    param.requires_grad = True
            print(f"Partially unfreezing last {config.UNFREEZE_LAST_N_BLOCKS} ViT blocks")

        self.out_dim = self.dino.embed_dim * 2   # CLS + mean(patches)

    def forward(self, x):
        """
        Args:
            x: [B, 3, 224, 224]
        Returns:
            features: [B, embed_dim * 2]

        NOTE: We do NOT use @torch.no_grad() here at the method level.
        When UNFREEZE_LAST_N_BLOCKS == 0 (fully frozen), we wrap the call
        in torch.no_grad() for efficiency. When blocks are unfrozen (ablation 3),
        we allow gradients to flow through those blocks.
        """
        if config.UNFREEZE_LAST_N_BLOCKS == 0:
            # Fully frozen: no gradients needed, saves memory
            with torch.no_grad():
                out = self.dino.forward_features(x)
        else:
            # Partial finetuning: gradients flow through unfrozen blocks
            out = self.dino.forward_features(x)

        cls_token    = out["x_norm_clstoken"]      # [B, 768]
        patch_tokens = out["x_norm_patchtokens"]   # [B, N_patches, 768]

        if config.USE_PATCH_TOKENS:
            mean_patches = patch_tokens.mean(dim=1)   # [B, 768]
            features = torch.cat([cls_token, mean_patches], dim=-1)  # [B, 1536]
        else:
            # CLS-only ablation: we duplicate the CLS token to keep the
            # feature dimension at 1536 so the MLP input size stays fixed.
            # This means the MLP sees the same global representation twice —
            # effectively it's a 768-dim CLS-only model with a wider input.
            # Intentional design: avoids changing MLP architecture per ablation.
            features = torch.cat([cls_token, cls_token], dim=-1)  # [B, 1536]

        return features


class SubjectConditionedMLP(nn.Module):
    """
    Shared MLP decoder with subject conditioning.

    Architecture:
        [img_features (1536) + subject_emb (64)] → MLP → LH/RH predictions
    """

    def __init__(self, n_lh_vertices: int, n_rh_vertices: int):
        super().__init__()

        self.n_lh = n_lh_vertices
        self.n_rh = n_rh_vertices

        # Per-subject learnable embedding
        self.subject_embedding = nn.Embedding(
            config.NUM_SUBJECTS,
            config.SUBJECT_EMB_DIM
        )

        in_dim = config.FEATURE_DIM + (
            config.SUBJECT_EMB_DIM if config.USE_SUBJECT_CONDITIONING else 0
        )

        # Shared MLP trunk
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, config.MLP_HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(config.MLP_HIDDEN_DIM, config.MLP_HIDDEN_DIM2),
            nn.GELU(),
            nn.Dropout(config.DROPOUT / 2),
        )

        # Separate heads for left and right hemispheres
        # (they have different numbers of vertices)
        self.lh_head = nn.Linear(config.MLP_HIDDEN_DIM2, n_lh_vertices)
        self.rh_head = nn.Linear(config.MLP_HIDDEN_DIM2, n_rh_vertices)

        self._init_weights()

    def _init_weights(self):
        """Xavier initialization for stable training."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.01)

    def forward(self, img_features, subject_ids):
        """
        Args:
            img_features : [B, FEATURE_DIM]  — from DINOv2Backbone
            subject_ids  : [B]               — 0-indexed subject IDs (LongTensor)
        Returns:
            lh_pred : [B, N_lh]
            rh_pred : [B, N_rh]
        """
        if config.USE_SUBJECT_CONDITIONING:
            subj_emb = self.subject_embedding(subject_ids)   # [B, 64]
            x = torch.cat([img_features, subj_emb], dim=-1) # [B, 1600]
        else:
            x = img_features                                 # [B, 1536]

        x = self.mlp(x)          # [B, 256]
        lh_pred = self.lh_head(x)   # [B, N_lh]
        rh_pred = self.rh_head(x)   # [B, N_rh]
        return lh_pred, rh_pred


class BrainEncoder(nn.Module):
    """
    Full model: DINOv2 backbone + subject-conditioned MLP decoder.

    Usage:
        model = BrainEncoder(n_lh_vertices, n_rh_vertices)
        lh_pred, rh_pred = model(images, subject_ids)
    """

    def __init__(self, n_lh_vertices: int, n_rh_vertices: int):
        super().__init__()
        self.backbone = DINOv2Backbone(config.BACKBONE)
        self.decoder  = SubjectConditionedMLP(n_lh_vertices, n_rh_vertices)

    def forward(self, images, subject_ids):
        """
        Args:
            images      : [B, 3, 224, 224]
            subject_ids : [B] LongTensor
        Returns:
            lh_pred : [B, N_lh]
            rh_pred : [B, N_rh]
        """
        features = self.backbone(images)           # [B, 1536]
        lh_pred, rh_pred = self.decoder(features, subject_ids)
        return lh_pred, rh_pred

    def trainable_parameters(self):
        """Returns all trainable parameters: decoder + any unfrozen backbone blocks."""
        return filter(lambda p: p.requires_grad, self.parameters())


def count_parameters(model):
    total   = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters   : {total:,}")
    print(f"Trainable parameters: {trainable:,}")
    print(f"Frozen (backbone)  : {total - trainable:,}")


if __name__ == "__main__":
    # Quick architecture sanity check
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BrainEncoder(n_lh_vertices=19004, n_rh_vertices=20544).to(device)
    count_parameters(model)

    B = 4
    imgs = torch.randn(B, 3, 224, 224).to(device)
    sids = torch.randint(0, 8, (B,)).to(device)
    lh, rh = model(imgs, sids)
    print(f"\nLH output shape: {lh.shape}")   # [4, 19004]
    print(f"RH output shape: {rh.shape}")   # [4, 20544]
