# Predicting Brain Responses to Natural Scenes

An encoding model that maps image features to fMRI brain activity using DINOv2 and Ridge Regression (fMRI brain imaging data).

## Setup

```bash
pip install -r requirements.txt
```

Place the challenge data in `data/fmri_data/subj01/` ... `subj08/`

## Project Structure

```
├── config.py                     ← Hyperparameters, paths, seeds
├── extract_features.py           ← Caches DINOv2 features to disk
├── ridge_dinov2.py               ← Best model (DINOv2 + Ridge Regression)
├── generate_test_predictions.py  ← Generates test set predictions (full train)
├── baseline.py                   ← AlexNet + Ridge baseline
├── train_cached.py               ← MLP decoder approach
├── dataset.py                    ← Data loading
├── model.py                      ← MLP architecture
├── utils.py                      ← Metrics and scoring
├── run_all.py                    ← Single command to reproduce results
├── plot_figures.py               ← Generates report figures
├── plot_roi_scores.py            ← Per-ROI analysis
├── requirements.txt              ← Pinned dependencies
└── report/
    └── report.tex                ← Project report (LaTeX)
```

## Reproducing Results

**Single command:**
```bash
python run_all.py
```

This runs feature extraction → Ridge training → plot generation.

To generate test set predictions (trained on 100% of training data):
```bash
python generate_test_predictions.py
```

## Results (raw R², 10% validation split)

| Model | LH | RH | Combined |
|---|---|---|---|
| AlexNet + Ridge (baseline) | 0.1384 | 0.1438 | 0.1411 |
| DINOv2 + MLP | 0.1311 | 0.1394 | 0.1352 |
| **DINOv2 + Ridge** | **0.1506** | **0.1594** | **0.1550** |

*Note: These are raw R² without noise ceiling normalisation. The server-side NC-normalised baseline is ~40.*
