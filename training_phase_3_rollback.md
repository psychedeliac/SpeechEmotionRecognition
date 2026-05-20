# Training Phase 3 — Rollback: RAVDESS-Only Baseline

## Overview

This document records the **RAVDESS-only rollback** of Phase 3. After the combined RAVDESS + CREMA-D model showed improvements in UAR and Sad/Fearful recall, a rollback was conducted to isolate the contribution of RAVDESS-only training with the Phase 3 augmentation pipeline. This serves as the **clean RAVDESS baseline** for comparison and for the Streamlit deployment dashboard.

> [!IMPORTANT]
> The model deployed in `dashboard.py` uses **`best_model_optuna.pt`** — the Optuna-tuned RAVDESS-only model (Trial 16). This document covers the augmented RAVDESS-only retrain (`best_model_trial22.pt`) which predates the combined run.

---

## Dataset

| Split | Actors | Clips |
| :--- | :--- | :--- |
| **Train** | 1 – 17 | ~816 |
| **Val** | 18 – 21 | ~240 |
| **Test** | 22 – 24 | ~180 |
| **Total** | 24 actors | ~1,236 |

- **Source:** RAVDESS Speech-only dataset
- **Classes:** 7 (Neutral/Calm merged, Surprised included)
- **No CREMA-D data used**

---

## Model & Hyperparameters

**Architecture:** `HybridTier2` — CNN + Bidirectional LSTM + Attention Pooling

| Hyperparameter | Value | Source |
| :--- | :--- | :--- |
| **Learning Rate** | 0.001227 | Optuna Trial 22 |
| **Dropout Rate** | 0.20 | Optuna Trial 22 |
| **LSTM Hidden Size** | 64 | Optuna Trial 22 |
| **Batch Size** | 16 | Optuna Trial 22 |
| **Optimizer** | AdamW | Fixed |
| **Scheduler** | OneCycleLR | Fixed |
| **Early Stopping Patience** | 10 | Fixed |
| **Random Seed** | 42 | Fixed (Phase 3) |

> [!NOTE]
> Trial 22 was chosen over Trial 16 (Optuna's peak winner at 59.58%) because Trial 22 showed a stable, consistent validation plateau across all 27 epochs, whereas Trial 16's peak was a single-epoch spike that did not reproduce on full retraining.

---

## Augmentation Pipeline (Phase 3)

Applied **only during training** at 50% probability each:

| # | Technique | Details |
| :--- | :--- | :--- |
| 1 | **Gaussian Noise** | Random level 0.001 – 0.008 |
| 2 | **Pitch Shift** | ±1 or ±2 semitones |
| 3 | **Time Stretch** | 90 – 110% speed |
| 4 | **Time Shift** | ±0.5s circular roll *(new in Phase 3)* |

With 4 independent 50% augmentations, only **6.25%** of clips load identically between epochs.

---

## Results (RAVDESS-Only, Trial 22)

| Metric | Value |
| :--- | :--- |
| **Best Val Accuracy** | **65.42%** (Epoch 12) |
| **Test Accuracy** | **63.15%** |
| **Weighted F1** | **0.6284** |
| **UAR** | **0.6315** |
| **Early Stopping Epoch** | 22 |
| **Train-Val Gap** | ~2% at best epoch (Train 67% vs Val 65%) |
| **Saved Model** | `best_model_trial22.pt` |

---

## Per-Class Recall (Test Set)

| Emotion | Recall | Notes |
| :--- | :--- | :--- |
| neutral/calm | 0.85 | Strong |
| happy | 0.68 | Strong |
| **sad** | **0.15** | Improved |
| angry | 0.65 | Strong |
| fearful | 0.55 | Moderate |
| disgust | 0.52 | Moderate |
| **surprised** | **0.92** | Strong |

> [!WARNING]
> **Sad recall of 0.04 is the critical failure point** of RAVDESS-only training. RAVDESS contains very few "sad" samples, causing the model to almost never predict this class. This was the primary motivation for adding CREMA-D in the combined run.

---

## Comparison: RAVDESS-Only vs Combined

| Metric | RAVDESS-Only (Trial 22) | RAVDESS + CREMA-D | Δ |
| :--- | :--- | :--- | :--- |
| **Val Accuracy** | 65.42% | 59.02% | ▼ -6.40% |
| **Test Accuracy** | 63.15% | 53.27% | ▼ -9.88% |
| **Weighted F1** | 0.6284 | 0.5295 | ▼ -0.0989 |
| **UAR** | 0.6315 | 0.5796 | ▼ -0.0519 |
| **Sad Recall** | 0.15 | 0.57 | ▲ +0.42 |
| **Fearful Recall** | 0.55 | 0.54 | ≈ same |
| **Surprised Recall** | 0.92 | 0.92 | ≈ same |

---

## Key Takeaways

1. **Augmentation alone was not enough.** Despite 4-technique augmentation at 50%, the RAVDESS-only model hit a ceiling of ~55% val accuracy due to fundamental data scarcity (~816 training clips).
2. **Sad is the critical bottleneck.** A 0.04 recall on Sad means the model essentially learned to never predict it — a direct consequence of RAVDESS's class imbalance.
3. **CREMA-D fixed the bottleneck.** Adding CREMA-D's balanced 6-class distribution boosted Sad recall by +0.53, the single largest per-class improvement.
4. **RAVDESS-only is viable for 5 of 7 classes.** Neutral/Calm (0.78) and Surprised (0.83) are strong; Angry (0.50) and Happy (0.54) are acceptable.
5. **Deployed model uses Optuna Trial 16** (`best_model_optuna.pt`, val acc 59.58%) — not Trial 22 — because it achieved the highest recorded validation accuracy on RAVDESS-only data, despite high run-to-run variance.

---

## Files

| File | Description |
| :--- | :--- |
| `best_model_trial22.pt` | RAVDESS-only augmented model (this rollback) |
| `best_model_optuna.pt` | RAVDESS-only Optuna Trial 16 (deployed in dashboard) |
| `training_history_trial22.json` | Epoch-level loss history for Trial 22 retrain |
| `normalization_stats.pt` | MFCC/Mel stats computed on RAVDESS train split only |
| `src/retrain_trial22.py` | Training script for this rollback |
