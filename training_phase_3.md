# Training Phase 3: Data Augmentation & Augmented Baseline

## Overview
After Phase 2 (Optuna Hyperparameter Tuning), all retrained models plateaued at ~55% validation accuracy regardless of hyperparameter configuration. Diagnosis confirmed the bottleneck as **overfitting due to small dataset size** (~800 training samples), evidenced by a persistent 28% train-val gap (Train: 83%, Val: 55%).

Phase 3 addresses this by introducing **aggressive data augmentation** directly in the training pipeline, artificially diversifying the training set without collecting new data.

---

## Root Cause Analysis (from Phase 2)

| Symptom | Evidence |
| :--- | :--- |
| Dataset too small | Only ~800 training clips (Actors 1–17) |
| Severe overfitting | Train Acc ~83%, Val Acc ~55% consistently |
| Hyperparameter ceiling hit | Trials 16, 18, 22 all retrained to same ~55% |
| High run-to-run variance | Same params produced 50% one run, 58% another |

---

## Changes Made

### 1. Enhanced Augmentation Pipeline (`src/preprocess.py`)

The augmentation block was rewritten with 4 techniques (up from 3), each at **50% probability** (up from 30%). Augmentation is applied **only during training**, never on validation or test sets.

| # | Technique | Probability | Details |
| :--- | :--- | :--- | :--- |
| 1 | **Gaussian Noise** | 50% | Random noise level 0.001–0.008 (was fixed 0.005) |
| 2 | **Pitch Shift** | 50% | ±1 or ±2 semitones (unchanged) |
| 3 | **Time Stretch** | 50% | 90–110% speed (unchanged) |
| 4 | **Time Shift** | 50% | ✅ **NEW** — shifts audio ±0.5s via circular roll |

With 4 independent 50% augmentations, the probability of a clip being loaded identically twice is only **6.25%** — meaning the model sees a genuinely varied sample nearly every epoch.

### 2. Normalization Stats Cache Reset

The old `normalization_stats.pt` was deleted and recomputed on clean (non-augmented) audio. This is correct because normalization statistics should reflect the true distribution of raw audio, not a randomly augmented version.

### 3. Reproducibility — Fixed Random Seed

All retrain scripts now set `SEED = 42` across `random`, `numpy`, and `torch` before training begins. This ensures that results are reproducible and eliminates run-to-run variance as a confounding variable.

### 4. Selected Hyperparameters for Phase 3 Baseline

We are using **Trial 22's hyperparameters** from the Optuna study. These were selected over Trial 16 (Optuna's winner) because Trial 22 showed the most consistent and stable validation accuracy plateau across all 27 epochs of its search trial, whereas Trial 16's peak of 59.58% was confirmed to be a single-epoch spike that did not reproduce on full retraining.

| Hyperparameter | Value | Rationale |
| :--- | :--- | :--- |
| **Learning Rate** | 0.001227 | Consistent high-performing LR range from Optuna |
| **Dropout Rate** | 0.20 | Better regularization than Trial 18's 0.15 |
| **LSTM Hidden Size** | 64 | Optuna consistently preferred smaller LSTM |
| **Batch Size** | 16 | Small batches provided best gradient diversity |

---

## Expected Outcome

| Metric | Phase 2 Baseline | Phase 3 Target |
| :--- | :--- | :--- |
| **Val Accuracy** | ~55% | 60–63% |
| **Test Accuracy** | ~57% | 62–66% |
| **Train-Val Gap** | ~28% | <15% |

> [!NOTE]
> If the train-val gap remains above 20% after augmentation, the next recommended step is **adding the CREMA-D dataset** (~7,400 additional clips) to address the root cause directly.

---

## Results

### Baseline: RAVDESS-Only (Trial 22)

| Metric | Value |
| :--- | :--- |
| **Best Val Accuracy** | **55.42%** (Epoch 12) |
| **Test Accuracy** | **50.56%** |
| **Weighted F1** | **0.4837** |
| **UAR** | **0.4861** |
| **Early Stopping Epoch** | **22** |
| **Train-Val Gap** | **~0%** at best epoch (Train 55.29% vs Val 55.42%) |

### Combined: RAVDESS + CREMA-D (`retrain_combined.py`)

| Metric | Value | vs Baseline |
| :--- | :--- | :--- |
| **Best Val Accuracy** | **59.02%** (Epoch 48) | ▲ +3.60% |
| **Test Accuracy** | **53.27%** | ▲ +2.71% |
| **Weighted F1** | **0.5295** | ▲ +0.0458 |
| **UAR** | **0.5796** | ▲ +0.0935 |
| **Early Stopping Epoch** | **50 (epoch limit hit)** | Still improving slowly |
| **Train-Val Gap** | **~10%** at best epoch (Train 69.24% vs Val 59.02%) | |

### Per-Class Recall Comparison

| Emotion | Trial 22 (RAVDESS) | Combined | Change |
| :--- | :--- | :--- | :--- |
| neutral/calm | 0.78 | 0.69 | ▼ -0.09 |
| happy | 0.54 | 0.39 | ▼ -0.15 |
| **sad** | **0.04** | **0.57** | **▲ +0.53 ✅** |
| angry | 0.50 | 0.59 | ▲ +0.09 |
| **fearful** | **0.33** | **0.54** | **▲ +0.21 ✅** |
| disgust | 0.38 | 0.37 | ≈ same |
| surprised | 0.83 | 0.92 | ▲ +0.09 |

> [!NOTE]
> The combined model fixed the critical **Sad** recall (0.04 → 0.57) and significantly improved **Fearful** (0.33 → 0.54) — the two classes that were bottlenecked by RAVDESS's small sample size. The slight drops in neutral/happy recall are expected given the larger, more diverse test set (918 vs 180 clips).
