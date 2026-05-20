# Phase 3: Optuna Hyperparameter Tuning Strategy

## Overview
Our Tier 2 Hybrid model achieves a **57% test accuracy** baseline. The goal of this phase is to systematically find the best combination of hyperparameters to push past the **65% target** using Optuna's Tree-structured Parzen Estimator (TPE) sampler, which is significantly smarter than random or grid search.

We will set Optuna to run **50 trials**. Each trial will train a fresh model for up to 30 epochs (with early stopping at patience=5 to keep each trial fast).

---

## Hyperparameters to Tune

### 🔴 High Priority (Most Impact)

#### 1. Learning Rate
The single most impactful hyperparameter in almost any deep learning model.
- **Type:** Log-uniform float
- **Search Space:** `1e-4` to `1e-2`
- **Why:** Our baseline used a fixed `1e-3`. A slightly lower value may allow the model to converge to a better minimum, especially given the LSTM's sensitivity to learning rate.

#### 2. Dropout Rate
Controls the amount of regularization applied before the Fully Connected head, directly combating overfitting.
- **Type:** Float (step 0.05)
- **Search Space:** `0.1` to `0.6`
- **Why:** Our baseline used `0.3`. The Tier 2 training curves showed signs of overfitting (train loss ~0.4, val loss ~1.7), suggesting we may need more or less dropout.

#### 3. LSTM Hidden Size
Controls the "memory capacity" of the Bi-LSTM. A larger hidden size means more temporal patterns can be captured.
- **Type:** Categorical
- **Search Space:** `[64, 128, 256]`
- **Why:** Our baseline used `128`. Increasing to `256` could capture richer temporal dynamics, but risks overfitting on the small dataset.

#### 4. Batch Size
Affects both the gradient noise during training and the model's generalization ability.
- **Type:** Categorical
- **Search Space:** `[16, 32, 64]`
- **Why:** Smaller batches (16) introduce more noise which can help generalization. Larger batches (64) are more stable but might overfit.

---

### 🟡 Medium Priority (Moderate Impact)

#### 5. CNN Channels (Layer Width)
The number of filters in the 1D CNN layers that extract local features from the MFCC sequence.
- **Type:** Categorical
- **Search Space:** `[(32, 64), (64, 128), (128, 256)]` (Conv1, Conv2)
- **Why:** Our baseline used `(64, 128)`. A wider network extracts more diverse features but is slower to train.

#### 6. Number of LSTM Layers
Stacking 2 LSTM layers allows the model to learn hierarchical temporal patterns (short-term + long-term).
- **Type:** Integer
- **Search Space:** `1` to `2`
- **Why:** Our baseline only used 1 LSTM layer. Adding a second may capture emotion patterns that evolve over longer timescales.

#### 7. Weight Decay (L2 Regularization)
The AdamW optimizer's built-in regularization coefficient.
- **Type:** Log-uniform float
- **Search Space:** `1e-5` to `1e-2`
- **Why:** Our baseline used `1e-4`. The large train/val loss gap suggests we may need stronger regularization (`1e-3`).

---

### 🟢 Lower Priority (Fine-tuning)

#### 8. CNN Kernel Size
The size of the local feature detector in the 1D CNN.
- **Type:** Categorical
- **Search Space:** `[3, 5, 7]`
- **Why:** Our baseline used `5`. Smaller kernels (3) detect finer-grained MFCC patterns; larger kernels (7) detect broader spectral shapes.

#### 9. FC Layer Size
The number of neurons in the Fully Connected hidden layer between the Attention Pooling and the output.
- **Type:** Categorical
- **Search Space:** `[128, 256, 512]`
- **Why:** Our baseline used `256`. A smaller size (`128`) may reduce overfitting; a larger size (`512`) may give more expressive power.

---

## Selected Strategy: High Priority Tuning
Based on project deadlines, we have selected a **Focused Tuning** approach targeting the 4 High Priority parameters.

| Setting | Value |
| :--- | :--- |
| **Sampler** | TPE (Tree-structured Parzen Estimator) |
| **Pruner** | Median Pruner (kills bad trials early) |
| **Number of Trials** | 25 |
| **Selected Params** | LR, Dropout, LSTM Size, Batch Size |
| **Estimated Runtime** | ~1.5 - 2 hours (GPU) / ~5-6 hours (CPU) |

---

## Two-Phase Execution Workflow
The tuning script (`src/optuna_tune.py`) is designed to run in two distinct stages to ensure we get the absolute best weights:

### Phase 1: Search & Pruning
- **Trials:** 25 separate experiments.
- **Goal:** Explore the hyperparameter space to find the "Winning Combo".
- **Efficiency:** The **Median Pruner** monitors performance every epoch. If a trial is statistically likely to fail (performing below the median of previous trials), it is killed early to save time.
- **Max Epochs:** 30 epochs per trial (with a short 5-epoch early stopping patience).

### Phase 2: Final Retraining
- **Goal:** Squeeze out maximum performance from the winning configuration.
- **Process:** Once Phase 1 identifies the best parameters, the script automatically initializes a **fresh model** from scratch using those exact values.
- **Full Training:** This model is trained for a full **50 epochs** (with a longer 10-epoch patience) to ensure it reaches its true potential.
- **Output:** Saves the final production weights to `best_model_optuna.pt`.

---

## Expected Outcome
Based on our baseline and the typical gain from Optuna on architectures like this:

| Stage | Expected Accuracy |
| :--- | :--- |
| Baseline (Phase 2) | 57% |
| After Optuna (Conservative) | 62–64% |
| After Optuna (Optimistic) | 65–70% |

> [!IMPORTANT]
> This strategy focuses our compute time on the variables most likely to cross the **65% human-accuracy threshold**.
