# Training Phase 1: Baseline Development

This document summarizes the initial phase of the Speech Emotion Recognition project, focusing on establishing baselines for two deep learning architectures using the RAVDESS dataset.

## 1. Dataset & Preprocessing
- **Dataset:** RAVDESS (1,440 clips, 24 actors).
- **Initial Classification:** 8 Emotional Classes (Neutral, Calm, Happy, Sad, Angry, Fearful, Disgust, Surprised).
- **Splitting Strategy:** Actor-stratified split to prevent data leakage.
    - **Train:** Actors 1-17
    - **Validation:** Actors 18-21
    - **Test:** Actors 22-24
- **Feature Extraction:**
    - **Tier 1:** Mel Spectrograms (128 bins).
    - **Tier 2:** MFCCs (40 coefficients).

## 2. Model Architectures
### Tier 1: Simple CNN
A 3-layer 2D Convolutional Neural Network designed to treat Mel Spectrograms as images. It uses Global Average Pooling and a Fully Connected head.

### Tier 2: Hybrid CNN + Bi-LSTM
A sophisticated architecture that uses a 1D CNN to extract local features from MFCC sequences, followed by a Bidirectional LSTM to capture temporal dependencies. It includes an **Attention Pooling** mechanism to focus on the most emotionally salient parts of the audio.

## 3. Training Strategy
To ensure stable convergence and prevent overfitting, the following techniques were implemented:
- **Optimizer:** AdamW with weight decay (1e-4) for regularization.
- **Learning Rate Scheduler:** `ReduceLROnPlateau` (factor=0.5, patience=5). This halves the learning rate when validation loss stops improving.
- **Early Stopping:** Monitored on validation accuracy with a **patience of 10 epochs**. This automatically stops training when the model stops generalizing, which is critical for preventing overfitting in relatively small datasets like RAVDESS.

## 4. Initial 8-Class Results

| Metric | Tier 1 (CNN) | Tier 2 (Hybrid) |
| :--- | :--- | :--- |
| **Test Accuracy** | 38.89% | 48.00% |
| **Weighted F1** | 0.3467 | 0.4846 |
| **Best Val Acc** | 46.25% | 51.25% |

### Visualizations - Tier 1 (CNN)
````carousel
![Tier 1 Confusion Matrix](C:/Users/wasay/.gemini/antigravity/brain/588e0257-cb7a-4d5c-83e7-2696b4e49d54/confusion_matrix_cnn.png)
<!-- slide -->
![Tier 1 Loss Curve](C:/Users/wasay/.gemini/antigravity/brain/588e0257-cb7a-4d5c-83e7-2696b4e49d54/loss_curve_cnn.png)
````

### Visualizations - Tier 2 (Hybrid)
````carousel
![Tier 2 Confusion Matrix](C:/Users/wasay/.gemini/antigravity/brain/588e0257-cb7a-4d5c-83e7-2696b4e49d54/confusion_matrix_tier2.png)
<!-- slide -->
![Tier 2 Loss Curve](C:/Users/wasay/.gemini/antigravity/brain/588e0257-cb7a-4d5c-83e7-2696b4e49d54/loss_curve_tier2.png)
````

## 4. Key Takeaways & Pivot
- **Architecture Winner:** The Tier 2 Hybrid model is significantly more effective at capturing emotional nuances in speech.
- **Problem Area:** The model consistently confuses "Neutral" and "Calm" (as seen in the confusion matrices).
- **Decision:** To improve performance for the final empathetic chatbot, we are merging **Neutral** and **Calm** into a single category. This transitions the project from an 8-class problem to a **7-class problem**.

---
**Next Step:** Establish a new 7-class baseline and proceed to Phase 4 (Hyperparameter Tuning).
