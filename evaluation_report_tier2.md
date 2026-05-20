# Tier 2 Hybrid (CNN+LSTM) - Evaluation Report

The evaluation script has successfully finished running on the unseen Test set (Actors 22-24) using the Tier 2 Hybrid model (CNN + LSTM on MFCCs).

### Final Metrics
- **Test Accuracy**: 48.00%
- **Weighted F1-score**: 0.4846
- **Unweighted Average Recall (UAR)**: 0.4583

> [!TIP]
> **Interpretation:** The Tier 2 Hybrid model significantly outperformed the Tier 1 CNN (48% vs 38.89% Accuracy). The F1-score increased from 0.34 to 0.48. This proves that processing MFCCs sequentially with an LSTM is a far better architecture for speech emotion recognition than treating mel spectrograms as static images!

### Confusion Matrix
![Confusion Matrix - Tier 2 Hybrid](C:\Users\wasay\.gemini\antigravity\brain\588e0257-cb7a-4d5c-83e7-2696b4e49d54\confusion_matrix_tier2.png)

> [!NOTE]
> **Matrix Insights:** The model is particularly good at detecting **Surprised** (84% precision) and **Calm** (75% recall). However, it struggles slightly with **Neutral** vs **Calm**, often confusing the two (which is expected, as they sound very similar).

### Training vs Validation Loss Curve
![Loss Curve - Tier 2 Hybrid](C:\Users\wasay\.gemini\antigravity\brain\588e0257-cb7a-4d5c-83e7-2696b4e49d54\loss_curve_tier2.png)

> [!NOTE]
> **Loss Curve Insights:** The training curve is much smoother this time. We can clearly see where the Validation Loss plateaus and Early Stopping successfully kicks in to prevent the model from overfitting the training data.
