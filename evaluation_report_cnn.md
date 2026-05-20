# Tier 1 CNN - Evaluation Report

The evaluation script has successfully finished running on the unseen Test set (Actors 22-24). 

### Final Metrics
- **Test Accuracy**: 38.89%
- **Weighted F1-score**: 0.3467
- **Unweighted Average Recall (UAR)**: 0.3750

> [!NOTE]
> As expected, the Tier 1 CNN baseline struggles without hyperparameter tuning, especially on confusing emotions like Sadness and Fearful. 

### Confusion Matrix
![Confusion Matrix - Tier 1 CNN](file:///C:/Users/wasay/DL%20Project/confusion_matrix_cnn.png)

### Loss Curve
![Loss Curve - Tier 1 CNN](file:///C:/Users/wasay/DL%20Project/loss_curve_cnn.png)