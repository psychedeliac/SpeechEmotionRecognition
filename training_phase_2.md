# Training Phase 2: 7-Class Baseline (Merging Neutral/Calm)

This phase focuses on establishing a new baseline after merging the "Neutral" and "Calm" classes into a single category (**Neutral/Calm**).

## 1. Model Performance Comparison (7-Class)

The transition to 7 classes provided a massive performance boost for both architectures. Tier 2 remains the dominant model, now reaching over **57% test accuracy**.

| Metric | Tier 1 (8-Class) | Tier 1 (7-Class) | Tier 2 (8-Class) | Tier 2 (7-Class) |
| :--- | :--- | :--- | :--- | :--- |
| **Test Accuracy** | 38.89% | 44.44% | 48.00% | **56.67%** |
| **Weighted F1** | 0.3467 | 0.3848 | 0.4846 | **0.5738** |
| **Best Val Acc** | 46.25% | 49.58% | 51.25% | **55.83%** |
| **UAR** | 37.50% | 41.67% | 45.83% | **0.5556** |

## 2. Training Insights
### Tier 1 (CNN)
- **Early Stopping:** Triggered at **Epoch 29**. Best model found at Epoch 19.
- **Insights:** The model hit a clear ceiling. While merging classes helped, the CNN still struggles to differentiate between "Happy" and "Fearful".

### Tier 2 (Hybrid CNN+LSTM)
- **Early Stopping:** Triggered at **Epoch 46**. Best model found at **Epoch 36**.
- **Insights:** This model is significantly more robust. It is particularly strong at identifying the new "Neutral/Calm" category (79% precision). The Bi-LSTM is successfully modeling the temporal prosody of the speech.

## 3. Visualizations (7-Class Baselines)

### Tier 1 (CNN)
````carousel
![Tier 1 Confusion Matrix (7-Class)](C:/Users/wasay/.gemini/antigravity/brain/588e0257-cb7a-4d5c-83e7-2696b4e49d54/confusion_matrix_tier1_7class.png)
<!-- slide -->
![Tier 1 Loss Curve (7-Class)](C:/Users/wasay/.gemini/antigravity/brain/588e0257-cb7a-4d5c-83e7-2696b4e49d54/loss_curve_tier1_7class.png)
````

### Tier 2 (Hybrid)
````carousel
![Tier 2 Confusion Matrix (7-Class)](C:/Users/wasay/.gemini/antigravity/brain/588e0257-cb7a-4d5c-83e7-2696b4e49d54/confusion_matrix_tier2_7class.png)
<!-- slide -->
![Tier 2 Loss Curve (7-Class)](C:/Users/wasay/.gemini/antigravity/brain/588e0257-cb7a-4d5c-83e7-2696b4e49d54/loss_curve_tier2_7class.png)
````

## 4. Final Verdict before Phase 3
The **Tier 2 Hybrid Model** is definitively our production candidate. With a baseline accuracy of 57%, we are only ~8% away from our target of 65%. 

We will now move to **Phase 3: Hyperparameter Optimization (Optuna)** to fine-tune the Tier 2 architecture.


---
**Next Step:** Proceed to **Phase 3: Hyperparameter Optimization (Optuna)** to fine-tune the Tier 2 Hybrid model for the empathetic chatbot.
