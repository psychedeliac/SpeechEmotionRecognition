import os
# Bypass OpenMP conflict on Windows
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, f1_score, recall_score
from torch.utils.data import DataLoader

from dataset import create_stratified_splits, EMOTION_MAP
from preprocess import RAVDESSDataset, compute_normalization_stats
from models.cnn_tier1 import CNNTier1
from models.hybrid_tier2 import HybridTier2
import argparse

def evaluate_model(model_name="tier1"):
    model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', f'best_model_{model_name}.pt'))
    if not os.path.exists(model_path):
        print(f"Could not find {model_path}. Please train the model first.")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Load data
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
    train_data, val_data, test_data = create_stratified_splits(data_dir)
    
    # 2. Load normalization stats
    # Since we updated preprocess.py, this will load from cache if available, 
    # otherwise it will compute and save it once.
    stats = compute_normalization_stats(train_data)
    
    # Evaluate on the unseen test set
    test_dataset = RAVDESSDataset(test_data, is_train=False, **stats)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    # 3. Initialize and load model
    if model_name == "tier1":
        model = CNNTier1(num_classes=7)
        feature_key = 'mel'
    else:
        model = HybridTier2(num_classes=7)
        feature_key = 'mfcc'
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    # 4. Predictions
    all_preds = []
    all_labels = []
    
    print("\nEvaluating on unseen TEST set (Actors 22-24)...")
    with torch.no_grad():
        for batch in test_loader:
            inputs = batch[feature_key].to(device)
            labels = batch['label'].numpy()
            
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels)
            
    # 5. Metrics
    print("\n--- Classification Report ---")
    target_names = [EMOTION_MAP[i] for i in range(7)]
    print(classification_report(all_labels, all_preds, target_names=target_names))
    
    wf1 = f1_score(all_labels, all_preds, average='weighted')
    uar = recall_score(all_labels, all_preds, average='macro')
    
    print(f"Weighted F1-score: {wf1:.4f}")
    print(f"Unweighted Average Recall (UAR): {uar:.4f}")
    
    # 6. Confusion Matrix Plot
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=target_names, yticklabels=target_names)
    plt.title(f'Confusion Matrix - {model_name.upper()} (Test Set)')
    plt.ylabel('True Emotion')
    plt.xlabel('Predicted Emotion')
    
    # Save the plot
    output_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', f'confusion_matrix_{model_name}.png'))
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"\nSaved confusion matrix plot to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Emotion Recognition Model")
    parser.add_argument('--model', type=str, default='tier1', choices=['tier1', 'tier2'], help="Which model to evaluate (tier1 or tier2)")
    args = parser.parse_args()
    
    evaluate_model(model_name=args.model)
