import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

from dataset import create_stratified_splits
from preprocess import RAVDESSDataset, compute_normalization_stats
from models.cnn_tier1 import CNNTier1
from models.hybrid_tier2 import HybridTier2
import argparse

def train_model(model_name="tier1"):
    print("Initializing Training Pipeline...", flush=True)
    # 1. Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Load data splits
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
    train_data, val_data, test_data = create_stratified_splits(data_dir)
    
    # 3. Compute normalization stats (on train split only)
    # This ensures no data leakage from validation/test sets
    stats = compute_normalization_stats(train_data)
    
    # 4. Create Datasets and DataLoaders
    train_dataset = RAVDESSDataset(train_data, is_train=True, **stats)
    val_dataset = RAVDESSDataset(val_data, is_train=False, **stats)
    
    # num_workers=0 is used to avoid issues with multiprocessing on some Windows setups
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    # 5. Initialize Model
    if model_name == "tier1":
        model = CNNTier1(num_classes=7).to(device)
        feature_key = 'mel'
        print(f"\nStarting Training (Tier 1 CNN on Mel Spectrograms)...")
    elif model_name == "tier2":
        model = HybridTier2(num_classes=7).to(device)
        feature_key = 'mfcc'
        print(f"\nStarting Training (Tier 2 Hybrid CNN+LSTM on MFCCs)...")
    else:
        raise ValueError("Invalid model name. Choose 'tier1' or 'tier2'.")
    
    # 6. Loss and Optimizer
    # Compute class weights to handle any imbalance
    train_labels = [item['emotion'] for item in train_data]
    unique_labels = np.unique(train_labels)
    weights = compute_class_weight('balanced', classes=unique_labels, y=train_labels)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32).to(device))
    
    # AdamW with parameters from Phase 3 instructions
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    # Learning rate scheduler: halve LR when val loss plateaus
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5, min_lr=1e-6)
    
    # 7. Training Loop
    epochs = 50
    best_val_acc = 0.0
    patience_counter = 0
    early_stopping_patience = 10
    
    print(f"Train samples: {len(train_data)}, Val samples: {len(val_data)}")
    
    history = {'train_loss': [], 'val_loss': []}
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for i, batch in enumerate(train_loader):
            inputs = batch[feature_key].to(device)
            labels = batch['label'].to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping (prevents exploding gradients)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            if (i + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}", flush=True)

        train_acc = 100. * correct / total
        avg_train_loss = running_loss / len(train_loader)
        
        # Validation Phase
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch in val_loader:
                inputs = batch[feature_key].to(device)
                labels = batch['label'].to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = 100. * val_correct / val_total
        avg_val_loss = val_loss / len(val_loader)
        
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        
        print(f"\n--- Epoch {epoch+1} Summary ---", flush=True)
        print(f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%", flush=True)
        print(f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_acc:.2f}%", flush=True)
        print(f"Current LR: {optimizer.param_groups[0]['lr']}", flush=True)
        
        # Update scheduler
        scheduler.step(avg_val_loss)
        
        # Checkpointing and Early Stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f'best_model_{model_name}.pt')
            print(f"!!! New best model saved (Val Acc: {best_val_acc:.2f}%) !!!", flush=True)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs.", flush=True)
                break
        print("-" * 30, flush=True)
        
    # Save training history
    import json
    history_file = f'training_history_{model_name}.json'
    with open(history_file, 'w') as f:
        json.dump(history, f)
    print(f"Training history saved to {history_file}", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Emotion Recognition Model")
    parser.add_argument('--model', type=str, default='tier1', choices=['tier1', 'tier2'], help="Which model to train (tier1 or tier2)")
    args = parser.parse_args()
    
    train_model(model_name=args.model)
