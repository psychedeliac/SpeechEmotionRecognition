import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import json
import platform

import sys
sys.path.insert(0, os.path.dirname(__file__))

# ── Fix all random seeds for full reproducibility ─────────────────────────────
SEED = 42
import random
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from dataset import create_stratified_splits
from preprocess import RAVDESSDataset, compute_normalization_stats
from models.hybrid_tier2 import HybridTier2

# ── Trial 18 Hyperparameters (our most consistent, stable performer) ──────────
PARAMS = {
    "lr":               0.0007966642296369178,
    "dropout_rate":     0.15,
    "lstm_hidden_size": 64,
    "batch_size":       16,
}

# ── Save paths (separate from Trial 16's outputs) ─────────────────────────────
MODEL_PATH   = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'best_model_trial18.pt'))
HISTORY_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'training_history_trial18.json'))

NUM_WORKERS = 0 if platform.system() == 'Windows' else 2
PIN_MEMORY  = torch.cuda.is_available()
device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Platform: {platform.system()} | Device: {device}", flush=True)
print(f"Retraining Trial 18 params: {PARAMS}\n", flush=True)

# ── Load Data ─────────────────────────────────────────────────────────────────
data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
train_data, val_data, _ = create_stratified_splits(data_dir)
stats = compute_normalization_stats(train_data)

train_dataset = RAVDESSDataset(train_data, is_train=True,  **stats)
val_dataset   = RAVDESSDataset(val_data,   is_train=False, **stats)
train_loader  = DataLoader(train_dataset, batch_size=PARAMS['batch_size'], shuffle=True,  num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
val_loader    = DataLoader(val_dataset,   batch_size=PARAMS['batch_size'], shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

# ── Class Weights ─────────────────────────────────────────────────────────────
train_labels  = [item['emotion'] for item in train_data]
unique_labels = np.unique(train_labels)
class_weights = compute_class_weight('balanced', classes=unique_labels, y=train_labels)

# ── Model ─────────────────────────────────────────────────────────────────────
model = HybridTier2(
    num_classes=7,
    lstm_hidden_size=PARAMS['lstm_hidden_size'],
    dropout_rate=PARAMS['dropout_rate']
).to(device)

criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32).to(device))
optimizer  = optim.AdamW(model.parameters(), lr=PARAMS['lr'], weight_decay=1e-4)
scheduler  = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5, min_lr=1e-6)

# ── Training Loop (full 50 epochs, patience=10) ───────────────────────────────
best_val_acc     = 0.0
patience_counter = 0
history          = {'train_loss': [], 'val_loss': [], 'val_acc': []}

print("Starting full retraining (50 epochs max, patience=10)...\n", flush=True)

for epoch in range(50):
    # Train
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for batch in train_loader:
        inputs = batch['mfcc'].to(device)
        labels = batch['label'].to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total   += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    train_acc  = 100. * correct / total
    avg_train_loss = running_loss / len(train_loader)

    # Validate
    model.eval()
    val_loss_sum, val_correct, val_total = 0.0, 0, 0
    with torch.no_grad():
        for batch in val_loader:
            inputs  = batch['mfcc'].to(device)
            labels  = batch['label'].to(device)
            outputs = model(inputs)
            val_loss_sum += criterion(outputs, labels).item()
            _, predicted  = outputs.max(1)
            val_total    += labels.size(0)
            val_correct  += predicted.eq(labels).sum().item()

    val_acc      = 100. * val_correct / val_total
    avg_val_loss = val_loss_sum / len(val_loader)
    scheduler.step(avg_val_loss)

    history['train_loss'].append(avg_train_loss)
    history['val_loss'].append(avg_val_loss)
    history['val_acc'].append(val_acc)

    print(f"Epoch {epoch+1:2d}/50 | Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% | LR: {optimizer.param_groups[0]['lr']:.6f}", flush=True)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), MODEL_PATH)
        print(f"  !!! Best model saved (Val Acc: {best_val_acc:.2f}%) !!!", flush=True)
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= 10:
            print(f"\nEarly stopping at epoch {epoch+1}.", flush=True)
            break

# ── Save History ──────────────────────────────────────────────────────────────
with open(HISTORY_PATH, 'w') as f:
    json.dump({"params": PARAMS, "best_val_acc": best_val_acc, "history": history}, f, indent=2)

print(f"\n✅ Training complete. Best Val Acc: {best_val_acc:.2f}%", flush=True)
print(f"Model saved to:   {MODEL_PATH}", flush=True)
print(f"History saved to: {HISTORY_PATH}", flush=True)
