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
import random

import sys
sys.path.insert(0, os.path.dirname(__file__))

# ── Fix all random seeds for full reproducibility ─────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

from dataset import create_stratified_splits, load_cremad_data, combine_datasets
from preprocess import RAVDESSDataset, compute_normalization_stats
from models.hybrid_tier2 import HybridTier2

# ── Hyperparameters (same as Trial 22 — best consistent performer) ────────────
PARAMS = {
    "lr":               0.0012272716746569133,
    "dropout_rate":     0.2,
    "lstm_hidden_size": 64,
    "batch_size":       16,
}

MODEL_PATH   = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'best_model_combined.pt'))
HISTORY_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'training_history_combined.json'))
# Combined dataset needs its own normalization stats (different distribution from RAVDESS-only)
STATS_PATH   = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'normalization_stats_combined.pt'))

NUM_WORKERS = 0 if platform.system() == 'Windows' else 2
PIN_MEMORY  = torch.cuda.is_available()
device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Platform: {platform.system()} | Device: {device} | Seed: {SEED}", flush=True)
print(f"Combined training params: {PARAMS}\n", flush=True)

# ── Load Data ─────────────────────────────────────────────────────────────────
data_dir   = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
cremad_dir = os.path.join(data_dir, 'crema d')

print("Loading RAVDESS...", flush=True)
ravdess_splits = create_stratified_splits(data_dir)

print("Loading CREMA-D...", flush=True)
cremad_splits  = load_cremad_data(cremad_dir)

print("Combining datasets...", flush=True)
train_data, val_data, test_data = combine_datasets(ravdess_splits, cremad_splits)

print(f"\nDataset sizes:")
print(f"  RAVDESS  — Train: {len(ravdess_splits[0])} | Val: {len(ravdess_splits[1])} | Test: {len(ravdess_splits[2])}", flush=True)
print(f"  CREMA-D  — Train: {len(cremad_splits[0])} | Val: {len(cremad_splits[1])} | Test: {len(cremad_splits[2])}", flush=True)
print(f"  COMBINED — Train: {len(train_data)} | Val: {len(val_data)} | Test: {len(test_data)}\n", flush=True)

# ── Normalization Stats (computed on combined training set) ────────────────────
# Use a separate cache file so we don't conflict with RAVDESS-only stats
import torch as _torch
_orig_stats_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'normalization_stats.pt'))

# Temporarily redirect the stats path used by compute_normalization_stats
# by monkey-patching the path it writes to
import preprocess as _preprocess_module
_original_fn = _preprocess_module.compute_normalization_stats

def _compute_stats_combined(train_data_list):
    """Wrapper that uses the combined-specific cache path."""
    import librosa
    from tqdm import tqdm

    if os.path.exists(STATS_PATH):
        print(f"Loading cached combined normalization stats from {STATS_PATH}", flush=True)
        return _torch.load(STATS_PATH)

    print("Computing normalization stats on COMBINED training set (this may take a few minutes)...", flush=True)
    mel_list, mfcc_list = [], []
    sr = 22050
    target_length = sr * 3

    for item in tqdm(train_data_list, desc="Computing Stats"):
        y, _ = librosa.load(item['filepath'], sr=sr, mono=True)
        y, _ = librosa.effects.trim(y, top_db=20)
        if len(y) < target_length:
            y = np.pad(y, (0, target_length - len(y)))
        else:
            y = y[:target_length]

        mfcc   = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mel    = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        mel_db = np.expand_dims(mel_db, axis=0)

        mfcc_list.append(mfcc)
        mel_list.append(mel_db)

    all_mfcc = np.stack(mfcc_list)
    all_mel  = np.stack(mel_list)

    mean_mfcc = all_mfcc.mean(axis=(0, 2), keepdims=True).squeeze(0)
    std_mfcc  = all_mfcc.std(axis=(0, 2),  keepdims=True).squeeze(0)
    mean_mel  = all_mel.mean(axis=(0, 3),  keepdims=True).squeeze(0)
    std_mel   = all_mel.std(axis=(0, 3),   keepdims=True).squeeze(0)

    stats = {
        'mean_mfcc': _torch.tensor(mean_mfcc, dtype=_torch.float32),
        'std_mfcc':  _torch.tensor(std_mfcc,  dtype=_torch.float32),
        'mean_mel':  _torch.tensor(mean_mel,   dtype=_torch.float32),
        'std_mel':   _torch.tensor(std_mel,    dtype=_torch.float32),
    }
    _torch.save(stats, STATS_PATH)
    print(f"Combined stats cached to {STATS_PATH}", flush=True)
    return stats

stats = _compute_stats_combined(train_data)

train_dataset = RAVDESSDataset(train_data, is_train=True,  **stats)
val_dataset   = RAVDESSDataset(val_data,   is_train=False, **stats)
train_loader  = DataLoader(train_dataset, batch_size=PARAMS['batch_size'], shuffle=True,  num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
val_loader    = DataLoader(val_dataset,   batch_size=PARAMS['batch_size'], shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

# ── Class Weights ─────────────────────────────────────────────────────────────
train_labels  = [item['emotion'] for item in train_data]
unique_labels = np.unique(train_labels)
class_weights = compute_class_weight('balanced', classes=unique_labels, y=train_labels)
print(f"Class distribution in training set:", flush=True)
for idx in unique_labels:
    count = train_labels.count(idx)
    print(f"  Class {idx}: {count} clips (weight={class_weights[idx]:.3f})", flush=True)
print(flush=True)

# ── Model ─────────────────────────────────────────────────────────────────────
model = HybridTier2(
    num_classes=7,
    lstm_hidden_size=PARAMS['lstm_hidden_size'],
    dropout_rate=PARAMS['dropout_rate']
).to(device)

criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32).to(device))
optimizer  = optim.AdamW(model.parameters(), lr=PARAMS['lr'], weight_decay=1e-4)
scheduler  = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5, min_lr=1e-6)

# ── Training Loop ─────────────────────────────────────────────────────────────
best_val_acc     = 0.0
patience_counter = 0
history          = {'train_loss': [], 'val_loss': [], 'val_acc': []}

print("Starting combined training (50 epochs max, patience=10)...\n", flush=True)

for epoch in range(50):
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

    train_acc      = 100. * correct / total
    avg_train_loss = running_loss / len(train_loader)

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

with open(HISTORY_PATH, 'w') as f:
    json.dump({
        "params": PARAMS,
        "best_val_acc": best_val_acc,
        "dataset_sizes": {
            "ravdess_train": len(ravdess_splits[0]),
            "cremad_train":  len(cremad_splits[0]),
            "combined_train": len(train_data),
            "combined_val":   len(val_data),
        },
        "history": history
    }, f, indent=2)

print(f"\n✅ Training complete. Best Val Acc: {best_val_acc:.2f}%", flush=True)
print(f"Model saved to:   {MODEL_PATH}", flush=True)
print(f"History saved to: {HISTORY_PATH}", flush=True)
