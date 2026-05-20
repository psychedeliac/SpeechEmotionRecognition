import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import json
import optuna
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner

import sys
sys.path.insert(0, os.path.dirname(__file__))

from dataset import create_stratified_splits
from preprocess import RAVDESSDataset, compute_normalization_stats
from models.hybrid_tier2 import HybridTier2

# ── Constants ──────────────────────────────────────────────────────────────────
N_TRIALS        = 25
MAX_EPOCHS      = 30       # Max epochs per trial (keep short for speed)
ES_PATIENCE     = 5        # Early stopping patience within each trial
N_CLASSES       = 7
BEST_MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'best_model_optuna.pt'))
HISTORY_PATH    = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'training_history_optuna.json'))

# num_workers > 0 causes crashes on Windows; safe on Linux (Colab)
import platform
NUM_WORKERS = 0 if platform.system() == 'Windows' else 2
# pin_memory only helps when a GPU is present
PIN_MEMORY  = torch.cuda.is_available()
print(f"Platform: {platform.system()} → num_workers={NUM_WORKERS}, pin_memory={PIN_MEMORY}")

# ── Shared Data (loaded once, reused across all trials) ────────────────────────
print("Loading dataset and normalization stats (shared across all trials)...", flush=True)
_data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
_train_data, _val_data, _test_data = create_stratified_splits(_data_dir)
_stats = compute_normalization_stats(_train_data)

_train_labels   = [item['emotion'] for item in _train_data]
_unique_labels  = np.unique(_train_labels)
_class_weights  = compute_class_weight('balanced', classes=_unique_labels, y=_train_labels)
_device         = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {_device}", flush=True)
print(f"Train: {len(_train_data)} | Val: {len(_val_data)} samples\n", flush=True)

# ── Objective Function ─────────────────────────────────────────────────────────
def objective(trial: optuna.Trial) -> float:
    # ── Sample hyperparameters ────────────────────────────────────────────────
    lr              = trial.suggest_float('lr',              1e-4, 1e-2, log=True)
    dropout_rate    = trial.suggest_float('dropout_rate',    0.1,  0.6,  step=0.05)
    lstm_hidden_size= trial.suggest_categorical('lstm_hidden_size', [64, 128, 256])
    batch_size      = trial.suggest_categorical('batch_size',       [16, 32, 64])

    print(f"\n[Trial {trial.number}] lr={lr:.5f} | dropout={dropout_rate} | lstm_hidden={lstm_hidden_size} | batch={batch_size}", flush=True)

    # ── DataLoaders (batch_size varies per trial) ─────────────────────────────
    train_dataset = RAVDESSDataset(_train_data, is_train=True,  **_stats)
    val_dataset   = RAVDESSDataset(_val_data,   is_train=False, **_stats)
    # num_workers=2 matches Colab's recommended max CPU workers for parallel batch loading.
    train_loader  = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    val_loader    = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = HybridTier2(
        num_classes=N_CLASSES,
        lstm_hidden_size=lstm_hidden_size,
        dropout_rate=dropout_rate
    ).to(_device)

    # ── Loss, Optimizer ───────────────────────────────────────────────────────
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(_class_weights, dtype=torch.float32).to(_device)
    )
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5, min_lr=1e-6)

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_acc    = 0.0
    patience_counter= 0

    for epoch in range(MAX_EPOCHS):
        # --- Train ---
        model.train()
        for batch in train_loader:
            inputs = batch['mfcc'].to(_device)
            labels = batch['label'].to(_device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # --- Validate ---
        model.eval()
        val_correct, val_total, val_loss_sum = 0, 0, 0.0
        with torch.no_grad():
            for batch in val_loader:
                inputs = batch['mfcc'].to(_device)
                labels = batch['label'].to(_device)
                outputs = model(inputs)
                val_loss_sum += criterion(outputs, labels).item()
                _, predicted = outputs.max(1)
                val_total   += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_acc      = 100. * val_correct / val_total
        avg_val_loss = val_loss_sum / len(val_loader)
        scheduler.step(avg_val_loss)

        print(f"  Epoch {epoch+1:2d}/{MAX_EPOCHS} | Val Acc: {val_acc:.2f}%", flush=True)

        # Optuna pruning: kill under-performing trials early
        trial.report(val_acc, epoch)
        if trial.should_prune():
            print(f"  → Trial {trial.number} pruned at epoch {epoch+1}.", flush=True)
            raise optuna.exceptions.TrialPruned()

        # Early stopping within the trial
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= ES_PATIENCE:
                print(f"  → Early stopping at epoch {epoch+1}.", flush=True)
                break

    return best_val_acc

# ── Run Study ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    study = optuna.create_study(
        direction='maximize',
        sampler=TPESampler(seed=42),
        pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=5)
    )

    print(f"Starting Optuna study: {N_TRIALS} trials, {MAX_EPOCHS} max epochs each.\n", flush=True)
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)

    # ── Results ───────────────────────────────────────────────────────────────
    best = study.best_trial
    print("\n" + "="*50, flush=True)
    print("OPTUNA STUDY COMPLETE", flush=True)
    print("="*50, flush=True)
    print(f"Best Val Accuracy : {best.value:.2f}%", flush=True)
    print(f"Best Hyperparameters:", flush=True)
    for k, v in best.params.items():
        print(f"  {k}: {v}", flush=True)

    # ── Save best hyperparams + history to JSON ───────────────────────────────
    history = {
        "best_val_accuracy": best.value,
        "best_params": best.params,
        "all_trials": [
            {
                "number":   t.number,
                "value":    t.value,
                "params":   t.params,
                "state":    str(t.state)
            }
            for t in study.trials
        ]
    }
    with open(HISTORY_PATH, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"\nFull trial history saved to: {HISTORY_PATH}", flush=True)

    # ── Retrain best model from scratch and save weights ──────────────────────
    print("\nRetraining best model from scratch to save weights...", flush=True)
    p = best.params
    train_dataset = RAVDESSDataset(_train_data, is_train=True,  **_stats)
    val_dataset   = RAVDESSDataset(_val_data,   is_train=False, **_stats)
    train_loader  = DataLoader(train_dataset, batch_size=p['batch_size'], shuffle=True,  num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    val_loader    = DataLoader(val_dataset,   batch_size=p['batch_size'], shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    best_model = HybridTier2(
        num_classes=N_CLASSES,
        lstm_hidden_size=p['lstm_hidden_size'],
        dropout_rate=p['dropout_rate']
    ).to(_device)
    criterion  = nn.CrossEntropyLoss(
        weight=torch.tensor(_class_weights, dtype=torch.float32).to(_device)
    )
    optimizer  = optim.AdamW(best_model.parameters(), lr=p['lr'], weight_decay=1e-4)
    scheduler  = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5, min_lr=1e-6)

    best_val_acc    = 0.0
    patience_counter= 0

    for epoch in range(50):  # Full 50-epoch run for the best config
        best_model.train()
        for batch in train_loader:
            inputs = batch['mfcc'].to(_device)
            labels = batch['label'].to(_device)
            optimizer.zero_grad()
            loss = criterion(best_model(inputs), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(best_model.parameters(), max_norm=1.0)
            optimizer.step()

        best_model.eval()
        val_correct, val_total, val_loss_sum = 0, 0, 0.0
        with torch.no_grad():
            for batch in val_loader:
                inputs  = batch['mfcc'].to(_device)
                labels  = batch['label'].to(_device)
                outputs = best_model(inputs)
                val_loss_sum += criterion(outputs, labels).item()
                _, predicted  = outputs.max(1)
                val_total    += labels.size(0)
                val_correct  += predicted.eq(labels).sum().item()

        val_acc = 100. * val_correct / val_total
        avg_val_loss = val_loss_sum / len(val_loader)
        scheduler.step(avg_val_loss)

        print(f"  Retrain Epoch {epoch+1:2d} | Val Acc: {val_acc:.2f}%", flush=True)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(best_model.state_dict(), BEST_MODEL_PATH)
            print(f"  !!! Best model saved (Val Acc: {best_val_acc:.2f}%) !!!", flush=True)
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 10:
                print(f"  Early stopping at epoch {epoch+1}.", flush=True)
                break

    print(f"\nFinal best model saved to: {BEST_MODEL_PATH}", flush=True)
