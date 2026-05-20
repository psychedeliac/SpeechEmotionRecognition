import json
import matplotlib.pyplot as plt
import os
import argparse

def plot_history(model_name):
    history_file = os.path.abspath(f"training_history_{model_name}.json")
    if not os.path.exists(history_file):
        print(f"Error: {history_file} not found.")
        return
        
    with open(history_file, 'r') as f:
        history = json.load(f)
        
    train_loss = history.get('train_loss', [])
    val_loss = history.get('val_loss', [])
    
    epochs = list(range(1, len(train_loss) + 1))
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_loss, label='Train Loss', marker='o', markersize=4)
    plt.plot(epochs, val_loss, label='Validation Loss', marker='o', markersize=4)
    
    plt.title(f'Training vs Validation Loss ({model_name.upper()})')
    plt.xlabel('Epochs')
    plt.ylabel('Cross-Entropy Loss')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    
    output_path = os.path.abspath(f"loss_curve_{model_name}.png")
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"Saved loss curve to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='tier2')
    args = parser.parse_args()
    plot_history(args.model)
