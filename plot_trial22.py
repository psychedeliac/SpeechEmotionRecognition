import os, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT   = os.path.dirname(os.path.abspath(__file__))
GRAPHS = os.path.join(ROOT, "graphs")

with open(os.path.join(ROOT, "training_history_trial22.json")) as f:
    data = json.load(f)

hist         = data["history"]
train_loss   = hist["train_loss"]
val_loss     = hist["val_loss"]
val_acc      = hist["val_acc"]
best_val_acc = data["best_val_acc"]
epochs       = list(range(1, len(train_loss) + 1))
best_ep      = int(np.argmax(val_acc))   # 0-indexed

# ── colour palette ────────────────────────────────────────────────────────────
BG   = "#1a1a2e"
GRID = "#2a2a4a"
C1   = "#7B8CDE"   # train
C2   = "#F9C74F"   # val loss
C3   = "#43AA8B"   # val acc
HIGH = "#F94144"   # best epoch marker

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor":   BG,
    "axes.edgecolor":   GRID,
    "axes.labelcolor":  "#c0c0d0",
    "xtick.color":      "#c0c0d0",
    "ytick.color":      "#c0c0d0",
    "text.color":       "#c0c0d0",
    "grid.color":       GRID,
    "legend.facecolor": "#12122a",
    "legend.edgecolor": GRID,
    "font.family":      "DejaVu Sans",
})

# ═══════════════════════════════════════════════════════════
# FIGURE 1 · Loss Curve
# ═══════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor(BG)

ax.plot(epochs, train_loss, color=C1, linewidth=2.2, marker='o', markersize=5,
        label="Train Loss")
ax.plot(epochs, val_loss,   color=C2, linewidth=2.2, marker='s', markersize=5,
        linestyle='--', label="Val Loss")

# best epoch vertical line
ax.axvline(best_ep + 1, color=HIGH, linestyle=':', linewidth=1.5, alpha=0.8)
ax.annotate(f"Best Val Acc\n{best_val_acc:.2f}% (Ep {best_ep+1})",
            xy=(best_ep + 1, val_loss[best_ep]),
            xytext=(best_ep + 2.5, val_loss[best_ep] + 0.12),
            color=HIGH, fontsize=9,
            arrowprops=dict(arrowstyle="->", color=HIGH, lw=1.2))

ax.set_title("Trial 22 — Train vs Val Loss  (RAVDESS-only, Phase 3 Augmentation)",
             fontsize=13, fontweight='bold', pad=12)
ax.set_xlabel("Epoch", fontsize=11)
ax.set_ylabel("Cross-Entropy Loss", fontsize=11)
ax.grid(True, alpha=0.35)
ax.legend(fontsize=10)
ax.set_xlim(0.5, len(epochs) + 0.5)

plt.tight_layout()
out = os.path.join(GRAPHS, "p3_loss_curve_trial22.png")
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {out}")

# ═══════════════════════════════════════════════════════════
# FIGURE 2 · Validation Accuracy per Epoch
# ═══════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor(BG)

bar_colors = [HIGH if i == best_ep else C3 for i in range(len(val_acc))]
bars = ax.bar(epochs, val_acc, color=bar_colors, alpha=0.85, edgecolor=GRID, linewidth=0.5)

# value labels on top of each bar
for bar, v in zip(bars, val_acc):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.5,
            f"{v:.1f}", ha='center', va='bottom', fontsize=7.5, color="#c0c0d0")

ax.axhline(best_val_acc, color=HIGH, linestyle='--', linewidth=1.4, alpha=0.7,
           label=f"Peak {best_val_acc:.2f}% (Ep {best_ep+1})")

ax.set_title("Trial 22 — Validation Accuracy per Epoch  (RAVDESS-only)",
             fontsize=13, fontweight='bold', pad=12)
ax.set_xlabel("Epoch", fontsize=11)
ax.set_ylabel("Validation Accuracy (%)", fontsize=11)
ax.set_ylim(0, 70)
ax.grid(True, axis='y', alpha=0.35)

peak_patch  = mpatches.Patch(color=HIGH, label=f"Peak: {best_val_acc:.2f}% — Epoch {best_ep+1}")
other_patch = mpatches.Patch(color=C3,   label="Other epochs")
ax.legend(handles=[peak_patch, other_patch], fontsize=10)

plt.tight_layout()
out = os.path.join(GRAPHS, "p3_val_acc_trial22.png")
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {out}")

# ═══════════════════════════════════════════════════════════
# FIGURE 3 · Dual-axis: Loss + Accuracy overlay
# ═══════════════════════════════════════════════════════════
fig, ax1 = plt.subplots(figsize=(11, 5))
fig.patch.set_facecolor(BG)
ax2 = ax1.twinx()

ax1.plot(epochs, train_loss, color=C1, linewidth=2, marker='o', markersize=4,
         label="Train Loss")
ax1.plot(epochs, val_loss,   color=C2, linewidth=2, marker='s', markersize=4,
         linestyle='--', label="Val Loss")
ax1.set_ylabel("Cross-Entropy Loss", fontsize=11, color=C1)
ax1.tick_params(axis='y', colors=C1)
ax1.set_ylim(0.8, 2.1)

ax2.plot(epochs, val_acc, color=C3, linewidth=2.2, marker='^', markersize=5,
         linestyle=':', label="Val Accuracy %")
ax2.axhline(best_val_acc, color=HIGH, linestyle='--', linewidth=1.2, alpha=0.6)
ax2.set_ylabel("Validation Accuracy (%)", fontsize=11, color=C3)
ax2.tick_params(axis='y', colors=C3)
ax2.set_ylim(0, 80)

ax1.axvline(best_ep + 1, color=HIGH, linestyle=':', linewidth=1.3, alpha=0.7)
ax1.set_xlabel("Epoch", fontsize=11)
ax1.set_title("Trial 22 — Full Training Overview  (Loss + Accuracy)",
              fontsize=13, fontweight='bold', pad=12)
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0.5, len(epochs) + 0.5)

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc='upper left')

plt.tight_layout()
out = os.path.join(GRAPHS, "p3_overview_trial22.png")
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {out}")

# ═══════════════════════════════════════════════════════════
# FIGURE 4 · Per-class Recall bar chart
# ═══════════════════════════════════════════════════════════
emotions = ["Neutral/\nCalm", "Happy", "Sad", "Angry", "Fearful", "Disgust", "Surprised"]
recall   = [0.85, 0.68, 0.15, 0.65, 0.55, 0.52, 0.92]
colors   = ["#7B8CDE","#F9C74F","#F94144","#E76F51","#9D4EDD","#43AA8B","#F8961E"]

fig, ax = plt.subplots(figsize=(10, 5))
fig.patch.set_facecolor(BG)

bars = ax.bar(emotions, recall, color=colors, alpha=0.88,
              edgecolor=GRID, linewidth=0.6)
for bar, v in zip(bars, recall):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015,
            f"{v:.2f}", ha='center', va='bottom', fontsize=10, fontweight='bold',
            color="#ffffff")

ax.axhline(0.5, color="#ffffff", linestyle='--', linewidth=1, alpha=0.4,
           label="0.50 threshold")
ax.set_title("Trial 22 — Per-Class Recall on Test Set  (RAVDESS-only)",
             fontsize=13, fontweight='bold', pad=12)
ax.set_ylabel("Recall", fontsize=11)
ax.set_ylim(0, 1.05)
ax.grid(True, axis='y', alpha=0.3)
ax.legend(fontsize=9)

# annotate the critical failure
ax.annotate("⚠ Critical\nfailure", xy=(2, 0.04), xytext=(2, 0.22),
            ha='center', color=HIGH, fontsize=9, fontweight='bold',
            arrowprops=dict(arrowstyle="->", color=HIGH, lw=1.2))

plt.tight_layout()
out = os.path.join(GRAPHS, "p3_recall_trial22.png")
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {out}")

print("\nAll 4 Trial 22 graphs generated successfully.")
