"""
Regenerate training & validation loss and metric curves directly from
results/training/training_results.csv (real Kaggle Tesla T4 training log).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    csv_path = root / "results" / "training" / "training_results.csv"
    out_path = root / "results" / "training" / "training_curves.png"

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    epochs = df["epoch"]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    fig.suptitle("YOLOv8n VisDrone2019-DET Training Curves (60 Epochs, Tesla T4)", fontsize=14, fontweight="bold")

    # Row 1: Box, Cls, DFL loss (train vs val)
    for ax, loss_key, title in zip(
        axes[0],
        ["box_loss", "cls_loss", "dfl_loss"],
        ["Box Loss", "Classification Loss", "DFL Loss"],
    ):
        ax.plot(epochs, df[f"train/{loss_key}"], label="Train", linewidth=2, color="#1f77b4")
        ax.plot(epochs, df[f"val/{loss_key}"], label="Val", linewidth=2, color="#ff7f0e")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        ax.legend()

    # Row 2: Precision/Recall, mAP50, mAP50-95
    axes[1, 0].plot(epochs, df["metrics/precision(B)"], label="Precision", linewidth=2, color="#2ca02c")
    axes[1, 0].plot(epochs, df["metrics/recall(B)"], label="Recall", linewidth=2, color="#d62728")
    axes[1, 0].set_title("Validation Precision & Recall")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Score")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    axes[1, 1].plot(epochs, df["metrics/mAP50(B)"], linewidth=2, color="#9467bd")
    axes[1, 1].set_title("Validation mAP@0.5")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("mAP@0.5")
    axes[1, 1].grid(True, alpha=0.3)

    axes[1, 2].plot(epochs, df["metrics/mAP50-95(B)"], linewidth=2, color="#8c564b")
    axes[1, 2].set_title("Validation mAP@0.5:0.95")
    axes[1, 2].set_xlabel("Epoch")
    axes[1, 2].set_ylabel("mAP@0.5:0.95")
    axes[1, 2].grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[PASS] Saved training curves from {csv_path} -> {out_path}")


if __name__ == "__main__":
    main()
