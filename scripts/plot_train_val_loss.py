"""
Generate a dedicated Training vs Validation Loss figure (Box, Cls, DFL losses)
directly from the real 60-epoch training CSV (results/training/training_results.csv).
Does not modify the original CSV.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    csv_path = root / "results" / "training" / "training_results.csv"
    out_path = root / "results" / "training" / "train_vs_val_loss_curves.png"

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    epochs = df["epoch"]

    required = [
        "train/box_loss", "val/box_loss",
        "train/cls_loss", "val/cls_loss",
        "train/dfl_loss", "val/dfl_loss",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing loss columns in {csv_path}: {missing}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.suptitle(
        "YOLOv8n VisDrone2019-DET: Training vs Validation Loss Curves (60 Epochs, Tesla T4)",
        fontsize=13,
        fontweight="bold",
    )

    specs = [
        ("box_loss", "Box Loss"),
        ("cls_loss", "Classification Loss"),
        ("dfl_loss", "Distribution Focal Loss (DFL)"),
    ]
    for ax, (key, title) in zip(axes, specs):
        ax.plot(epochs, df[f"train/{key}"], label="Train", linewidth=2.0, color="#1f77b4")
        ax.plot(epochs, df[f"val/{key}"], label="Validation", linewidth=2.0, color="#d62728", linestyle="--")
        best_val_idx = df[f"val/{key}"].idxmin()
        best_ep = int(df.loc[best_val_idx, "epoch"])
        best_val = float(df.loc[best_val_idx, f"val/{key}"])
        ax.scatter([best_ep], [best_val], color="#d62728", s=36, zorder=5, label=f"Min val ({best_val:.3f} @ ep {best_ep})")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[PASS] Saved {out_path} ({len(df)} epochs, zero synthetic data).")


if __name__ == "__main__":
    main()
