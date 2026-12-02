"""Read and evaluate saved validation predictions by sample ID."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.metrics import classification_metrics
from src.utils import LABELS, write_json

P_COLS = [f"p_{label}" for label in LABELS]


def predictions_table(ids, targets, probabilities):
    frame = pd.DataFrame(targets.astype(int), columns=LABELS)
    frame.insert(0, "id", list(ids))
    frame[P_COLS] = probabilities
    return frame


def write_evaluation(frame, out, threshold=0.5, plots=True):
    out.mkdir(parents=True, exist_ok=True)
    overall, per_label = classification_metrics(frame[list(LABELS)].to_numpy(), frame[P_COLS].to_numpy(), threshold)
    write_json(out / "metrics.json", {"overall": overall, "per_label": per_label})
    label_table = pd.DataFrame(per_label)
    label_table.to_csv(out / "per_label_metrics.csv", index=False)
    label_table[["label", "tn", "fp", "fn", "tp"]].to_csv(out / "confusion_matrices.csv", index=False)
    if plots:
        fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
        for ax, row in zip(axes.flat, per_label, strict=True):
            matrix = [[row["tn"], row["fp"]], [row["fn"], row["tp"]]]
            ax.imshow(matrix, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{matrix[i][j]:,}", ha="center", va="center",
                            color="white" if matrix[i][j] > max(row["tn"], row["fp"], row["fn"], row["tp"]) / 2 else "black")
            ax.set(title=row["label"], xlabel="Predicted", ylabel="Actual", xticks=[0, 1], yticks=[0, 1])
        fig.tight_layout()
        fig.savefig(out / "confusion_matrices.png", dpi=130)
        plt.close(fig)
    return overall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = pd.read_csv(args.predictions, dtype={"id": str})
    if not frame.id.is_unique:
        raise ValueError("Duplicate prediction IDs")
    write_evaluation(frame, args.output)


if __name__ == "__main__":
    main()
