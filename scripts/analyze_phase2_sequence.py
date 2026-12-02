"""Summarize matched-input, length and truncation controls."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.dataset import development_splits
from src.phase2.common import CHAR_SEQUENCE, CNN_SEQUENCE, OUT, TRUNCATION, results
from src.phase2.input import token_lengths
from src.phase2.tables import BINS, COSTS, length_tables, overall_table

OUT_DIR = OUT / "sequence_length"


def save_figure(fig, name):
    fig.tight_layout()
    fig.savefig(OUT_DIR / "figures" / f"{name}.png", dpi=145)
    plt.close(fig)


def make_plots(overall, by_length, count):
    fig, axs = plt.subplots(2, 3, figsize=(12, 7.6))
    keys = ("macro_roc_auc", "macro_ap", "macro_f1", "training_seconds",
            "peak_allocated_mib", "inference_end_to_end_seconds")
    for ax, key in zip(axs.flat, keys, strict=True):
        for kind, subset in overall[overall.experiment.isin((*CNN_SEQUENCE, *CHAR_SEQUENCE[:-1]))].groupby("model"):
            ax.plot(subset.max_seq_len, subset[key], marker="o", label=kind)
        ax.set(xlabel="Visible head tokens", ylabel=key.replace("_", " "), xticks=[64, 128, 256, 512])
        ax.grid(alpha=.22)
    axs[0, 0].legend()
    fig.suptitle(f"Validation n={count:,} • same sample IDs and head boundaries • CPU VRAM N/A")
    save_figure(fig, "sequence_cap_comparison")

    fig, axs = plt.subplots(1, 3, figsize=(13, 4.3))
    display = ("A-CNN-128", "A-CNN-256", "A-CNN-512", "A-CHAR-128", "A-CHAR-FULL")
    for ax, key in zip(axs, ("macro_roc_auc", "macro_ap", "macro_f1"), strict=True):
        for model in display:
            rows = by_length[(by_length.experiment == model) & ~by_length.is_aggregate]
            ax.plot(rows.length_group, rows[key], marker="o", label=model)
        ax.tick_params(axis="x", rotation=25)
        ax.set(ylabel=key.replace("_", " "), xlabel="Original token length")
    axs[0].legend(fontsize=7)
    sample_counts = by_length[(by_length.experiment == display[0]) & ~by_length.is_aggregate].rows.to_list()
    fig.suptitle(f"Fixed original-length groups, n={count:,} • group counts {sample_counts} • rare-label support varies")
    save_figure(fig, "original_length_groups")

    fig, axs = plt.subplots(1, 3, figsize=(11, 4.3))
    trunc = overall.set_index("experiment").loc[list(TRUNCATION)]
    for ax, key in zip(axs, ("macro_roc_auc", "macro_ap", "macro_f1"), strict=True):
        ax.bar(trunc.index, trunc[key])
        ax.tick_params(axis="x", rotation=20)
        ax.set(ylabel=key.replace("_", " "))
    fig.suptitle(f"128-token retention strategy • validation n={count:,} • head-tail seam is unmasked")
    save_figure(fig, "retention_strategies")


def main():
    (OUT_DIR / "figures").mkdir(parents=True, exist_ok=True)
    train, val = development_splits()
    train_lengths, val_lengths = token_lengths(train), token_lengths(val)
    if (val_lengths == 0).any():
        raise ValueError("Empty text would require an extra validation length bin")
    names = (*CNN_SEQUENCE, *CHAR_SEQUENCE, *TRUNCATION)
    overall = overall_table(names, val_lengths, train_lengths)
    by_length, per = length_tables(names, val, val_lengths)
    overall.to_csv(OUT_DIR / "experiment_comparison.csv", index=False, na_rep="N/A")
    by_length.to_csv(OUT_DIR / "length_group_metrics.csv", index=False, na_rep="N/A")
    per.to_csv(OUT_DIR / "length_group_per_label.csv", index=False, na_rep="N/A")
    trunc = overall[overall.experiment.isin(TRUNCATION)]
    trunc.to_csv(OUT_DIR / "truncation_comparison.csv", index=False, na_rep="N/A")
    overall[["experiment", "model", "max_seq_len", "strategy", *COSTS]].to_csv(
        OUT_DIR / "computational_cost.csv", index=False, na_rep="N/A")
    history = []
    for name in (*CNN_SEQUENCE, *TRUNCATION):
        from src.phase2.common import run_dir
        frame = pd.read_csv(run_dir(name) / "training_history.csv")
        best = results(name)["meta"]["best_epoch"]
        loss_col = "validation_unweighted_bce"
        history.append({"experiment": name, "minimum_bce_epoch": int(frame.loc[frame[loss_col].idxmin(), "epoch"]),
                        "best_auc_epoch": best, "peak_roc_auc": frame.validation_macro_roc_auc.max(),
                        "last_roc_auc": frame.validation_macro_roc_auc.iloc[-1],
                        "auc_drop_after_peak": frame.validation_macro_roc_auc.max() - frame.validation_macro_roc_auc.iloc[-1],
                        "minimum_val_bce": frame[loss_col].min(), "last_val_bce": frame[loss_col].iloc[-1],
                        "last_train_objective": frame.training_loss.iloc[-1]})
    pd.DataFrame(history).to_csv(OUT_DIR / "overfitting.csv", index=False)
    make_plots(overall, by_length, len(val))
    print("Sequence length and matched-input analysis complete.", flush=True)


if __name__ == "__main__":
    main()
