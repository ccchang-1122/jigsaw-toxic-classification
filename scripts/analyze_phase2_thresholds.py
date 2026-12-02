"""Analyze original score distributions, calibration, and cross-fitted thresholds."""
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.dataset import development_splits
from src.phase2.common import BASE, OUT, target_matrix, validate_predictions
from src.phase2.thresholds import FALLBACK, TIE_RULE, confusion_curve, evaluate_cross_fitted, fold_ids, ratio, write_oof
from src.utils import LABELS, write_json

DEST = OUT / "threshold"
COLORS = {"word_lr": "#4477AA", "char_lr": "#228855", "textcnn": "#CC5533"}


def curate_probability_stats(y, p):
    summary, calibration, bins = [], [], []
    for i, label in enumerate(LABELS):
        actual, score = y[:, i], p[:, i]
        for status in (0, 1):
            values = score[actual == status]
            summary.append({"label": label, "actual": status, "n": len(values), "mean": values.mean(),
                            "median": np.median(values), "below_0_5_fraction": (values < 0.5).mean(),
                            **{f"q{int(q*100):02}": float(np.quantile(values, q)) for q in (0,.01,.05,.25,.75,.95,.99,1)}})
        assigned = np.minimum((score * 10).astype(int), 9)
        expected_error = 0.0
        for idx in range(10):
            mask = assigned == idx
            count = int(mask.sum())
            avg = float(score[mask].mean()) if count else None
            rate = float(actual[mask].mean()) if count else None
            if count:
                expected_error += abs(avg-rate) * count / len(y)
            bins.append({"label": label, "bin_lower": idx / 10, "bin_upper": (idx + 1) / 10,
                         "n": count, "mean_probability": avg, "observed_rate": rate})
        safe = np.clip(score, np.finfo(np.float64).eps, 1 - np.finfo(np.float64).eps)
        prevalence = float(actual.mean())
        calibration.append({"label": label, "n": len(y), "positive_count": int(actual.sum()), "mean_probability": float(score.mean()),
                            "prevalence": prevalence, "brier": float(np.mean((score - actual)**2)),
                            "prevalence_only_brier": prevalence * (1 - prevalence), "ece_10_equal_width": expected_error,
                            "bce_log_loss": float(-np.where(actual, np.log(safe), np.log1p(-safe)).mean())})
    return summary, calibration, bins


def save(fig, name, heading):
    fig.suptitle(heading)
    fig.tight_layout()
    fig.savefig(DEST / "figures" / (name + ".png"), dpi=140)
    plt.close(fig)


def plots(y, probs, calibration, threshold_curves, comparison):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    edges = np.linspace(0, 1, 22)
    for i, ax in enumerate(axes.flat):
        for name, p in probs.items():
            for mask, style in ((y[:, i] == 0, "--"), (y[:, i] == 1, "-")):
                ax.hist(p[mask, i], bins=edges, histtype="step", density=True, linestyle=style,
                        color=COLORS[name], label=f"{name} {'+' if style == '-' else '−'}")
        ax.axvline(0.5, lw=0.7, color="grey")
        ax.set(title=f"{LABELS[i]} • positives {y[:,i].sum()}", xlabel="Predicted probability",
               ylabel="Density", yscale="symlog")
    axes[0, 0].legend(fontsize=7)
    save(fig, "probability_distributions", f"Validation n={len(y):,} • positive (solid), negative (dashed)")

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for i, ax in enumerate(axes.flat):
        for name, p in probs.items():
            precision, recall, _ = precision_recall_curve(y[:, i], p[:, i])
            ax.step(recall, precision, where="post", color=COLORS[name], label=name)
        ax.set(title=f"{LABELS[i]} • positives {y[:,i].sum()}", xlabel="Recall", ylabel="Precision")
    axes[0, 0].legend(fontsize=8)
    save(fig, "precision_recall_curves", f"Validation n={len(y):,} • original scores")

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for label, ax in zip(LABELS, axes.flat, strict=True):
        for name, subset in calibration[(calibration.label == label) & (calibration.n > 0)].groupby("model"):
            ax.plot(subset.mean_probability, subset.observed_rate, marker="o", color=COLORS[name], label=name)
        ax.plot([0, 1], [0, 1], alpha=.65, color="grey", ls="--")
        ax.set(title=label, xlabel="Mean probability", ylabel="Observed fraction", xlim=(0,1), ylim=(0,1))
    axes[0, 0].legend(fontsize=8)
    save(fig, "reliability_diagrams", f"Validation n={len(y):,} • 10 equal-width bins • sparse bins can be noisy")

    for score in ("f1", "recall", "fpr"):
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        for label, ax in zip(LABELS, axes.flat, strict=True):
            for name, subset in threshold_curves[threshold_curves.label == label].groupby("model"):
                ax.plot(subset.threshold, subset[score], color=COLORS[name], label=name)
            ax.axvline(0.5, lw=0.7, color="grey")
            ax.set(title=label, xlabel="Threshold", ylabel=score.upper(), xscale="symlog")
        axes[0, 0].legend(fontsize=8)
        save(fig, "threshold_" + score, f"Validation n={len(y):,} • descriptive threshold sweep, not held-out results")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for key, ax in zip(("macro_f1", "micro_f1"), axes, strict=True):
        pivot = comparison.pivot(index="model", columns="strategy", values=key).reindex(columns=["fixed", "global", "per_label"])
        pivot.plot.bar(ax=ax, rot=0)
        ax.set(ylabel=key.replace("_", " "), xlabel="")
    save(fig, "fixed_vs_cross_fitted", f"Validation n={len(y):,} • held-out OOF decisions; development estimates")


def main():
    t = perf_counter()
    (DEST / "figures").mkdir(parents=True, exist_ok=True)
    _, val = development_splits()
    y = target_matrix(val)
    folds = fold_ids(y)
    pd.DataFrame({"id": val.id, "fold": folds}).to_csv(DEST / "fold_assignments.csv", index=False)
    rows = {key: [] for key in ("threshold_comparison", "per_label_thresholds", "per_label_metrics", "fold_metrics",
                               "fold_per_label_metrics", "probability_statistics", "calibration_metrics",
                               "reliability_bins", "threshold_curves")}
    all_prob = {}
    grid = np.unique(np.r_[0., np.geomspace(.0001, .1, 80), np.linspace(.1, 1, 91)])
    for name, (path, _) in BASE.items():
        p = all_prob[name] = validate_predictions(path / "validation_predictions.csv", val)
        overall, per, chosen, fold, fold_per, decisions = evaluate_cross_fitted(y, p, folds)
        stats, cal, bins = curate_probability_stats(y, p)
        curves = []
        for i, label in enumerate(LABELS):
            tp, fp, fn, tn = confusion_curve(y[:, i], p[:, i], grid)
            for j, value in enumerate(grid):
                curves.append({"label": label, "threshold": float(value), "f1": float(ratio(2*tp, 2*tp+fp+fn)[j]),
                               "recall": float(ratio(tp, tp+fn)[j]), "fpr": float(ratio(fp, fp+tn)[j])})
        for key, value in zip(rows, (overall, chosen, per, fold, fold_per, stats, cal, bins, curves), strict=True):
            rows[key].extend({"model": name, **row} for row in value)
        write_oof(DEST / "oof" / f"{name}.csv", val.id, folds, y, p, decisions)
    frames = {key: pd.DataFrame(value) for key, value in rows.items()}
    for key, frame in frames.items():
        frame.to_csv(DEST / f"{key}.csv", index=False, na_rep="N/A")
    frames["per_label_thresholds"].groupby(["model", "strategy", "label"]).threshold.agg(
        ["mean", "std", "min", "max"]).reset_index().to_csv(DEST / "threshold_stability.csv", index=False)
    plots(y, all_prob, frames["reliability_bins"], frames["threshold_curves"], frames["threshold_comparison"])
    write_json(DEST / "protocol.json", {"seed": 42, "folds": 5, "stratification": "Iterative multilabel stratification",
               "calibration_search": "Exact observed score decision boundaries and 0/.5/1; global objective macro F1.",
               "cutoff_comparison": "score >= threshold", "tie_break": TIE_RULE, "fallback": FALLBACK,
               "validation_checkpoint_selection_caveat": True, "seconds": perf_counter() - t})
    print("Cross-fitted threshold evaluation, OOF predictions, reliability and distribution figures complete.", flush=True)


if __name__ == "__main__":
    main()
