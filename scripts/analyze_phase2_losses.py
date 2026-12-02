"""Analyze fixed BCE/Focal controls and paired cross-fitted thresholds."""
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.analyze_phase2_thresholds import curate_probability_stats
from src.dataset import development_splits
from src.metrics import _ap, _auc
from src.phase2.common import LOSSES, OUT, RARE, results, run_dir, target_matrix, validate_predictions
from src.phase2.thresholds import evaluate_cross_fitted, write_oof
from src.utils import LABELS, write_json

DEST = OUT / "class_imbalance"


def figure(fig, name, title):
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(DEST / "figures" / f"{name}.png", dpi=145)
    plt.close(fig)


def plotting(comparison, per, n):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    labels = [name.removeprefix("C-") for name in comparison.experiment]
    for ax, key in zip(axes, ("macro_roc_auc", "macro_ap", "macro_f1"), strict=True):
        ax.bar(labels, comparison[key])
        ax.tick_params(axis="x", rotation=35)
        ax.set(ylabel=key.replace("_", " "))
    figure(fig, "objective_comparison", f"Same 128-token TextCNN • validation n={n:,} • fixed threshold 0.5")

    for score in ("average_precision", "recall"):
        fig, ax = plt.subplots(figsize=(10.5, 4.8))
        pivot = per.pivot(index="label", columns="experiment", values=score).reindex(index=LABELS, columns=LOSSES)
        pivot.plot.bar(rot=20, ax=ax)
        ax.set(ylabel=score.replace("_", " "), xlabel="")
        ax.legend(fontsize=8, ncol=3)
        figure(fig, f"label_{score}", f"Validation n={n:,} • six labels • recall uses threshold 0.5")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, key in zip(axes, ("fp", "fn"), strict=True):
        pivot = per.pivot(index="label", columns="experiment", values=key).reindex(index=LABELS, columns=LOSSES)
        pivot.plot.bar(rot=24, ax=ax, legend=(key == "fp"))
        ax.set(ylabel=f"{key.upper()} count", xlabel="")
    axes[0].legend(fontsize=7, ncol=2)
    figure(fig, "false_positives_negatives", f"Validation n={n:,} • fixed threshold 0.5")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.7))
    for ax, name in zip(axes.flat, LOSSES, strict=True):
        hist = pd.read_csv(run_dir(name) / "training_history.csv")
        ax.plot(hist.epoch, hist.training_loss, marker=".", label="Train objective")
        ax.plot(hist.epoch, hist.validation_unweighted_bce, marker=".", label="Val unweighted BCE")
        ax.set(title=name, xlabel="Epoch", ylabel="Loss")
        ax.legend(fontsize=7)
    figure(fig, "learning_curves", f"Validation n={n:,} • training objectives have different scales")


def main():
    start = perf_counter()
    (DEST / "figures").mkdir(parents=True, exist_ok=True)
    train, val = development_splits()
    y, train_y = target_matrix(val), target_matrix(train)
    fold_map = pd.read_csv(OUT / "threshold/fold_assignments.csv", dtype={"id": str}).set_index("id")
    if not fold_map.index.is_unique or set(fold_map.index) != set(val.id):
        raise ValueError("The threshold fold IDs differ from Phase 1 validation")
    folds = fold_map.loc[val.id, "fold"].to_numpy()
    comparison, weights, fixed_per, threshold_summary, threshold_labels, thresholds, fold_metrics = [], [], [], [], [], [], []
    calibration, boundary_results = [], []
    baseline = validate_predictions(run_dir("C-BCE") / "validation_predictions.csv", val)
    for name in LOSSES:
        run = results(name)
        meta, overall, per = run["meta"], run["overall"], run["per_label"]
        p = validate_predictions(run_dir(name) / "validation_predictions.csv", val)
        rare = [item for item in per if item["label"] in RARE]
        comparison.append({"experiment": name, "objective": meta["objective"], **overall,
                           "rare_macro_ap": np.mean([item["average_precision"] for item in rare]),
                           "rare_macro_roc_auc": np.mean([item["roc_auc"] for item in rare]),
                           "rare_mean_recall": np.mean([item["recall"] for item in rare]),
                           "rare_total_fp": sum(item["fp"] for item in rare),
                           **{key: meta[key] for key in ("seed", "gamma", "best_epoch", "epochs", "parameters",
                                  "training_seconds", "peak_allocated_mib", "peak_reserved_mib",
                                  "unweighted_bce_from_logits", "checkpoint")}})
        fixed_per.extend({"experiment": name, **item} for item in per)
        for i, label in enumerate(LABELS):
            pos = int(train_y[:, i].sum())
            weights.append({"experiment": name, "label": label, "training_positive": pos,
                            "training_negative": len(train) - pos, "pos_weight": meta["pos_weight"][i], "gamma": meta["gamma"]})
            mask = (baseline[:, i] >= .2) & (baseline[:, i] <= .8)
            yi, pi = y[mask, i], p[mask, i]
            boundary_results.append({"experiment": name, "label": label, "rows": int(mask.sum()),
                                     "positive_support": int(yi.sum()), "negative_support": int(len(yi) - yi.sum()),
                                     "average_precision": _ap(yi, pi) if mask.any() else None,
                                     "roc_auc": _auc(yi, pi) if mask.any() else None,
                                     "rule": "Phase 1 BCE probability in [0.2, 0.8]; same rows per label, diagnostic only"})
        _, cal, _ = curate_probability_stats(y, p)
        calibration.extend({"experiment": name, **row} for row in cal)
        overall_oof, per_oof, cutoff, fold, _, decision = evaluate_cross_fitted(y, p, folds)
        for record in overall_oof:
            rule = record["strategy"]
            rare_oof = [item for item in per_oof if item["strategy"] == rule and item["label"] in RARE]
            threshold_summary.append({"experiment": name, **record,
                                      "rare_mean_recall": np.mean([item["recall"] for item in rare_oof]),
                                      "rare_total_fp": sum(item["fp"] for item in rare_oof)})
        for table, rows in ((threshold_labels, per_oof), (thresholds, cutoff), (fold_metrics, fold)):
            table.extend({"experiment": name, **item} for item in rows)
        write_oof(DEST / "oof" / f"{name}.csv", val.id, folds, y, p, decision)
    comparison_frame = pd.DataFrame(comparison)
    per_frame = pd.DataFrame(fixed_per)
    for name, rows in (("loss_comparison", comparison_frame), ("per_label_metrics", per_frame), ("class_weights", weights),
                       ("threshold_adjusted_comparison", threshold_summary), ("threshold_adjusted_per_label", threshold_labels),
                       ("per_label_thresholds", thresholds), ("fold_metrics", fold_metrics),
                       ("calibration_metrics", calibration), ("bce_boundary_diagnostic", boundary_results)):
        pd.DataFrame(rows).to_csv(DEST / f"{name}.csv", index=False, na_rep="N/A")
    plotting(comparison_frame, per_frame, len(val))
    write_json(DEST / "analysis.json", {"seconds": perf_counter() - start, "rows": len(val),
               "notes": "All six models use the same B fold assignments. The boundary diagnostic selects fixed rows using the original BCE checkpoint and is descriptive."})
    print("Class imbalance comparison, matched OOF thresholds and figures complete.", flush=True)


if __name__ == "__main__":
    main()
