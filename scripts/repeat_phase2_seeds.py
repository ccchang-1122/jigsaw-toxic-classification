"""Select diagnostics before retesting them with seeds 123 and 2026."""
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from src.dataset import development_splits
from src.phase2.common import OUT, RARE, metrics, results, run_dir, target_matrix, validate_predictions
from src.phase2.input import token_lengths
from src.utils import ROOT, write_json

DEST = OUT / "repeated_seeds"
SEEDS = (42, 123, 2026)
KEYS = ("macro_roc_auc", "macro_ap", "macro_f1", "micro_f1", "rare_macro_ap", "rare_macro_roc_auc", "rare_mean_recall")


def select():
    length = pd.read_csv(OUT / "sequence_length/length_group_metrics.csv")
    chosen = length[(length.length_group == "129+") & length.experiment.isin(("A-CNN-064", "A-CNN-256", "A-CNN-512"))]
    chosen = chosen.sort_values(["macro_roc_auc", "macro_ap", "experiment"], ascending=[False, False, True]).iloc[0]
    loss = pd.read_csv(OUT / "class_imbalance/loss_comparison.csv")
    winner = loss[loss.experiment != "C-BCE"].sort_values(
        ["rare_macro_ap", "macro_roc_auc", "experiment"], ascending=[False, False, True]).iloc[0]
    return {"original": "C-BCE", "selected_length": str(chosen.experiment), "selected_loss": str(winner.experiment),
            "length_rule": "Among altered-length TextCNNs maximize macro ROC-AUC on all validation rows above 128 tokens, tie on subgroup macro AP, then ID.",
            "loss_rule": "Among altered objectives maximize mean AP across the three rare labels, tie on overall macro ROC-AUC, then ID.",
            "configurations_selected_using_seed_42": True, "seeds": list(SEEDS)}


def main():
    t = perf_counter()
    selection = select()
    write_json(DEST / "selection.json", selection)
    print(f"Repeated-seed selection: {selection['selected_length']} and {selection['selected_loss']}", flush=True)
    rows, label_rows = [], []
    for name in (selection["original"], selection["selected_length"], selection["selected_loss"]):
        for seed in SEEDS:
            if seed != SEEDS[0]:
                subprocess.run([sys.executable, "-u", "-m", "scripts.train_phase2_cnn", "single",
                                "--run", name, "--seed", str(seed)], cwd=ROOT, check=True, timeout=900)
            row = results(name, seed)
            rare = [p for p in row["per_label"] if p["label"] in RARE]
            rows.append({"experiment": name, "seed": seed, **{key: row["overall"][key] for key in KEYS[:4]},
                         "rare_macro_ap": np.mean([p["average_precision"] for p in rare]),
                         "rare_macro_roc_auc": np.mean([p["roc_auc"] for p in rare]),
                         "rare_mean_recall": np.mean([p["recall"] for p in rare]),
                         **{key: row["meta"][key] for key in ("best_epoch", "training_seconds", "peak_allocated_mib", "checkpoint")}})
            label_rows.extend({"experiment": name, "seed": seed, **p} for p in row["per_label"])
    table = pd.DataFrame(rows)
    table.to_csv(DEST / "seed_comparison.csv", index=False)
    aggregate = table.groupby("experiment")[list(KEYS)].agg(["mean", "std"])
    aggregate.columns = ["_".join(col) for col in aggregate.columns]
    aggregate.reset_index().to_csv(DEST / "mean_std.csv", index=False)
    pd.DataFrame(label_rows).to_csv(DEST / "per_label_seed_metrics.csv", index=False, na_rep="N/A")
    _, validation = development_splits()
    y = target_matrix(validation)
    lengths = token_lengths(validation)
    long_rows = []
    length_metrics = ("macro_roc_auc", "macro_ap", "macro_f1")
    for name in (selection["original"], selection["selected_length"]):
        for seed in SEEDS:
            p = validate_predictions(run_dir(name, seed) / "validation_predictions.csv", validation)
            for limit in (128, 256):
                mask = lengths > limit
                results_in_bin, _ = metrics(y[mask], p[mask])
                long_rows.append({"experiment": name, "seed": seed, "length_group": f"{limit+1}+",
                                  "rows": int(mask.sum()), **{key: results_in_bin[key] for key in length_metrics}})
    long_frame = pd.DataFrame(long_rows)
    long_frame.to_csv(DEST / "length_seed_comparison.csv", index=False)
    long_stats = long_frame.groupby(["experiment", "length_group"])[list(length_metrics)].agg(["mean", "std"])
    long_stats.columns = ["_".join(col) for col in long_stats.columns]
    long_stats.reset_index().to_csv(DEST / "length_mean_std.csv", index=False)
    write_json(DEST / "analysis.json", {"seconds": perf_counter() - t,
               "note": "SD is sample SD (ddof=1). Split and validation samples are fixed; variability is from training seeds."})


if __name__ == "__main__":
    main()
