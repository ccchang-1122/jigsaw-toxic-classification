"""Build aligned overall and original-length evaluation tables."""
import numpy as np
import pandas as pd

from src.phase2.common import metrics, results, run_dir, target_matrix, validate_predictions
from src.phase2.input import token_lengths
from src.utils import LABELS

BINS = (("1–32", 1, 32), ("33–64", 33, 64), ("65–128", 65, 128), ("129–256", 129, 256),
        ("257–512", 257, 512), ("513+", 513, np.inf))
AGGREGATES = (("129+", 129, np.inf), ("257+", 257, np.inf))
SCORES = ("macro_roc_auc", "micro_roc_auc", "macro_ap", "micro_ap", "macro_f1", "micro_f1",
          "hamming_loss", "subset_accuracy", "bce_log_loss")
COSTS = ("training_seconds", "inference_model_only_seconds", "inference_end_to_end_seconds",
         "peak_allocated_mib", "peak_reserved_mib", "parameters", "best_epoch", "epochs", "source",
         "process_peak_rss_mib", "delta_host_swap_mib")


def overall_table(names, val_lengths, train_lengths):
    rows = []
    for name in names:
        record = results(name)
        meta, overall = record["meta"], record["overall"]
        cap = meta.get("max_seq_len")
        rows.append({"experiment": name, "model": meta["kind"], "seed": meta["seed"], "rows": overall["rows"],
                     "max_seq_len": cap, "strategy": meta["strategy"],
                     "validation_truncation_ratio": float((val_lengths > cap).mean()) if cap else 0,
                     "training_truncation_ratio": float((train_lengths > cap).mean()) if cap else 0,
                     **{key: overall[key] for key in SCORES}, **{key: meta.get(key) for key in COSTS},
                     "unweighted_bce_from_logits": meta.get("unweighted_bce_from_logits"), "checkpoint": meta["checkpoint"]})
    return pd.DataFrame(rows)


def length_tables(names, val, lengths):
    rows, per_label = [], []
    y = target_matrix(val)
    for name in names:
        p = validate_predictions(run_dir(name) / "validation_predictions.csv", val)
        cap = results(name)["meta"].get("max_seq_len")
        for width, lower, upper in (*BINS, *AGGREGATES):
            mask = (lengths >= lower) & (lengths <= upper)
            if not mask.any():
                continue
            subset, per = metrics(y[mask], p[mask])
            header = {"experiment": name, "length_group": width, "rows": int(mask.sum()),
                      "is_aggregate": (width, lower, upper) in AGGREGATES,
                      "truncation_ratio": float((lengths[mask] > cap).mean()) if cap else 0}
            warning = ",".join(item["label"] for item in per
                               if min(item["positive_support"], item["negative_support"]) < 10)
            rows.append({**header, **{key: subset[key] for key in SCORES},
                         **{f"{item['label']}_positives": item["positive_support"] for item in per},
                         "limited_support_labels_lt10": warning})
            per_label.extend({**header, **item,
                              "limited_support_lt10": min(item["positive_support"], item["negative_support"]) < 10}
                             for item in per)
    return pd.DataFrame(rows), pd.DataFrame(per_label)
