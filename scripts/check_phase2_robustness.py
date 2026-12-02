"""Replay Phase 1 overlap exclusions and compute paired validation bootstrap intervals."""
from time import perf_counter

import numpy as np
import pandas as pd

from src.dataset import development_splits
from src.phase2.bootstrap import BootstrapScores
from src.phase2.common import BASE, CHAR_SEQUENCE, CNN_SEQUENCE, LOSSES, OUT, RARE, TRUNCATION, metrics, run_dir, target_matrix, validate_predictions
from src.preprocessing import normalize_duplicate_text
from src.utils import LABELS, OUTPUTS, read_json, write_json

DEST = OUT / "robustness"


def overlap(train, val):
    allowed = set(train.id)
    near = pd.read_csv(OUTPUTS / "eda/near_duplicate_pairs.csv", dtype={"id_a": str, "id_b": str})
    overlap_near_ids = set(near.loc[near.id_a.isin(allowed), "id_b"]) | set(near.loc[near.id_b.isin(allowed), "id_a"])
    overlap_near = val.id.isin(overlap_near_ids).to_numpy()
    normalized = set(train.comment_text.map(normalize_duplicate_text))
    overlap_norm = val.comment_text.map(normalize_duplicate_text).isin(normalized).to_numpy()
    expected = read_json(OUTPUTS / "error_analysis/validation_duplicate_sensitivity.json")
    actual = (int(overlap_near.sum()), int(overlap_norm.sum()), int((overlap_near | overlap_norm).sum()))
    if actual != tuple(expected[key] for key in ("detected_near_overlap_rows", "normalized_overlap_rows", "union_excluded_rows")):
        raise ValueError("Recreated overlap IDs do not reproduce Phase 1 overlap counts")
    pd.DataFrame({"id": val.id, "detected_near_overlap": overlap_near, "normalized_overlap": overlap_norm,
                  "phase1_union": overlap_near | overlap_norm}).to_csv(DEST / "validation_overlap_ids.csv", index=False)
    return {"full_validation": np.ones(len(val), dtype=bool), "exclude_detected_near": ~overlap_near,
            "exclude_phase1_normalized_or_near": ~(overlap_near | overlap_norm)}


def duplicate_table(y, probabilities, masks):
    rows = []
    historical_names = {"word_lr": "B1_word_lr", "A-CHAR-FULL": "B2_char_lr", "A-CNN-128": "V1_textcnn"}
    history = pd.read_csv(OUTPUTS / "error_analysis/validation_duplicate_sensitivity.csv").set_index(["subset", "model"])
    for name, p in probabilities.items():
        for key, mask in masks.items():
            overall, per = metrics(y[mask], p[mask])
            if key == "exclude_phase1_normalized_or_near" and name in historical_names:
                expected = history.loc[("exclude_normalized_and_detected_near", historical_names[name])]
                np.testing.assert_allclose([overall[k] for k in ("macro_roc_auc", "macro_ap", "macro_f1")],
                                           [expected[k] for k in ("macro_roc_auc", "macro_ap", "macro_f1")], atol=1e-12, rtol=0)
            rows.append({"experiment": name, "subset": key, **overall,
                         "rare_macro_ap": np.mean([r["average_precision"] for r in per if r["label"] in RARE]),
                         "undefined_auc_labels": ",".join(r["label"] for r in per if r["roc_auc"] is None)})
    frame = pd.DataFrame(rows)
    for key in ("macro_roc_auc", "macro_ap", "macro_f1"):
        frame[f"{key}_rank"] = frame.groupby("subset")[key].rank(method="min", ascending=False).astype("Int64")
    return frame


def paired_interval(y, prob_a, prob_b, decisions_a, decisions_b, metric, indices, seed=42, repetitions=400):
    rng = np.random.default_rng(seed)
    a = BootstrapScores(y, prob_a, decisions_a)
    b = BootstrapScores(y, prob_b, decisions_b)
    n = len(y)
    unit = np.ones(n, dtype=np.int64)
    observed = a.value(metric, unit, indices) - b.value(metric, unit, indices)
    differences = []
    for _ in range(repetitions):
        w = np.bincount(rng.integers(0, n, size=n), minlength=n)
        d = a.value(metric, w, indices) - b.value(metric, w, indices)
        if np.isfinite(d):
            differences.append(d)
    low, high = np.quantile(differences, [.025, .975])
    return {"difference": observed, "ci95_lower": float(low), "ci95_upper": float(high),
            "requested_replicates": repetitions, "valid_replicates": len(differences), "sample_rows": n, "bootstrap_seed": seed}


def oof_decisions(key, val):
    path = OUT / "threshold/oof" / f"{key}.csv"
    frame = pd.read_csv(path, dtype={"id": str}).set_index("id")
    if not frame.index.is_unique or set(frame.index) != set(val.id):
        raise ValueError("OOF IDs not aligned")
    return frame.loc[val.id, [f"per_label_{label}" for label in LABELS]].to_numpy(dtype=bool)


def main():
    t = perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)
    from src.phase2.input import token_lengths
    train, val = development_splits()
    y = target_matrix(val)
    masks = overlap(train, val)
    paths = {name: run_dir(name) for name in (*CNN_SEQUENCE, *CHAR_SEQUENCE, *TRUNCATION, *LOSSES)}
    paths["word_lr"] = BASE["word_lr"][0]
    p = {name: validate_predictions(folder / "validation_predictions.csv", val) for name, folder in paths.items()}
    duplicate_table(y, p, masks).to_csv(DEST / "duplicate_sensitivity.csv", index=False, na_rep="N/A")
    selected = read_json(OUT / "repeated_seeds/selection.json")
    val_lengths = token_lengths(val)
    full = masks["full_validation"]
    all_labels = list(range(len(LABELS)))
    rare = [LABELS.index(label) for label in RARE]
    pairs = [
        (selected["selected_length"], "A-CNN-128", "macro_roc_auc", "all", full, all_labels, "fixed"),
        (selected["selected_length"], "A-CNN-128", "macro_roc_auc", "129+", val_lengths > 128, all_labels, "fixed"),
        (selected["selected_length"], "A-CNN-128", "macro_roc_auc", "257+", val_lengths > 256, all_labels, "fixed"),
        (selected["selected_length"], "A-CHAR-FULL", "macro_roc_auc", "257+", val_lengths > 256, all_labels, "fixed"),
        (selected["selected_length"], selected["selected_length"].replace("CNN", "CHAR"), "macro_ap", "257+",
         val_lengths > 256, all_labels, "fixed"),
        (selected["selected_loss"], "C-BCE", "macro_ap", "rare_labels", full, rare, "fixed"),
        ("A-CHAR-FULL", "A-CNN-128", "macro_ap", "all", full, all_labels, "fixed"),
        ("A-CHAR-FULL", "A-CNN-128", "macro_f1", "all", full, all_labels, "per_label_oof"),
    ]
    oof = {"A-CHAR-FULL": oof_decisions("char_lr", val), "A-CNN-128": oof_decisions("textcnn", val)}
    record = []
    for a, b, metric, scope, mask, label_ids, rule in pairs:
        a_pred = (oof[a] if rule == "per_label_oof" else p[a] >= .5)[mask]
        b_pred = (oof[b] if rule == "per_label_oof" else p[b] >= .5)[mask]
        interval = paired_interval(y[mask], p[a][mask], p[b][mask], a_pred, b_pred, metric, label_ids)
        record.append({"model_a": a, "model_b": b, "metric": metric, "scope": scope, "decision_rule": rule, **interval})
        print(record[-1], flush=True)
    pd.DataFrame(record).to_csv(DEST / "paired_bootstrap.csv", index=False)
    write_json(DEST / "analysis.json", {"seconds": perf_counter() - t,
               "interpretation": "Percentile intervals for paired row resampling of fixed validation predictions. Near duplicate clusters can violate row independence. Thresholds and checkpoints are not refitted inside resamples; model selection used these development data."})


if __name__ == "__main__":
    main()
