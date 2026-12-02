"""Verify historical validation artifacts and record their immutable fingerprints."""
import argparse
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from src.dataset import development_splits
from src.phase2.common import BASE, OUT, metrics, relative, target_matrix, validate_predictions
from src.utils import CHECKPOINTS, LABELS, OUTPUTS, PROCESSED, ROOT, SPLITS, read_json, sha256_file, write_json

REQUIRED = [
    "phase1_summary.md", "eda/eda_summary.md", "baseline_comparison.csv", "computational_cost.csv",
    "textcnn/training_history.csv", "error_analysis/length_bins.csv", "error_analysis/per_label_errors.csv",
    "error_analysis/validation_duplicate_sensitivity.csv",
]
P1_CODE = [
    "src/dataset.py", "src/preprocessing.py", "src/metrics.py", "src/models/textcnn.py", "src/textcnn_pipeline.py",
    "scripts/train_textcnn.py", "scripts/train_baselines.py", "scripts/inference.py", "configs/baseline.yaml",
    "configs/textcnn.yaml",
]


def fingerprints():
    folders = [OUTPUTS / name for name in ("eda", "baselines", "textcnn", "error_analysis")]
    paths = [OUTPUTS / name for name in REQUIRED] + list(CHECKPOINTS.glob("*.pt")) + list(CHECKPOINTS.glob("*.joblib"))
    paths += [ROOT / name for name in P1_CODE]
    paths += [SPLITS / "assignments.csv", PROCESSED / "vocabulary.json"]
    for folder in folders:
        paths += [path for path in folder.rglob("*") if path.is_file()]
    return {relative(path): sha256_file(path) for path in sorted(set(paths))}


def assert_prior_unchanged():
    before = read_json(OUT / "audit/phase1_fingerprints.json")
    after = fingerprints()
    if before != after:
        changed = [key for key in sorted(before.keys() | after.keys()) if before.get(key) != after.get(key)]
        raise ValueError(f"Historical artifact fingerprint changed: {changed}")


def check_claim(actual, displayed, places):
    if f"{actual:.{places}f}" != f"{displayed:.{places}f}":
        raise ValueError(f"Phase 1 discrepancy: reported {displayed}, measured {actual}")


def audit():
    start = perf_counter()
    _, val = development_splits()
    y = target_matrix(val)
    expected = {
        "word_lr": (.9748, .5934, .4171, .6356),
        "char_lr": (.9801, .6295, .4627, .6815),
        "textcnn": (.9720, .5838, .5530, .7090),
    }
    saved = pd.read_csv(OUTPUTS / "baseline_comparison.csv")
    measured = {}
    for (name, (folder, _)), baseline_index in zip(BASE.items(), (1, 2, 4), strict=True):
        p = validate_predictions(folder / "validation_predictions.csv", val)
        if np.isin(p, (0, 1)).all():
            raise ValueError("Expected original probabilities")
        overall, _ = metrics(y, p)
        for field, column, quoted in zip(("macro_roc_auc", "macro_ap", "macro_f1", "micro_f1"),
                                          ("Macro_ROC_AUC", "Macro_AP", "Macro_F1", "Micro_F1"),
                                          expected[name], strict=True):
            check_claim(overall[field], quoted, 4)
            np.testing.assert_allclose(overall[field], saved.iloc[baseline_index][column], rtol=0, atol=1e-12)
        measured[name] = overall
    lengths = pd.read_csv(OUTPUTS / "error_analysis/length_bins.csv").set_index(["model", "length_bin"])
    for model, bin_name, score in (("V1_textcnn", "65-128", .9834), ("V1_textcnn", "257+", .9577),
                                   ("B2_char_lr", "257+", .9811)):
        check_claim(lengths.loc[(model, bin_name), "macro_roc_auc"], score, 4)
    classes = pd.read_csv(OUTPUTS / "error_analysis/per_label_errors.csv").set_index(["model", "label"])
    threat = classes.loc[("V1_textcnn", "threat")]
    check_claim(100 * threat.recall, 26.04, 2)
    if (threat.fn, threat.positive_support) != (71, 96):
        raise ValueError("Phase 1 threat count discrepancy")
    truncation = pd.read_csv(OUTPUTS / "eda/truncation.csv").query("label_positive_subset == 'all' and max_seq_len == 128")
    check_claim(100 * truncation.iloc[0].truncation_ratio, 16.54, 2)
    hist = pd.read_csv(OUTPUTS / "textcnn/training_history.csv")
    if hist.loc[hist.validation_macro_roc_auc.idxmax(), "epoch"] != 3 or hist.iloc[-1].validation_loss <= hist.validation_loss.min():
        raise ValueError("Phase 1 epoch or validation loss trend discrepancy")
    check_claim(saved.iloc[4].Training_Time, 41.59, 2)
    if read_json(OUTPUTS / "textcnn/inference_consistency.json")["status"] != "PASS":
        raise ValueError("Historical independent inference did not pass")
    destination = OUT / "audit/phase1_fingerprints.json"
    if destination.exists():
        assert_prior_unchanged()
    else:
        write_json(destination, fingerprints())
    write_json(OUT / "audit/phase1_audit.json", {"status": "PASS", "validation_rows": len(val),
               "checks": "Spec figures, metric recomputation, label/ID/probability alignment and Phase 1 fingerprints",
               "seconds": perf_counter() - start, "results": measured})
    print("Phase 1 claims agree with archived metrics and raw validation predictions.", flush=True)


def replay_cpu():
    start = perf_counter()
    _, val = development_splits()
    rows = []
    for name in ("word_lr", "char_lr"):
        source, checkpoint = BASE[name]
        data = joblib.load(checkpoint)
        assert tuple(data["labels"]) == LABELS and data["threshold"] == 0.5
        t = perf_counter()
        matrix = data["vectorizer"].transform(val.comment_text)
        score = data["model"].predict_proba(matrix)
        actual = validate_predictions(source / "validation_predictions.csv", val)
        np.testing.assert_allclose(score, actual, rtol=0, atol=1e-12)
        rows.append({"model": name, "validation_rows": len(val), "max_abs_probability_delta": float(np.abs(score-actual).max()),
                     "seconds": perf_counter() - t, "status": "PASS"})
        del matrix, score, data
    write_json(OUT / "audit/cpu_replay.json", {"status": "PASS", "rows": rows, "seconds": perf_counter() - start})
    print("Word and character checkpoints reproduced all historical validation probabilities.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "cpu-replay", "unchanged"))
    args = parser.parse_args()
    {"audit": audit, "cpu-replay": replay_cpu, "unchanged": assert_prior_unchanged}[args.stage]()


if __name__ == "__main__":
    main()
