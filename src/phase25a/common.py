"""Shared immutable split, historical artifacts, and sparse experiment definitions."""
import hashlib
import json
from pathlib import Path
import re
import resource
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

from src.dataset import development_splits
from src.phase2.common import BASE, OUT as PHASE2, metrics, target_matrix, validate_predictions
from src.phase2.thresholds import evaluate_cross_fitted
from src.utils import LABELS, OUTPUTS, ROOT, SPLITS, read_json, sha256_file, write_json

OUT = OUTPUTS / "phase2_5a"
CACHE = OUT / "cache"
STATES = OUT / "runs"
SEED = 42
BUDGET_SECONDS = 7200


def data():
    train, val = development_splits()
    if (len(train), len(val)) != (127656, 31915):
        raise ValueError("Unexpected Phase 1 split size")
    folds = pd.read_csv(PHASE2 / "threshold/fold_assignments.csv", dtype={"id": str}).set_index("id")
    if not folds.index.is_unique or set(folds.index) != set(val.id) or set(folds.fold) != {1, 2, 3, 4, 5}:
        raise ValueError("Phase 2 fold map does not match original validation")
    return train, val, folds.loc[val.id].fold.to_numpy()


def historical(key, val):
    folder, checkpoint = BASE[key]
    payload = joblib.load(checkpoint)
    if tuple(payload["labels"]) != LABELS or payload["threshold"] != .5:
        raise ValueError("Invalid historical LR checkpoint label mapping")
    predictions = validate_predictions(folder / "validation_predictions.csv", val)
    return payload["vectorizer"], payload["model"], predictions


def save_sparse(path, matrix):
    if not sparse.isspmatrix_csr(matrix):
        raise ValueError("Only CSR representations are supported")
    path.mkdir(parents=True, exist_ok=True)
    for key in ("data", "indices", "indptr"):
        np.save(path / f"{key}.npy", getattr(matrix, key), allow_pickle=False)
    write_json(path / "shape.json", list(matrix.shape))


def load_sparse(path):
    arrays = [np.load(path / f"{key}.npy", mmap_mode="r", allow_pickle=False)
              for key in ("data", "indices", "indptr")]
    return sparse.csr_matrix(tuple(arrays), shape=tuple(read_json(path / "shape.json")), copy=False)


def csr_details(matrix, prefix=""):
    rows, cols = matrix.shape
    return {prefix + key: value for key, value in {
        "rows": rows, "features": cols, "matrix_shape": f"{rows}x{cols}", "nnz": int(matrix.nnz),
        "density": float(matrix.nnz / (rows * cols)), "mean_active": float(matrix.nnz / rows),
        "rows_with_features_fraction": float(np.mean(np.diff(matrix.indptr) > 0)),
        "data_bytes": matrix.data.nbytes, "indices_bytes": matrix.indices.nbytes, "indptr_bytes": matrix.indptr.nbytes,
        "csr_bytes": matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes,
    }.items()}


def coef(model):
    coeff = np.vstack([x.coef_.ravel() for x in model.estimators_])
    intercept = np.concatenate([x.intercept_ for x in model.estimators_])
    return coeff, intercept


def peak_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def separate_scope(y, p, oof, masks):
    from src.phase2.thresholds import measure_binary
    summary, details = [], []
    for scope, mask in masks.items():
        if not mask.any():
            summary.append({"scope": scope, "rows": 0})
            continue
        base, by_label = metrics(y[mask], p[mask])
        adjusted, adjusted_labels = measure_binary(y[mask], oof[mask], base, by_label)
        summary.append({"scope": scope, **base, "cross_fitted_macro_f1": adjusted["macro_f1"],
                        "cross_fitted_micro_f1": adjusted["micro_f1"]})
        for fixed, tuned in zip(by_label, adjusted_labels, strict=True):
            details.append({"scope": scope, **fixed, **{f"oof_{key}": tuned[key] for key in
                            ("precision", "recall", "f1", "fp", "fn", "fpr")}})
    return summary, details


def evaluate_run(name, metadata, val, folds, p, affected=None):
    y = target_matrix(val)
    _, _, chosen, _, _, decisions = evaluate_cross_fitted(y, p, folds)
    oof = decisions["per_label"]
    masks = {"full": np.ones(len(val), dtype=bool)}
    if affected is not None:
        masks.update({"affected": affected, "unaffected": ~affected})
    summary, details = separate_scope(y, p, oof, masks)
    folder = STATES / name
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "validation.npz", ids=val.id.to_numpy(dtype=str),
                        probabilities=p, oof=oof, folds=folds,
                        affected=affected if affected is not None else np.ones(len(val), dtype=bool))
    pd.DataFrame(chosen).to_csv(folder / "thresholds.csv", index=False)
    pd.DataFrame(details).to_csv(folder / "per_label.csv", index=False)
    pd.DataFrame(summary).to_csv(folder / "subset_metrics.csv", index=False)
    write_json(folder / "result.json", {"experiment": name, "seed": SEED, "status": "completed",
               "split_sha256": sha256_file(SPLITS / "assignments.csv"),
               "output": str(folder.relative_to(ROOT)), **metadata, **summary[0]})


def read_run(name):
    return read_json(STATES / name / "result.json")


def prior_fingerprints():
    from scripts.audit_phase2 import fingerprints
    old = fingerprints()
    for path in sorted(PHASE2.rglob("*")):
        if path.is_file():
            old[str(path.relative_to(ROOT))] = sha256_file(path)
    for path in sorted((ROOT / "checkpoints/phase2").rglob("*")):
        if path.is_file():
            old[str(path.relative_to(ROOT))] = sha256_file(path)
    return old


def unchanged():
    observed = prior_fingerprints()
    expected = read_json(OUT / "historical_fingerprints.json")
    if observed != expected:
        raise ValueError("Phase 1 or Phase 2 artifacts changed")


def save_plot(fig, directory, name, dpi=135):
    from matplotlib import pyplot as plt
    path = directory / "figures"
    path.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path / f"{name}.png", dpi=dpi)
    plt.close(fig)
