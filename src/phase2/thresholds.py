"""Exact F1 threshold search and out-of-fold decisions on fixed development scores."""
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
import numpy as np
import pandas as pd

from src.phase2.common import metrics
from src.utils import LABELS

STRATEGIES = ("fixed", "global", "per_label")
TIE_RULE = "Maximum calibration F1; ties within 1e-12 prefer closest to 0.5, then higher threshold."
FALLBACK = "If calibration lacks either class, use 0.5 for that label and for the global fit if any label is absent."


def fold_ids(y):
    split = MultilabelStratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    ids = np.zeros(len(y), dtype=np.int8)
    for fold, (_, held) in enumerate(split.split(np.zeros((len(y), 1)), y), 1):
        ids[held] = fold
    if (ids == 0).any():
        raise ValueError("Missing OOF fold")
    return ids


def confusion_curve(y, p, thresholds):
    order = np.argsort(p, kind="stable")
    cumulative = np.append(0, np.cumsum(y[order], dtype=np.int64))
    first = np.searchsorted(p[order], thresholds, side="left")
    tp = cumulative[-1] - cumulative[first]
    fp = len(y) - first - tp
    fn = cumulative[-1] - tp
    tn = len(y) - cumulative[-1] - fp
    return tp, fp, fn, tn


def ratio(a, b):
    return np.divide(a, b, out=np.zeros_like(a, dtype=np.float64), where=b != 0)


def best_threshold(grid, scores):
    tied = np.isclose(scores, np.max(scores), atol=1e-12, rtol=0)
    options = grid[tied]
    return float(options[np.lexsort((-options, np.abs(options - 0.5)))[0]])


def fit_thresholds(y, p):
    valid = (y.sum(axis=0) > 0) & (y.sum(axis=0) < len(y))
    local = []
    for i, usable in enumerate(valid):
        cutoff = 0.5
        if usable:
            grid = np.unique(np.append(p[:, i], [0., 0.5, 1.]))
            tp, fp, fn, _ = confusion_curve(y[:, i], p[:, i], grid)
            cutoff = best_threshold(grid, ratio(2 * tp, 2 * tp + fp + fn))
        local.append(cutoff)
    global_cutoff = 0.5
    if valid.all():
        grid = np.unique(np.append(p.ravel(), [0., 0.5, 1.]))
        scores = np.zeros(len(grid))
        for i in range(y.shape[1]):
            tp, fp, fn, _ = confusion_curve(y[:, i], p[:, i], grid)
            scores += ratio(2 * tp, 2 * tp + fp + fn)
        global_cutoff = best_threshold(grid, scores / y.shape[1])
    return global_cutoff, np.asarray(local), valid


def measure_binary(y, decision, score_metrics, score_per):
    actual, predicted = y.astype(bool), decision.astype(bool)
    tp = (actual & predicted).sum(axis=0)
    fp = (~actual & predicted).sum(axis=0)
    fn = (actual & ~predicted).sum(axis=0)
    tn = (~actual & ~predicted).sum(axis=0)
    f1 = ratio(2 * tp, 2 * tp + fp + fn)
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    label_rows = []
    for i, label in enumerate(LABELS):
        label_rows.append({**score_per[i], "label": label, "accuracy": float((tp[i] + tn[i]) / len(y)),
                           "tp": int(tp[i]), "fp": int(fp[i]), "fn": int(fn[i]), "tn": int(tn[i]),
                           "f1": float(f1[i]), "precision": float(precision[i]), "recall": float(recall[i]),
                           "fpr": float(fp[i] / (fp[i] + tn[i])) if fp[i] + tn[i] else None})
    denom = 2 * tp.sum() + fp.sum() + fn.sum()
    overall = {k: v for k, v in score_metrics.items() if k != "threshold"}
    overall.update({"macro_f1": float(f1.mean()), "micro_f1": float(2 * tp.sum() / denom) if denom else 0.0,
                    "hamming_loss": float((actual != predicted).mean()),
                    "label_wise_accuracy": float((actual == predicted).mean()),
                    "subset_accuracy": float((actual == predicted).all(axis=1).mean()),
                    "fp": int(fp.sum()), "fn": int(fn.sum())})
    return overall, label_rows


def evaluate_cross_fitted(y, p, folds):
    decisions = {key: np.zeros_like(y, dtype=bool) for key in STRATEGIES}
    decisions["fixed"][:] = p >= 0.5
    rows, fold_results, fold_labels = [], [], []
    for fold in sorted(np.unique(folds)):
        mask = folds == fold
        fit_y, fit_p = y[~mask], p[~mask]
        global_cutoff, label_cutoffs, usable = fit_thresholds(fit_y, fit_p)
        decisions["global"][mask] = p[mask] >= global_cutoff
        decisions["per_label"][mask] = p[mask] >= label_cutoffs
        score, per = metrics(y[mask], p[mask])
        for kind, thresholds in (("fixed", np.repeat(0.5, len(LABELS))), ("global", np.repeat(global_cutoff, len(LABELS))),
                                 ("per_label", label_cutoffs)):
            for i, (label, cutoff) in enumerate(zip(LABELS, thresholds, strict=True)):
                rows.append({"fold": int(fold), "strategy": kind, "label": label, "threshold": float(cutoff),
                             "calibration_rows": int((~mask).sum()), "held_out_rows": int(mask.sum()),
                             "calibration_positive": int(fit_y[:, i].sum()), "held_out_positive": int(y[mask, i].sum()),
                             "fallback_used": (not usable.all()) if kind == "global" else (not usable[i]) if kind == "per_label" else False})
            full, value = measure_binary(y[mask], decisions[kind][mask], score, per)
            fold_results.append({"fold": int(fold), "strategy": kind, **full})
            fold_labels.extend({"fold": int(fold), "strategy": kind, **item} for item in value)
    score, per = metrics(y, p)
    overall, label_metrics = [], []
    for kind, binary in decisions.items():
        summary, by_label = measure_binary(y, binary, score, per)
        overall.append({"strategy": kind, **summary})
        label_metrics.extend({"strategy": kind, **item} for item in by_label)
    return overall, label_metrics, rows, fold_results, fold_labels, decisions


def write_oof(out, ids, folds, targets, probabilities, decisions):
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = {"id": list(ids), "fold": folds}
    for i, label in enumerate(LABELS):
        columns[f"y_{label}"] = targets[:, i]
        columns[f"p_{label}"] = probabilities[:, i]
        for kind in STRATEGIES:
            columns[f"{kind}_{label}"] = decisions[kind][:, i].astype(np.int8)
    pd.DataFrame(columns).to_csv(out, index=False)
