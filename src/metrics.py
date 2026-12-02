"""Shared validation metrics for aligned [rows, six labels] arrays."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src.utils import LABELS


def _auc(y, p):
    return float(roc_auc_score(y, p)) if np.unique(y).size == 2 else None


def _ap(y, p):
    if y.sum() == 0:
        return None
    if y.sum() == y.size:
        return 1.0
    return float(average_precision_score(y, p))


def _rate(num, den):
    return float(num / den) if den else 0.0


def _mean_if_defined(values):
    return float(np.mean(values)) if all(value is not None for value in values) else None


def classification_metrics(targets, probabilities, threshold=0.5):
    y = np.asarray(targets)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.ndim != 2 or y.shape != p.shape or y.shape[1] != len(LABELS) or not y.shape[0]:
        raise ValueError("Expected aligned, nonempty [rows, six labels] arrays")
    if not np.isin(y, (0, 1)).all() or not (np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()):
        raise ValueError("Expected binary targets and finite probabilities in [0, 1]")
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0, 1]")
    y = y.astype(bool)
    pred = p >= threshold
    per_label = []
    for i, label in enumerate(LABELS):
        actual, predicted = y[:, i], pred[:, i]
        tp = int((actual & predicted).sum())
        tn = int((~actual & ~predicted).sum())
        fp = int((~actual & predicted).sum())
        fn = int((actual & ~predicted).sum())
        roc = _auc(actual, p[:, i])
        per_label.append({"label": label, "accuracy": (tp + tn) / len(y), "precision": _rate(tp, tp + fp),
                          "recall": _rate(tp, tp + fn), "f1": _rate(2 * tp, 2 * tp + fp + fn),
                          "roc_auc": roc, "roc_auc_undefined_reason": ("no positive samples" if tp + fn == 0
                              else "no negative samples") if roc is None else None,
                          "average_precision": _ap(actual, p[:, i]), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
                          "positive_support": tp + fn, "negative_support": tn + fp})
    tp, fp, fn = (sum(row[key] for row in per_label) for key in ("tp", "fp", "fn"))
    eps = np.finfo(np.float64).eps
    clipped = np.clip(p, eps, 1 - eps)
    report = {"rows": len(y), "threshold": threshold,
              "macro_roc_auc": _mean_if_defined([row["roc_auc"] for row in per_label]),
              "micro_roc_auc": _auc(y.ravel(), p.ravel()),
              "macro_f1": float(np.mean([row["f1"] for row in per_label])),
              "micro_f1": _rate(2 * tp, 2 * tp + fp + fn),
              "macro_ap": _mean_if_defined([row["average_precision"] for row in per_label]),
              "micro_ap": _ap(y.ravel(), p.ravel()),
              "hamming_loss": float((y != pred).mean()), "subset_accuracy": float((y == pred).all(axis=1).mean()),
              "label_wise_accuracy": float((y == pred).mean()),
              "bce_log_loss": float(-np.where(y, np.log(clipped), np.log1p(-clipped)).mean())}
    return report, per_label
