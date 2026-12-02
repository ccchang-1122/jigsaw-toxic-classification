"""Paired row bootstrap with cached score order and exact handling of ties."""
import numpy as np


class RankedLabel:
    def __init__(self, labels, scores):
        order = np.argsort(scores, kind="stable")
        ordered = scores[order]
        self.order = order
        self.labels = labels[order]
        self.group_starts = np.r_[0, np.flatnonzero(np.diff(ordered)) + 1]

    def scores(self, weight):
        ordered_w = weight[self.order]
        positive = np.add.reduceat(ordered_w * self.labels, self.group_starts)
        total = np.add.reduceat(ordered_w, self.group_starts)
        negative = total - positive
        n_positive, n_negative = positive.sum(), negative.sum()
        if n_positive == 0 or n_negative == 0:
            return np.nan, np.nan
        auc = ((np.cumsum(negative) - 0.5 * negative) * positive).sum() / (n_positive * n_negative)
        pos_desc, total_desc = positive[::-1], total[::-1]
        cumulative = np.cumsum(total_desc)
        precision = np.divide(np.cumsum(pos_desc), cumulative, out=np.zeros_like(cumulative, dtype=float),
                              where=cumulative > 0)
        return float(auc), float(np.dot(precision, pos_desc) / n_positive)


class BootstrapScores:
    def __init__(self, targets, probabilities, decision):
        self.ranks = [RankedLabel(y, p) for y, p in zip(targets.T, probabilities.T, strict=True)]
        self.actual = targets.astype(bool)
        self.pred = decision.astype(bool)
        self.tp = (self.actual & self.pred).astype(np.int32)
        self.predicted_or_actual = (self.actual.astype(np.int32) + self.pred).astype(np.int32)

    def value(self, metric, weights, indices):
        if metric == "macro_f1":
            hits = weights @ self.tp
            total = weights @ self.predicted_or_actual
            values = np.divide(2 * hits, total, out=np.zeros_like(total, dtype=float), where=total > 0)
            return float(values[indices].mean())
        column = 0 if metric == "macro_roc_auc" else 1
        return float(np.mean([self.ranks[i].scores(weights)[column] for i in indices]))
