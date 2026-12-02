"""Loss functions for fixed-architecture imbalance controls."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def binary_focal_loss(logits, targets, gamma=2.0, reduction="mean"):
    if logits.shape != targets.shape or gamma < 0:
        raise ValueError("Targets must match logits and gamma must be nonnegative")
    if gamma == 0:
        return F.binary_cross_entropy_with_logits(logits, targets, reduction=reduction)
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits, targets = logits.float(), targets.float()
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    # 1 - p_t = 1 - exp(-BCE). expm1 avoids cancellation for easy decisions.
    misclassified_probability = (-torch.expm1(-ce)).clamp_min(torch.finfo(ce.dtype).tiny)
    values = misclassified_probability.pow(gamma) * ce
    if reduction == "none":
        return values
    if reduction == "sum":
        return values.sum()
    if reduction == "mean":
        return values.mean()
    raise ValueError(f"Invalid reduction: {reduction}")


def objective(name, y, device):
    positives = y.sum(axis=0)
    negatives = len(y) - positives
    if np.any(positives <= 0) or np.any(negatives <= 0):
        raise ValueError("A training label lacks a positive or negative example")
    ratios = negatives / positives
    if name.startswith("C-FOCAL-"):
        gamma = float(name.rsplit("-", 1)[-1])
        return lambda x, t: binary_focal_loss(x, t, gamma), [1.0] * y.shape[1], gamma
    if name == "C-WBCE-SQRT":
        weights = np.sqrt(ratios)
    elif name == "C-WBCE-CLIP":
        weights = np.minimum(ratios, 20)
    elif name == "C-WBCE-FULL":
        weights = ratios
    elif name == "C-BCE":
        return nn.BCEWithLogitsLoss(), [1.0] * y.shape[1], None
    else:
        raise ValueError(f"Unknown objective {name}")
    return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights, dtype=torch.float32, device=device)), weights.tolist(), None
