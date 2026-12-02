import numpy as np
import pytest
import torch
from torch.nn import functional as F

from src.phase2.input import encode_arrays, head_text, selected_tokens
from src.phase2.losses import binary_focal_loss
from src.phase2.thresholds import best_threshold, fit_thresholds
from src.preprocessing import tokenize


def test_focal_gamma_zero_equals_bce_for_six_independent_labels():
    logits = torch.linspace(-10, 10, 18, dtype=torch.float64).reshape(3, 6)
    targets = (torch.arange(18).reshape(3, 6) % 3 == 0).double()
    for reduction in ("none", "mean", "sum"):
        torch.testing.assert_close(binary_focal_loss(logits, targets, 0, reduction),
                                   F.binary_cross_entropy_with_logits(logits, targets, reduction=reduction))
    expected = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    torch.testing.assert_close(binary_focal_loss(logits, targets, 2, "none"), (1 - (-expected).exp()).square() * expected)


@pytest.mark.parametrize("gamma", [1, 2])
def test_focal_is_finite_on_extreme_logits_with_finite_gradients(gamma):
    logits = torch.tensor([[-1e4, 1e4, 1e4, -1e4, 0, 1.0]], requires_grad=True)
    targets = torch.tensor([[0., 1., 0., 1., 1., 0.]])
    per = binary_focal_loss(logits, targets, gamma, "none")
    assert tuple(per.shape) == (1, 6) and torch.isfinite(per).all() and (per >= 0).all()
    torch.testing.assert_close(per.sum(), binary_focal_loss(logits, targets, gamma, "sum"))
    torch.testing.assert_close(per.mean(), binary_focal_loss(logits, targets, gamma))
    per.sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, 2] > 0 and logits.grad[0, 3] < 0


def test_char_offsets_and_retained_tokens_share_phase1_token_boundaries():
    text = " \u2603 I  DON'T!\n stop. "
    for limit in range(1, len(tokenize(text)) + 2):
        prefix = head_text(text, limit)
        assert text.startswith(prefix)
        assert tokenize(prefix) == tokenize(text)[:limit]
    assert head_text(text, 4) == " \u2603 I  DON'T!"
    assert head_text(text, None) == text
    tokens = tokenize(text)
    assert selected_tokens(tokens, 4, "tail") == tokens[-4:]
    assert selected_tokens(tokens, 4, "headtail") == tokens[:2] + tokens[-2:]
    ids, lengths = encode_arrays([text, ""], {"☃": 2, "I": 3, "stop": 4, ".": 5}, 4, "headtail")
    assert ids.tolist() == [[2, 3, 4, 5], [0, 0, 0, 0]]
    assert lengths.tolist() == [4, 0]


def test_exact_threshold_search_and_missing_support_fallback():
    p = np.tile(np.array([0.82, 0.61, 0.32, 0.04])[:, None], (1, 6))
    y = np.tile(np.array([1, 0, 1, 0])[:, None], (1, 6))
    global_value, per_label, usable = fit_thresholds(y, p)
    assert usable.all() and global_value == 0.32 and (per_label == 0.32).all()
    y[:, -1] = 0
    global_value, per_label, usable = fit_thresholds(y, p)
    assert not usable[-1] and global_value == per_label[-1] == 0.5
    assert best_threshold(np.array([.25, .75]), np.ones(2)) == .75


def test_weighted_bootstrap_ranks_match_sklearn_including_ties():
    from sklearn.metrics import average_precision_score, roc_auc_score

    from src.phase2.bootstrap import RankedLabel

    y = np.array([0, 1, 0, 1, 0, 1])
    p = np.array([0.2, 0.5, 0.5, 0.9, 0.7, 0.2])
    weights = np.array([0, 2, 1, 1, 3, 2])
    auc, ap = RankedLabel(y, p).scores(weights)
    assert auc == pytest.approx(roc_auc_score(y, p, sample_weight=weights))
    assert ap == pytest.approx(average_precision_score(y, p, sample_weight=weights))
