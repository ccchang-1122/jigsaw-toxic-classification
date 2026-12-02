import numpy as np
import torch

from src.metrics import classification_metrics
from src.models.textcnn import TextCNN
from src.preprocessing import count_tokens, encode, fit_vocabulary, tokenize


def test_pooling_excludes_padding_and_accepts_short_or_empty_rows():
    model = TextCNN(vocab_size=10, embedding_dim=1, kernel_sizes=[3, 4, 5], num_filters=1,
                    dropout=0.0, num_classes=6).eval()
    with torch.no_grad():
        model.embedding.weight.fill_(1)
        model.embedding.weight[0].zero_()
        for conv in model.convs:
            conv.weight.fill_(-1)
            conv.bias.fill_(8)
        model.classifier.weight.fill_(1)
        model.classifier.bias.zero_()
        tokens = torch.tensor([[1, 2, 3, 4, 5], [1, 2, 0, 0, 0], [0, 0, 0, 0, 0]])
        lengths = torch.tensor([5, 2, 0])
        expected = torch.tensor([[12.] * 6, [18.] * 6, [0.] * 6])
        torch.testing.assert_close(model(tokens, lengths), expected)
        torch.testing.assert_close(model(torch.nn.functional.pad(tokens, (0, 10)), lengths), expected)
        torch.testing.assert_close(model(tokens[1:2, :2], lengths[1:2]), expected[1:2])


def test_metrics_preserve_missing_auc_and_use_raw_ranks():
    y = np.array([[0] * 6, [1, 1, 1, 1, 1, 0]])
    p = np.array([[.02] * 6, [.04] * 6])
    overall, per_label = classification_metrics(y, p)
    assert overall["macro_roc_auc"] is None
    assert overall["macro_f1"] == 0
    assert per_label[0]["roc_auc"] == per_label[0]["average_precision"] == 1
    assert per_label[-1]["roc_auc_undefined_reason"] == "no positive samples"


def test_tokenizer_preserves_case_negation_and_symbols():
    text = "DON'T yessss!! A_b"
    assert tokenize(text) == ["DON'T", "yessss", "!", "!", "A", "_", "b"]
    tokens = fit_vocabulary(count_tokens([text]), 3)
    ids, length = encode("! new?", {token: i for i, token in enumerate(tokens)}, 2)
    assert ids.tolist() == [2, 1] and length == 2
