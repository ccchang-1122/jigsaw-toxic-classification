"""TextCNN for six independent labels, with padding-aware max pooling."""
import torch
from torch import nn
from torch.nn import functional as F


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim, kernel_sizes, num_filters, dropout, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(embedding_dim, num_filters, k) for k in kernel_sizes)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(len(kernel_sizes) * num_filters, num_classes)

    def forward(self, token_ids, lengths):
        # Right padding is represented by the fixed zero embedding.
        width_needed = max(conv.kernel_size[0] for conv in self.convs)
        if token_ids.shape[1] < width_needed:
            token_ids = F.pad(token_ids, (0, width_needed - token_ids.shape[1]))
        embedding = self.embedding(token_ids).transpose(1, 2).contiguous()
        pooled = []
        for conv in self.convs:
            activations = conv(embedding).relu()
            width = conv.kernel_size[0]
            # For 0 < length < kernel, use one window containing the complete short text plus zeros.
            # For longer text, exclude all windows that touch padding. Empty text gets zero features.
            valid = (lengths - width + 1).clamp_min(1)
            starts = torch.arange(activations.shape[-1], device=token_ids.device)
            masked = activations.masked_fill(starts[None, None, :] >= valid[:, None, None], float("-inf"))
            maximum = masked.amax(dim=-1)
            pooled.append(torch.where(lengths[:, None] > 0, maximum, 0))
        return self.classifier(self.dropout(torch.cat(pooled, dim=1)))


def build_model(config, vocabulary_size):
    options = config["model"]
    return TextCNN(vocabulary_size, options["embedding_dim"], options["kernel_sizes"],
                   options["num_filters"], options["dropout"], options["num_classes"])
