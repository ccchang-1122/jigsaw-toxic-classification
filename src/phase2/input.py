"""Derive TextCNN and character inputs from the Phase 1 tokenizer."""
import numpy as np

from src.preprocessing import TOKEN_PATTERN, tokenize


def head_text(text, cap):
    """Keep original characters through the offset of the last visible token."""
    if cap is None:
        return text
    for i, match in enumerate(TOKEN_PATTERN.finditer(text), 1):
        if i == cap:
            # Keep trailing whitespace for genuinely untruncated examples.
            return text if not text[match.end():].strip() else text[:match.end()]
    return text


def token_lengths(frame):
    return np.fromiter((len(tokenize(text)) for text in frame.comment_text), dtype=np.int32, count=len(frame))


def selected_tokens(tokens, cap, strategy):
    if strategy not in ("head", "tail", "headtail"):
        raise ValueError(f"Unknown input strategy: {strategy}")
    if strategy == "head" or len(tokens) <= cap:
        return tokens[:cap]
    if strategy == "tail":
        return tokens[-cap:]
    first = cap // 2
    return tokens[:first] + tokens[-(cap - first):]


def encode_arrays(texts, mapping, cap, strategy, lowercase=False):
    ids = np.zeros((len(texts), cap), dtype=np.int32)
    lengths = np.zeros(len(texts), dtype=np.int32)
    for i, text in enumerate(texts):
        chosen = selected_tokens(tokenize(text, lowercase), cap, strategy)
        lengths[i] = len(chosen)
        ids[i, :len(chosen)] = [mapping.get(token, 1) for token in chosen]
    return ids, lengths
