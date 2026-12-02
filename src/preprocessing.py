"""Case-preserving word tokenization and training-only vocabulary fitting."""
from collections import Counter
import re
import unicodedata

import numpy as np

PAD, UNK = "<PAD>", "<UNK>"
TOKENIZER = "case_preserving_word_or_symbol_v1"
# A word includes internal straight/curly apostrophes. Every other non-space character is a token.
TOKEN_PATTERN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*|[^\s]", re.UNICODE)


def tokenize(text, lowercase=False):
    return TOKEN_PATTERN.findall(text.lower() if lowercase else text)


def normalize_duplicate_text(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def fit_vocabulary(counts, capacity):
    if capacity < 2:
        raise ValueError("Vocabulary capacity must include PAD and UNK")
    return [PAD, UNK, *[token for token, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:capacity - 2]]]


def count_tokens(texts, lowercase=False):
    counts = Counter()
    for text in texts:
        counts.update(tokenize(text, lowercase))
    return counts


def encode(text, token_ids, max_length, lowercase=False):
    tokens = tokenize(text, lowercase)
    length = min(len(tokens), max_length)
    ids = np.zeros(max_length, dtype=np.int32)
    ids[:length] = [token_ids.get(token, 1) for token in tokens[:length]]
    return ids, length
