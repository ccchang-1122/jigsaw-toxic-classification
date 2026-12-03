"""Explicit feature groups, text perturbations, and occurrence taxonomy."""
import re
import unicodedata

SPACE = re.compile(r"\s\s+")
REPEAT = re.compile(r"([^\s])\1{2,}")
LEXICAL = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
GROUPS = ("punctuation", "digit", "repeated", "whitespace")
INPUTS = ("C-ORIGINAL", "C-CASE-SENSITIVE", "C-LOWERCASE", "C-NO-PUNCT", "C-NO-REPEAT",
          "C-NO-DIGIT", "C-NORMALIZE-SPACE", "C-ALPHA-ONLY")
CATEGORIES = ("within_word", "complete_word", "word_boundary", "cross_word", "punctuation",
              "repeated", "digit", "non_ascii", "other")


def punctuation(c):
    return unicodedata.category(c).startswith("P")


def digit(c):
    return c.isdecimal()


def groups(feature):
    return {"punctuation": any(map(punctuation, feature)), "digit": any(map(digit, feature)),
            "repeated": bool(REPEAT.search(feature)), "whitespace": any(c.isspace() for c in feature)}


def char_source(text):
    return SPACE.sub(" ", text)


def transform(name, text):
    if name in ("C-ORIGINAL", "C-CASE-SENSITIVE", "C-LOWERCASE"):
        return text
    if name == "C-NORMALIZE-SPACE":
        return char_source(text)
    if name == "C-NO-REPEAT":
        return REPEAT.sub(lambda m: m[1] * 2, text)
    if name == "C-NO-PUNCT":
        return "".join(" " if punctuation(c) else c for c in text)
    if name == "C-NO-DIGIT":
        return "".join(" " if digit(c) else c for c in text)
    if name == "C-ALPHA-ONLY":
        return "".join(c if c.isspace() or (c.isascii() and c.isalpha()) else " " for c in text)
    raise ValueError(f"Unknown transformation: {name}")


def token_positions(text):
    spans = [m.span() for m in LEXICAL.finditer(text)]
    ids = [-1] * len(text)
    for i, (left, right) in enumerate(spans):
        ids[left:right] = [i] * (right-left)
    return spans, ids


def occurrence_categories(feature, left, spans, ids, flags=None):
    right = left + len(feature)
    included = {i for i in ids[left:right] if i >= 0}
    lexical = []
    if len(included) > 1:
        lexical.append("cross_word")
    if len(included) == 1:
        start, end = spans[next(iter(included))]
        if (left, right) == (start, end):
            lexical.append("complete_word")
        elif start <= left and right <= end:
            lexical.append("within_word")
        else:
            lexical.append("word_boundary")
    flags = groups(feature) if flags is None else flags
    extra = [name for name in ("punctuation", "repeated", "digit") if flags[name]]
    if not feature.isascii():
        extra.append("non_ascii")
    return lexical + extra or ["other"]
