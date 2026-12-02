"""Bounded MinHash LSH retrieval followed by exact character-shingle Jaccard."""
from collections import defaultdict
import hashlib

import numpy as np


def exact_group(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def char_shingles(text, width=5):
    return {text[i:i + width] for i in range(len(text) - width + 1)}


def minhash_candidates(texts, threshold=0.85, seed=42, band_count=8, band_rows=4,
                       max_bucket=60, min_length=20, max_candidates=100):
    rng = np.random.default_rng(seed)
    size = band_count * band_rows
    coefficients = rng.integers(1, 2**64 - 1, size=size, dtype=np.uint64) | np.uint64(1)
    offsets = rng.integers(0, 2**64 - 1, size=size, dtype=np.uint64)
    buckets = [defaultdict(list) for _ in range(band_count)]
    # Index one representative per normalized text; exact normalized copies are reported separately.
    pairs = []
    seen = set()
    verified = skipped_candidates = blocked_insertions = indexed = 0
    for i, text in enumerate(texts):
        if len(text) < min_length or text in seen:
            continue
        seen.add(text)
        indexed += 1
        chars = np.frombuffer(text.encode("utf-32-le"), dtype="<u4").astype(np.uint64)
        weights = (1, 257, 66049, 16974593, 4362470401)
        hashes = np.unique(sum(chars[j:len(chars) - 4 + j] * weight for j, weight in enumerate(weights)))
        # Mix the rolling hash before applying seeded affine permutations with uint64 overflow.
        hashes ^= hashes >> np.uint64(30)
        hashes *= np.uint64(0xBF58476D1CE4E5B9)
        hashes ^= hashes >> np.uint64(27)
        hashes *= np.uint64(0x94D049BB133111EB)
        hashes ^= hashes >> np.uint64(31)
        signature = (hashes[:, None] * coefficients + offsets).min(axis=0)
        votes = defaultdict(int)
        for band, table in enumerate(buckets):
            key = signature[band * band_rows:(band + 1) * band_rows].tobytes()
            members = table[key]
            for j in members:
                votes[j] += 1
            if len(members) < max_bucket:
                members.append(i)
            else:
                blocked_insertions += 1
        candidates = sorted(votes, key=lambda j: (-votes[j], j))
        skipped_candidates += max(0, len(candidates) - max_candidates)
        if not candidates:
            continue
        current = char_shingles(text)
        for j in candidates[:max_candidates]:
            other = char_shingles(texts[j])
            if min(len(current), len(other)) < threshold * max(len(current), len(other)):
                continue
            verified += 1
            score = len(current & other) / len(current | other)
            if score >= threshold:
                pairs.append((j, i, score))
    return pairs, {
        "threshold": threshold, "metric": "Jaccard over sets of normalized character 5-grams",
        "seed": seed, "bands": band_count, "rows_per_band": band_rows, "bucket_cap": max_bucket,
        "candidate_cap_per_row": max_candidates, "min_normalized_chars": min_length,
        "indexed_distinct_texts": indexed, "exact_comparisons": verified,
        "dropped_bucket_insertions": blocked_insertions, "dropped_candidate_pairs": skipped_candidates,
        "verified_pairs": len(pairs), "scope": "Official train only; one representative per normalized text",
    }
