"""Allocate existing Char LR feature contributions to their observed lexical positions."""
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.phase25a.common import CACHE, OUT, coef, data, historical, load_sparse, peak_mib
from src.phase25a.features import SPACE, char_source, occurrence_categories, token_positions
from src.utils import LABELS, write_json

DEST = OUT / "feature_importance" / "occurrence_audit"
LEXICAL = ("within_word", "word_boundary", "cross_word", "complete_word", "no_lexical_span")
SIZE = len(LEXICAL)
PREFERRED = {
    "within_word": ("edi", "dit", "edit", "arti", "art", "tion", "talk", "alk", "wik", "ikip",
                    "Wiki", "cont", "the", "page", "his", "ing", "age", "edia", "est", "ted"),
    "word_boundary": (" the", "the ", " edit", "edit ", " page", "page ", " talk", "talk ", " your",
                      "your ", " Wiki", " this", "this ", " and", "and ", "that ", "from ", " not", "is ", " are"),
    "cross_word": ("e a", "e t", "t i", "d t", "d a", "a p", "s t", "to t", "f th", "of th",
                   "of a", "o th", "y t", "n t", "to a", "n a", "e th", "s a", "t a", "e i"),
    "complete_word": ("the", "and", "this", "with", "that", "have", "will", "from", "your", "page",
                      "edit", "talk", "just", "about", "some", "only", "such", "for", "are", "them", "you"),
}


def positions(text, vocabulary, verify=False):
    spans, ids = token_positions(text)
    token_count = len(spans)
    ids = np.asarray(ids, dtype=np.int32)
    next_token = np.minimum.accumulate(np.where(ids < 0, token_count, ids)[::-1])[::-1]
    prev_token = np.maximum.accumulate(ids)
    boundaries = np.asarray([*spans, (-1, -1)], dtype=np.int32)

    emitted = []
    for width in (3, 4, 5):
        n_windows = len(text) - width + 1
        if n_windows < 1:
            continue
        indices = np.fromiter((vocabulary.get(text[j:j + width], -1) for j in range(n_windows)),
                              dtype=np.int32, count=n_windows)
        left = np.flatnonzero(indices >= 0)
        if not len(left):
            continue
        right = left + width
        first, last = next_token[left], prev_token[right - 1]
        limits = boundaries[first]
        single = first == last
        inside = (limits[:, 0] <= left) & (right <= limits[:, 1])
        entire = (limits[:, 0] == left) & (right == limits[:, 1])
        categories = np.full(len(left), LEXICAL.index("no_lexical_span"), dtype=np.int32)
        categories[first < last] = LEXICAL.index("cross_word")
        categories[single] = LEXICAL.index("word_boundary")
        categories[single & inside] = LEXICAL.index("within_word")
        categories[single & entire] = LEXICAL.index("complete_word")
        if verify:
            for a, b, cat in zip(left, right, categories, strict=True):
                tags = occurrence_categories(text[a:b], a, spans, ids)
                expected = next((tag for tag in tags if tag in LEXICAL), "no_lexical_span")
                if LEXICAL[cat] != expected:
                    raise ValueError("The vectorized category disagrees with the historical function")
        emitted.append((indices[left], categories, left, right, first, last))
    return spans, emitted


def source_offsets(original):
    """Map normalized character positions to half-open intervals in the raw string."""
    bounds = []
    previous = 0
    for match in SPACE.finditer(original):
        left, right = match.span()
        bounds.extend((j, j + 1) for j in range(previous, left))
        bounds.append((left, right))
        previous = right
    bounds.extend((j, j + 1) for j in range(previous, len(original)))
    return bounds


def examples_from_doc(original, text, spans, emits, terms, known, sample_id, found):
    if all(len(values) >= 10 for values in found.values()):
        return
    bounds = None
    for col, cat, left, right, first, last in emits:
        for f, k, a, b, start_word, end_word in zip(col, cat, left, right, first, last, strict=True):
            category = LEXICAL[k]
            if category not in found or len(found[category]) >= 10:
                continue
            feature = terms[f]
            if feature not in PREFERRED[category] or feature in found[category]:
                continue
            context_left = min(a, spans[start_word][0])
            context_right = max(b, spans[end_word][1])
            context = text[context_left:context_right]
            if len(context) > 34 or not context.isascii() or not context.isprintable():
                continue
            if bounds is None:
                bounds = source_offsets(original)
                assert len(bounds) == len(text)
            a_raw, b_raw = bounds[a][0], bounds[b-1][1]
            c_raw, d_raw = bounds[context_left][0], bounds[context_right-1][1]
            original_slice = original[a_raw:b_raw]
            if original_slice != feature or not original[c_raw:d_raw].isprintable():
                continue
            found[category][feature] = {"category": category, "feature": feature, "source_id": sample_id,
                "normalized_start": int(a), "normalized_end": int(b), "raw_start": a_raw, "raw_end": b_raw,
                "raw_lexical_spans": "; ".join(f"[{bounds[s][0]},{bounds[e-1][1]})"
                                             for s,e in spans[start_word:end_word+1]),
                "at_word_start": bool(a == spans[start_word][0]), "at_word_end": bool(b == spans[end_word][1]),
                "marked_original_context": f"{original[c_raw:a_raw]}⟦{original_slice}⟧{original[b_raw:d_raw]}",
                "in_historical_taxonomy": (feature, category) in known}


def flush_block(rows, hits, values, occurrence, mass):
    if not rows:
        return
    ids = np.concatenate(rows)
    count = np.concatenate(hits)
    allocated = np.concatenate(values)
    for category in range(SIZE):
        occurrence[category] += np.bincount(ids, weights=count[:,category], minlength=occurrence.shape[1]).astype(np.int64)
        mass[category] += np.bincount(ids, weights=allocated[:,category], minlength=mass.shape[1])
    rows.clear()
    hits.clear()
    values.clear()


def aggregate(train, matrix, vocab, terms, sampled, known):
    features = matrix.shape[1]
    occurrence = np.zeros((SIZE, features), dtype=np.int64)
    mass = np.zeros((SIZE, features))
    local_slot = np.zeros(features, dtype=np.int32)
    rows, counts, values = [], [], []
    found = {cat: {} for cat in PREFERRED}
    active = np.zeros(len(train), dtype=bool)
    active[sampled] = True
    for i, doc in enumerate(train.comment_text):
        a, b = matrix.indptr[i:i+2]
        cols, tfidf = matrix.indices[a:b], matrix.data[a:b]
        text = char_source(doc)
        spans, matches = positions(text, vocab, verify=i % 257 == 0)
        if not matches:
            if len(cols):
                raise ValueError(f"Missing positive feature entries on training row {i}")
            continue
        emitted = np.concatenate([values[0] for values in matches])
        cls = np.concatenate([values[1] for values in matches])
        if not len(cols):
            raise ValueError(f"Unexpected occurrences on empty training row {i}")
        local_slot[cols] = np.arange(len(cols))
        offsets = local_slot[emitted]
        if offsets.max() >= len(cols) or not np.array_equal(cols[offsets], emitted):
            raise ValueError(f"Vocabulary/CSR alignment failed at training row {i}")
        index = offsets * SIZE + cls
        per = np.bincount(index, minlength=len(cols)*SIZE).reshape(len(cols), SIZE)
        denom = per.sum(axis=1)
        if not denom.all():
            raise ValueError(f"A cached feature has no matching occurrence on row {i}")
        rows.append(cols)
        counts.append(per)
        values.append(per * (tfidf / denom)[:,None])
        if active[i]:
            examples_from_doc(doc, text, spans, matches, terms, known, str(train.id.iloc[i]), found)
        if (i+1) % 256 == 0:
            flush_block(rows, counts, values, occurrence, mass)
        if (i+1) % 25000 == 0:
            print(f"Audited {i+1:,} training rows", flush=True)
    flush_block(rows, counts, values, occurrence, mass)
    examples = [row for subset in found.values() for row in subset.values()]
    if len(examples) != 40:
        raise ValueError(f"Expected ten example features per category, found {list(map(len,found.values()))}")
    return occurrence, mass, examples


def summarize(occurrence, mass, weights, expected_mass, top, n_documents):
    output = []
    for label_idx, label in enumerate(LABELS):
        full = np.arange(weights.shape[1])
        top_ids = top.loc[top.label.eq(label),"feature_index"].to_numpy()
        for scope, features in (("all_fitted_features", full), ("historical_top100", top_ids)):
            assert len(np.unique(features)) == len(features)
            w = np.abs(weights[label_idx, features])
            reference = np.dot(w, expected_mass[features])
            totals = mass[:,features] @ w
            np.testing.assert_allclose(totals.sum(), reference, rtol=1e-11, atol=1e-12)
            for k, category in enumerate(LEXICAL):
                count = int(np.count_nonzero(occurrence[k,features]))
                total = float(totals[k])
                output.append({"scope": scope, "label": label, "category": category,
                    "scope_feature_count": len(features), "feature_count_by_category": count,
                    "occurrence_count_by_category": int(occurrence[k,features].sum()),
                    "training_documents": n_documents, "total_absolute_logit_contribution": total,
                    "cumulative_mean_absolute_contribution_per_document": total / n_documents,
                    "mean_absolute_contribution_per_feature": total / n_documents / count if count else None,
                    "total_absolute_contribution_all_categories": float(reference),
                    "contribution_proportion_by_category": total / reference})
    return pd.DataFrame(output)


def main():
    start = perf_counter()
    train,val,_ = data()
    vectorizer, model, _ = historical("char_lr", val)
    matrix = load_sparse(CACHE / "char_lr" / "train")
    sampled = np.sort(np.random.default_rng(42).choice(len(train),12000,replace=False))
    root = DEST.parent
    legacy = pd.read_csv(root/"feature_category_statistics.csv", keep_default_na=False)
    known = set(zip(legacy.loc[legacy.category_occurrences.gt(0),"feature"],
                    legacy.loc[legacy.category_occurrences.gt(0),"category"], strict=True))
    top = pd.read_csv(root/"char_top_contributions.csv", keep_default_na=False)
    terms = vectorizer.get_feature_names_out()
    if matrix.shape != (len(train), len(terms)) or not np.array_equal(terms[top.feature_index], top.feature):
        raise ValueError("Cached feature axes do not match the saved model")
    if (vectorizer.analyzer, vectorizer.lowercase, vectorizer.ngram_range, vectorizer._white_spaces.pattern) != ("char", False, (3, 5), SPACE.pattern):
        raise ValueError("The saved analyzer does not match the original taxonomy")
    weights, _ = coef(model)
    occurrence, mass, examples = aggregate(train,matrix,vectorizer.vocabulary_,terms,sampled,known)
    expected_mass = np.bincount(matrix.indices,weights=matrix.data,minlength=matrix.shape[1])
    np.testing.assert_allclose(mass.sum(axis=0),expected_mass,rtol=1e-11,atol=1e-12)
    frame = summarize(occurrence,mass,weights,expected_mass,top,len(train))
    np.testing.assert_allclose(frame.groupby(["scope","label"]).contribution_proportion_by_category.sum(),1,rtol=1e-11)
    DEST.mkdir(parents=True,exist_ok=True)
    frame.to_csv(DEST/"exclusive_category_contributions.csv",index=False,na_rep="N/A")
    pd.DataFrame(examples).to_csv(DEST/"original_occurrence_examples_local.csv",index=False)
    lexical_old = pd.read_csv(root/"per_label_feature_statistics.csv").rename(
        columns={"estimated_share_of_top100_abs_contribution":"historical_sample_weighted_share",
                 "estimated_abs_contribution":"historical_sample_weighted_cumulative_mean"})
    aligned = (frame[frame.scope.eq("historical_top100")].merge(
        lexical_old[["label","category","historical_sample_weighted_share","historical_sample_weighted_cumulative_mean"]],
        on=["label","category"],how="left",validate="one_to_one"))
    aligned.to_csv(DEST/"historical_vs_exact_top100.csv",index=False,na_rep="N/A")
    write_json(DEST/"audit.json",{"training_rows":len(train),"fitted_columns":matrix.shape[1],
        "sparse_nonzero_entries":matrix.nnz,"fitted_ngrams_counted_with_multiplicity":int(occurrence.sum()),
        "examples_in_historical_sample":len(examples),"example_sample_seed":42,"original_sample_documents":12000,
        "max_feature_mass_reconciliation_error":float(np.abs(mass.sum(axis=0)-expected_mass).max()),
        "validation":"Every CSR nonzero matched; lexical classification compared to historical code on every 257th row; label contribution sums reconcile.",
        "seconds":perf_counter()-start,"peak_rss_mib":peak_mib()})
    (DEST/"README.md").write_text("""# Exact position allocation

The original Phase 2.5A estimate is unchanged. This supplement enumerates every observed occurrence of fitted 3–5-character features on all 127,656 training rows. It uses the cached CSR TF-IDF values and saved linear coefficients. No model or TF-IDF fit is performed.

Each occurrence belongs to one of four original lexical categories or the residual no_lexical_span. Punctuation, repeated characters, digits and non-ASCII attributes are not added to this exclusive total. For each document and feature, split its absolute contribution evenly among matching occurrences in that document. Sum the allocated values by lexical category, then by label. This is a well-defined allocation of the document-level linear score terms. The model itself does not learn individual occurrence weights. The intercept is excluded, and the sum of absolute feature terms is not the absolute value of the full logit.

Feature count counts distinct fitted columns observed in the category, so counts across categories can overlap. Occurrences are counted with multiplicity and partitioned exactly. Total absolute logit contribution sums across all training documents. Cumulative mean divides this total by the total training document count. Mean absolute contribution per feature divides this cumulative mean by the number of features observed in the category, including zero contributions when they are absent. Contribution proportion divides category total by the label/scope total. All fitted features and the original label-specific top 100 are reported separately.

Examples are literal excerpts from the same fixed historical sample. Offsets are zero-based half-open Unicode character ranges. Raw offsets map from the analyzer's whitespace-collapsed string back to the original comment. Scope of examples is explanatory, not a frequency sample.
""",encoding="utf-8")
    print(f"Wrote exact contribution tables and {len(examples)} audited examples in {perf_counter()-start:.1f}s",flush=True)


if __name__ == "__main__":
    main()
