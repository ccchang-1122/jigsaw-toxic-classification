"""Create an exact-group-safe multilabel split and fit vocabulary on train only."""
from collections import Counter

from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
import numpy as np
import pandas as pd

from src.dataset import official_train
from src.duplicates import exact_group
from src.preprocessing import TOKENIZER, count_tokens, fit_vocabulary, normalize_duplicate_text
from src.utils import LABELS, OUTPUTS, PROCESSED, ROOT, SEED, SPLITS, read_config, read_json, sha256_file, write_json

EDA = OUTPUTS / "eda"


def make_split(frame):
    hashes = frame.comment_text.map(exact_group)
    groups = frame[list(LABELS)].groupby(hashes, sort=False).max()
    splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    train_idx, val_idx = next(splitter.split(np.zeros((len(groups), 1)), groups.to_numpy()))
    assert len(train_idx) + len(val_idx) == len(groups)
    validation = set(groups.index[val_idx])
    assignments = pd.DataFrame({"id": frame.id, "group_id": hashes,
                                "split": np.where(hashes.isin(validation), "validation", "train")})
    if not assignments.id.is_unique or assignments.groupby("group_id").split.nunique().max() != 1:
        raise ValueError("ID or exact-group split leakage")
    return assignments


def vocabulary_tables(train, val, capacity, lowercase):
    train_counts = count_tokens(train.comment_text, lowercase)
    val_counts = count_tokens(val.comment_text, lowercase)
    pd.DataFrame(train_counts.most_common(), columns=["token", "frequency"]).to_csv(EDA / "training_token_frequency.csv", index=False)
    rows = []
    for cap in (5000, 10000, 20000, 30000, 50000):
        vocabulary = set(fit_vocabulary(train_counts, cap)[2:])
        for name, counts in (("train", train_counts), ("validation", val_counts)):
            total = sum(counts.values())
            hits = sum(counts[token] for token in vocabulary)
            unique_hits = len(vocabulary & counts.keys())
            rows.append({"capacity_including_specials": cap, "split": name, "vocabulary_types": len(vocabulary),
                         "total_tokens": total, "unique_tokens": len(counts), "total_covered": hits,
                         "coverage": hits / total, "oov_rate": 1 - hits / total,
                         "type_coverage": unique_hits / len(counts)})
    coverage = pd.DataFrame(rows)
    coverage.to_csv(EDA / "vocabulary_coverage.csv", index=False)
    write_json(PROCESSED / "vocabulary.json", {
        "tokenizer": TOKENIZER, "lowercase": lowercase, "fit_split": "train",
        "capacity_including_specials": capacity, "tokens": fit_vocabulary(train_counts, capacity),
        "assignments_sha256": sha256_file(SPLITS / "assignments.csv"),
    })
    return coverage


def main():
    stats = read_json(EDA / "dataset_statistics.json")
    config = read_config(ROOT / "configs/textcnn.yaml")
    frame = official_train()
    assignments = make_split(frame)
    SPLITS.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(SPLITS / "assignments.csv", index=False)
    train = frame.loc[assignments.split.eq("train")]
    val = frame.loc[assignments.split.eq("validation")]
    rows = []
    for name, part in (("official_train", frame), ("train", train), ("validation", val)):
        for label in LABELS:
            p = int(part[label].sum())
            rows.append({"split": name, "rows": len(part), "label": label, "positive": p,
                         "negative": len(part) - p, "positive_ratio": p / len(part)})
    pd.DataFrame(rows).to_csv(EDA / "split_label_distribution.csv", index=False)
    names = assignments.set_index("id").split
    near = pd.read_csv(EDA / "near_duplicate_pairs.csv", dtype={"id_a": str, "id_b": str})
    cross_near = int(near.id_a.map(names).ne(near.id_b.map(names)).sum())
    train_normalized = set(train.comment_text.map(normalize_duplicate_text))
    val_normalized = val.comment_text.map(normalize_duplicate_text)
    cross_normalized = train_normalized & set(val_normalized)
    split = {"seed": SEED, "method": "Iterative multilabel stratification on exact SHA-256 groups, using label union per group",
             "train_rows": len(train), "validation_rows": len(val), "validation_fraction": len(val) / len(frame),
             "exact_group_count": int(assignments.group_id.nunique()), "sample_id_overlap": 0, "exact_group_overlap": 0,
             "normalized_overlap_distinct": len(cross_normalized),
             "normalized_overlap_validation_rows": int(val_normalized.isin(cross_normalized).sum()),
             "near_candidate_pairs_cross_split": cross_near, "assignments_sha256": sha256_file(SPLITS / "assignments.csv")}
    write_json(EDA / "split_verification.json", split)
    coverage = vocabulary_tables(train, val, config["model"]["vocab_size"], config["preprocessing"]["lowercase"])
    selected_cap = config["model"]["max_seq_len"]
    cut = pd.read_csv(EDA / "truncation.csv")
    cuts = cut[cut.max_seq_len.eq(selected_cap)].set_index("label_positive_subset").truncation_ratio.to_dict()
    cover = coverage[(coverage.split == "validation") & (coverage.capacity_including_specials == config["model"]["vocab_size"])].iloc[0]
    verified = stats["verification"]
    exact = stats["duplicates"]["exact"]
    normalized = stats["duplicates"]["normalized"]
    approx = stats["duplicates"]["near_duplicate"]
    truncation_text = ", ".join(f"{label} {value:.2%}" for label, value in cuts.items())
    (EDA / "eda_summary.md").write_text(f"""# Jigsaw EDA

Official training contains {len(frame):,} rows and {stats['at_least_one_positive']:,} have at least one positive label. The training corpus has {stats['descriptive_unique_tokens']:,} distinct model tokens before the development split. This count is descriptive. The production vocabulary and TF-IDF are fitted on the {len(train):,} training rows only. The {len(val):,} validation rows have {cover['coverage']:.2%} token coverage at vocabulary capacity {int(cover['capacity_including_specials']):,}.

At {selected_cap} tokens, official-train truncation rates are {truncation_text}. Phase 1 retains 128 as the fixed first-run budget. The longer tail and label-specific rates are tracked in the error analysis before any later sequence length experiment.

Official test contains {verified['files']['test.csv.gz']['rows']:,} rows. Of these, {verified['files']['test_labels.csv.gz']['binary_label_rows']:,} have binary annotations and {verified['files']['test_labels.csv.gz']['all_minus_one_rows']:,} are marked with six -1 sentinels. There are {verified['cross_official_exact']['distinct_texts']} exact train/test text overlaps. Future official scoring should use only binary-labeled test rows. A duplicate-exclusion sensitivity analysis should be reported separately if a broader overlap definition is used.

Exact duplicates form {exact['groups']} groups with {exact['conflicting_label_groups']} conflicts. NFKC, casefold and whitespace normalization finds {normalized['groups']} groups with {normalized['conflicting_label_groups']} conflicts. The bounded MinHash LSH audit found {approx['verified_pairs']:,} near-duplicate pairs with normalized character 5-gram Jaccard at least {approx['threshold']:.2f}; {approx['conflicting_label_pairs']:,} have different label vectors. Approximate search excludes strings under {approx['min_normalized_chars']} normalized characters, indexes one representative per normalized text, and caps buckets and candidate lists. Counts are lower bounds, and no near duplicates were removed.

Iterative multilabel stratification uses the union of positive labels in each exact group and targets 80/20 across groups. It cannot simultaneously guarantee exact row counts and per-label quotas when group sizes vary. The realized validation fraction is {split['validation_fraction']:.3%}. There are zero shared sample IDs or exact groups, with {cross_near:,} detected near pairs across splits and {len(cross_normalized):,} shared normalized strings across splits. See the split label table for realized rare-label support and the separate near-duplicate review sample.

The official test is reserved for a later phase and has no model predictions or evaluation here.
""", encoding="utf-8")
    print(split, flush=True)


if __name__ == "__main__":
    main()
