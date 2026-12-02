"""Explore the pinned official training data before selecting any model."""
from collections import Counter
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.dataset import official_train
from src.duplicates import minhash_candidates
from src.preprocessing import count_tokens, normalize_duplicate_text, tokenize
from src.utils import LABELS, OUTPUTS, read_json, write_json

EDA = OUTPUTS / "eda"
CAPS = (64, 128, 256, 512)


def save_plot(fig, name):
    fig.tight_layout()
    fig.savefig(EDA / f"{name}.png", dpi=140)
    plt.close(fig)


def distribution(frame):
    y = frame[list(LABELS)].to_numpy(dtype=np.int64)
    positives = y.sum(axis=0)
    neg = len(frame) - positives
    labels = pd.DataFrame({"label": LABELS, "positive": positives, "negative": neg,
                           "positive_ratio": positives / len(frame), "negative_to_positive": neg / positives})
    labels.to_csv(EDA / "label_distribution.csv", index=False)
    sums = y.sum(axis=1)
    pd.Series(sums, name="positive_labels").value_counts().sort_index().rename("count").to_csv(EDA / "positive_labels_per_sample.csv")
    combinations = Counter(tuple(LABELS[i] for i in np.flatnonzero(row)) for row in y)
    pd.DataFrame([{"labels": "+".join(key) or "(all negative)", "count": count}
                  for key, count in combinations.most_common()]).to_csv(EDA / "label_combinations.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(labels.label, labels.positive)
    ax.set(ylabel="Positive rows", title="Official train label counts")
    ax.tick_params(axis="x", rotation=25)
    save_plot(fig, "label_distribution")
    co = y.T @ y
    matrices = {"label_cooccurrence": (co, "d"), "label_conditional": (co / positives[:, None], ".2f"),
                "label_pearson": (np.corrcoef(y, rowvar=False), ".2f"),
                "label_jaccard": (co / (positives[:, None] + positives - co), ".2f")}
    for name, (values, fmt) in matrices.items():
        table = pd.DataFrame(values, index=LABELS, columns=LABELS)
        table.rename_axis("row_label").to_csv(EDA / f"{name}.csv")
        fig, ax = plt.subplots(figsize=(8.2, 6))
        sns.heatmap(table, annot=True, fmt=fmt, cmap="mako", ax=ax)
        ax.set_title("P(column label | row label)" if name == "label_conditional" else name.replace("_", " ").title())
        save_plot(fig, name)
    return {"all_negative": int((sums == 0).sum()), "at_least_one_positive": int((sums > 0).sum()),
            "positive_counts": dict(zip(LABELS, map(int, positives), strict=True))}


def lengths(frame):
    vals = {"characters": frame.comment_text.map(len).to_numpy(),
            "whitespace_words": frame.comment_text.map(lambda x: len(x.split())).to_numpy(),
            "model_tokens": frame.comment_text.map(lambda x: len(tokenize(x))).to_numpy()}
    rows = []
    for unit, values in vals.items():
        rows.append({"unit": unit, "min": int(values.min()), "max": int(values.max()), "mean": float(values.mean()),
                     **{f"p{p}": float(np.percentile(values, p)) for p in (50, 75, 90, 95, 99)}})
    pd.DataFrame(rows).rename(columns={"p50": "median"}).to_csv(EDA / "text_length_statistics.csv", index=False)
    token_lengths = vals["model_tokens"]
    truncation = []
    for name in ("all", *LABELS):
        mask = np.ones(len(frame), dtype=bool) if name == "all" else frame[name].to_numpy() == 1
        for limit in CAPS:
            cut = token_lengths[mask] > limit
            truncation.append({"label_positive_subset": name, "max_seq_len": limit, "rows": int(mask.sum()),
                               "truncated": int(cut.sum()), "truncation_ratio": float(cut.mean())})
    pd.DataFrame(truncation).to_csv(EDA / "truncation.csv", index=False)
    for kind in ("histogram", "cdf", "boxplot"):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for ax, (unit, values) in zip(axes, vals.items(), strict=True):
            if kind == "histogram":
                ax.hist(np.log1p(values), bins=50)
                ax.set(xlabel=f"log(1 + {unit})", ylabel="Rows")
            elif kind == "cdf":
                ax.plot(np.sort(values), (np.arange(len(values)) + 1) / len(values))
                ax.set(xlabel=unit, ylabel="CDF", xscale="symlog")
            else:
                ax.boxplot(values, orientation="horizontal", showfliers=True, flierprops={"markersize": 1})
                ax.set(xlabel=unit, xscale="symlog")
            ax.set_title(unit.replace("_", " ").title())
        save_plot(fig, f"length_{kind}")
    return token_lengths


def duplicate_stats(frame):
    normalized = frame.comment_text.map(normalize_duplicate_text)
    results = {}
    for name, keys in (("exact", frame.comment_text), ("normalized", normalized)):
        sizes = keys.value_counts()
        labels = frame[list(LABELS)].to_numpy() @ (1 << np.arange(len(LABELS)))
        conflicts = pd.DataFrame({"key": keys, "code": labels}).groupby("key").code.nunique()
        results[name] = {"groups": int((sizes > 1).sum()), "rows_in_groups": int(sizes[sizes > 1].sum()),
                         "extra_rows": int((sizes - 1).sum()), "conflicting_label_groups": int((conflicts > 1).sum())}
    pairs, method = minhash_candidates(normalized.tolist())
    table = pd.DataFrame([{"id_a": frame.id.iat[i], "id_b": frame.id.iat[j], "similarity": score,
                           "same_labels": bool((frame.iloc[i][list(LABELS)] == frame.iloc[j][list(LABELS)]).all())}
                          for i, j, score in pairs],
                         columns=["id_a", "id_b", "similarity", "same_labels"])
    table.to_csv(EDA / "near_duplicate_pairs.csv", index=False)
    sample = (table.groupby("same_labels", group_keys=False).sample(n=1, random_state=42)
              if len(table) else table)
    remaining = table.drop(sample.index)
    sample = pd.concat([sample, remaining.sample(n=min(10, len(remaining)), random_state=42)]).copy()
    texts = frame.set_index("id").comment_text
    sample["text_a"] = sample.id_a.map(texts)
    sample["text_b"] = sample.id_b.map(texts)
    sample.to_csv(EDA / "near_duplicate_review_sample.csv", index=False)
    results["near_duplicate"] = {**method, "conflicting_label_pairs": int((~table.same_labels).sum()) if len(table) else 0,
                                 "review_sample_pairs": len(sample)}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    EDA.mkdir(parents=True, exist_ok=True)
    verified = read_json(EDA / "dataset_verification.json")
    if verified["problems"]:
        raise ValueError("Dataset verification did not pass")
    frame = official_train()
    label_stats = distribution(frame)
    lengths(frame)
    counts = count_tokens(frame.comment_text)
    pd.DataFrame(counts.most_common(), columns=["token", "frequency"]).to_csv(EDA / "descriptive_official_train_token_frequency.csv", index=False)
    print("Label, length and descriptive vocabulary outputs saved. Starting duplicate search.", flush=True)
    duplicates = duplicate_stats(frame)
    stats = {"official_train_rows": len(frame), **label_stats, "descriptive_unique_tokens": len(counts),
             "descriptive_tokens": int(sum(counts.values())), "duplicates": duplicates, "verification": verified}
    write_json(EDA / "dataset_statistics.json", stats)
    print("Finished EDA and bounded duplicate search.", flush=True)


if __name__ == "__main__":
    main()
