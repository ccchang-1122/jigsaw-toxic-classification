"""Train-only feature statistics and position-based Char LR taxonomy."""
from collections import Counter, defaultdict
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.phase25a.common import CACHE, OUT, coef, data, historical, load_sparse, peak_mib, save_plot
from src.phase25a.features import CATEGORIES, char_source, groups, occurrence_categories, token_positions
from src.utils import LABELS, write_json

DEST = OUT / "feature_importance"


def rank_features(matrix, targets, features, coefficients):
    n, d = matrix.shape
    frequency = np.bincount(matrix.indices, minlength=d)
    totals = np.bincount(matrix.indices, weights=matrix.data, minlength=d)
    mean = totals / n
    conditional = np.divide(totals, frequency, out=np.zeros_like(totals), where=frequency > 0)
    coef_rows, contribution_rows, overlap = [], [], []
    for j, label in enumerate(LABELS):
        weights = coefficients[j]
        positive_mask = targets[:, j] == 1
        positive_x = matrix[positive_mask]
        positive = np.bincount(positive_x.indices, minlength=d)
        del positive_x
        negative = frequency - positive
        magnitude = np.abs(weights) * mean
        selections = {
            "positive_coefficient": np.argsort(-weights, kind="stable")[:100],
            "negative_coefficient": np.argsort(weights, kind="stable")[:100],
            "mean_absolute_contribution": np.argsort(-magnitude, kind="stable")[:100],
        }
        overlap.append({"label": label, "positive_top100_overlap": len(set(selections["positive_coefficient"]) & set(selections["mean_absolute_contribution"])),
                        "negative_top100_overlap": len(set(selections["negative_coefficient"]) & set(selections["mean_absolute_contribution"])),
                        "spearman_abs_coefficient_vs_mean_abs_contribution": float(spearmanr(np.abs(weights), magnitude).statistic)})
        for kind, indices in selections.items():
            target = contribution_rows if kind == "mean_absolute_contribution" else coef_rows
            target.extend({"label": label, "ranking": kind, "rank": rank, "feature": str(features[i]), "feature_index": int(i),
                           "coefficient": weights[i], "document_frequency": frequency[i],
                           "positive_document_frequency": positive[i], "negative_document_frequency": negative[i],
                           "positive_occurrence_ratio": positive[i] / positive_mask.sum(),
                           "negative_occurrence_ratio": negative[i] / (~positive_mask).sum(),
                           "mean_tfidf": mean[i], "mean_signed_contribution": weights[i] * mean[i],
                           "mean_absolute_contribution": magnitude[i],
                           "mean_contribution_conditional_on_occurrence": conditional[i] * weights[i]}
                          for rank, i in enumerate(indices, 1))
    return pd.DataFrame(coef_rows), pd.DataFrame(contribution_rows), pd.DataFrame(overlap)


def taxonomy(train, all_features, contributions):
    features = set(all_features.feature) | set(contributions.feature)
    flags = {feature: groups(feature) for feature in features}
    stats, totals = defaultdict(Counter), Counter()
    chosen = np.sort(np.random.default_rng(42).choice(len(train), 12000, replace=False))
    for doc in train.comment_text.iloc[chosen]:
        text = char_source(doc)
        spans, ids = token_positions(text)
        for width in (3, 4, 5):
            for j in range(len(text) - width + 1):
                chunk = text[j:j+width]
                if chunk in features:
                    totals[chunk] += 1
                    stats[chunk].update(occurrence_categories(chunk, j, spans, ids, flags[chunk]))
    result = []
    for feature in sorted(features):
        for cat in CATEGORIES:
            result.append({"feature": feature, "category": cat, "sampled_training_documents": len(chosen),
                           "sampled_occurrences": totals[feature], "category_occurrences": stats[feature][cat],
                           "occurrence_share": stats[feature][cat] / totals[feature] if totals[feature] else np.nan})
    frame = pd.DataFrame(result)
    merged = contributions.merge(frame, on="feature", validate="many_to_many")
    merged["weighted_top_contribution"] = merged.mean_absolute_contribution * merged.occurrence_share
    records = []
    for label, subset in merged.groupby("label", sort=False):
        sum_contributions = contributions[contributions.label == label].mean_absolute_contribution.sum()
        for cat, part in subset.groupby("category", sort=False):
            records.append({"label": label, "category": cat, "top_feature_count": 100,
                            "features_observed_in_sample": int((part.sampled_occurrences > 0).sum()),
                            "features_with_category_observed": int((part.category_occurrences > 0).sum()),
                            "category_occurrences": part.category_occurrences.sum(),
                            "estimated_abs_contribution": part.weighted_top_contribution.sum(),
                            "estimated_share_of_top100_abs_contribution": part.weighted_top_contribution.sum() / sum_contributions})
    return frame, pd.DataFrame(records)


def figures(local, by_label):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for j, (name, (weights, _)) in enumerate(local.items()):
        for i, kind in enumerate(("positive_coefficient", "negative_coefficient")):
            subset = weights[(weights.label == "toxic") & (weights.ranking == kind)].head(8).iloc[::-1]
            ax = axes[j,i]
            ax.barh([ascii(term) for term in subset.feature], subset.coefficient)
            ax.set(title=f"{name}, toxic {kind.split('_')[0]}", xlabel="Signed coefficient")
    fig.suptitle("Training n=127,656 • selected weights, local only")
    save_plot(fig, DEST, "top_coefficients_local")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, (weights, _) in local.items():
        ax.scatter(weights.document_frequency, weights.coefficient.abs(), s=7, alpha=.24, label=name)
    ax.set(xscale="log", xlabel="Document frequency (training rows)", ylabel="Absolute coefficient", title="Top signed coefficients • six labels • training n=127,656")
    ax.legend()
    save_plot(fig, DEST, "coefficient_vs_document_frequency")

    pivot = by_label.pivot(index="label", columns="category", values="estimated_share_of_top100_abs_contribution").reindex(LABELS)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    im = ax.imshow(pivot, vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set(xticks=np.arange(len(pivot.columns)), xticklabels=pivot.columns,
           yticks=np.arange(len(pivot)), yticklabels=pivot.index, title="Position taxonomy • 12,000 sampled train texts • categories can overlap")
    ax.tick_params(axis="x", rotation=27)
    fig.colorbar(im, ax=ax, label="Estimated share of top-100 mean absolute contribution")
    save_plot(fig, DEST, "category_across_labels")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    totals = by_label.groupby("category").estimated_share_of_top100_abs_contribution.mean().sort_values()
    ax.barh(totals.index, totals)
    ax.set(xlabel="Average fraction over six equally weighted labels", title="Top-100 category contribution • 12,000 train texts • overlaps allowed")
    save_plot(fig, DEST, "category_contribution")


def main():
    start = perf_counter()
    train, val, _ = data()
    y = train[list(LABELS)].to_numpy()
    local, overlaps = {}, []
    for model in ("word_lr", "char_lr"):
        vectorizer, classifier, _ = historical(model, val)
        weights, _ = coef(classifier)
        matrix = load_sparse(CACHE / model / "train")
        selected, contribution, overlap = rank_features(matrix, y, vectorizer.get_feature_names_out(), weights)
        key = model.removesuffix("_lr")
        selected.to_csv(DEST / f"{key}_top_coefficients.csv", index=False)
        contribution.to_csv(DEST / f"{key}_top_contributions.csv", index=False)
        local[model] = (selected, contribution)
        overlaps.append(overlap.assign(model=model))
    frame, stats = taxonomy(train, *local["char_lr"])
    frame.to_csv(DEST / "feature_category_statistics.csv", index=False, na_rep="N/A")
    stats.to_csv(DEST / "per_label_feature_statistics.csv", index=False)
    pd.concat(overlaps).to_csv(DEST / "coefficient_contribution_overlap.csv", index=False)
    figures(local, stats)
    strongest = stats.loc[stats.groupby("label").estimated_share_of_top100_abs_contribution.idxmax()]
    lines = [f"- {r.label}: {r.category}, {r.estimated_share_of_top100_abs_contribution:.1%}" for r in strongest.itertuples()]
    breakdown = "\n".join(lines)
    (DEST / "feature_importance_summary.md").write_text(
        "# 字元特徵與實際貢獻\n\n"
        "兩個歷史模型均重現 validation 機率，使用區分大小寫的 100,000 維 TF-IDF 與相同 L2 LR（C=1）。"
        "詞級 tokenizer 保留標點、詞內撇號；連字號等符號是獨立 token。字元 analyzer 為 char。\n\n"
        "全體訓練留言的平均絕對貢獻為 |weight| × mean TF-IDF。單看係數忽略了實際活躍頻率。"
        "分類依原始訓練文件經歷史空白規則後的詞界位置，以固定 12,000 筆訓練文件抽樣。"
        "下列是每標籤前 100 名平均絕對貢獻的最大類別；文字位置及字元屬性可重疊，比例可加總超過 100%。"
        "類別占比採每特徵的抽樣出現比例加權，屬於描述性估計。\n\n"
        + breakdown + "\n\n"
        "字元片段與跨詞、邊界和標點可以同時出現。此表沒有標註詞法、動詞、語意或故意拼寫變形；"
        "區分模型使用與額外效能需配合特徵消融。原始 feature strings 和係數圖留在本機。\n", encoding="utf-8")
    write_json(DEST / "analysis.json", {"seconds": perf_counter() - start, "peak_rss_mib": peak_mib(), "taxonomy_records": len(frame)})
    print("Importance, coefficient overlap, observed-position taxonomy and figures complete.", flush=True)


if __name__ == "__main__":
    main()
