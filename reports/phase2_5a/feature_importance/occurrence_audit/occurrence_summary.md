# Phase 2.5A 字元位置與特徵貢獻補充

這份檔案記錄已完成的歷史定義稽核與全訓練集重算。原報告的 toxic 詞界占比 **60.7006%** 指同標籤貢獻前 100 名；採所有 100,000 欄時是 **36.6452%**。分析沿用既有 Char LR、127,656 筆 train 與已保存的 CSR TF-IDF，沒有重新擬合。

## 既有位置判定

```python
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
```

LEXICAL 使用 `[^\W_]+(?:['’][^\W_]+)*`。先在與歷史 analyzer 相同的多重空白塌縮後文字上取得 Python 的半開 offset，並將詞外位置標為 -1。Within-word 覆蓋恰好一個詞、完全包含在詞內，且範圍小於完整詞；只貼著詞頭或詞尾仍屬詞內。Complete-word 是 n-gram 與詞的起訖完全相同。Boundary 碰到恰好一個詞而超出詞外。Cross-word 碰到至少兩個詞，可以隔著非空白的標點。原版沒有把位置映回未正規化字串。

單次出現的四種位置類別互斥。同一 n-gram 在不同文件甚至同一文件可進不同類別。標點、重複字元、數字與非 ASCII 是可重疊的附加屬性。原版 other 只有在沒有任何位置或屬性時才使用。

## 歷史 60.7% 的分子與分母

以 `np.random.default_rng(42).choice(len(train), 12000, replace=False)` 從 train 抽取並排序 12,000 筆文件。六標籤的 Top 正係數、負係數與平均絕對貢獻特徵取聯集，共 700 個字串；逐一掃過所有符合的 3–5 字元視窗。計數每次出現，分類占比則用下方公式加權。

```python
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
```

對 toxic，在貢獻排名前 100 的特徵上，分子為 **0.5639826423**，也就是每個特徵的全 train 平均絕對貢獻乘以其抽樣詞界比例再加總。分母 **0.9291217130** 是同 100 個特徵的全 train 平均絕對貢獻總和。兩者相除為 **60.7006202%**。這是加權累計平均絕對貢獻，沒有直接用詞界次數當分子。平均絕對貢獻是該標籤的絕對係數乘以全 train 的平均 TF-IDF。

## 全訓練集的互斥貢獻

逐筆把 `abs(係數 × 該文件的 TF-IDF)` 依該文件內相同特徵的出現次數等分，再依實際位置加總。四類之外另設 `no_lexical_span`，包含所有未碰任何詞的出現；此類不同於原版 other。不另加標點等附加屬性，避免同一次貢獻重複進入分母。特徵數是該類曾出現的不同欄位數，不能跨列直接相加；出現次數及貢獻可相加。每文件平均除以 127,656，每特徵每文件平均再除以該類不同欄位數。各特徵絕對值的總和排除截距，也不等於整個 logit 的絕對值。這是對現有係數的分配規則，不是模型學到的單次權重。

| 範圍 | 類別 | 特徵數 | 出現次數 | 絕對貢獻總和 | 每文件累計平均 | 每特徵每文件平均 | 占比 |
|---|---|---:|---:|---:|---:|---:|---:|
| all_fitted_features | within_word | 28,648 | 42,328,504 | 284,201.00 | 2.226303 | 7.77124e-05 | 33.6157% |
| all_fitted_features | word_boundary | 28,717 | 47,331,411 | 309,814.08 | 2.426945 | 8.45125e-05 | 36.6452% |
| all_fitted_features | cross_word | 42,128 | 41,595,548 | 214,007.98 | 1.676443 | 3.9794e-05 | 25.3132% |
| all_fitted_features | complete_word | 8,402 | 4,013,663 | 32,102.35 | 0.251475 | 2.99304e-05 | 3.7971% |
| all_fitted_features | no_lexical_span | 652 | 634,251 | 5,316.10 | 0.041644 | 6.38711e-05 | 0.6288% |
| historical_top100 | within_word | 37 | 2,173,078 | 35,266.55 | 0.276262 | 0.00746655 | 29.7337% |
| historical_top100 | word_boundary | 59 | 7,166,692 | 71,995.77 | 0.563983 | 0.00955903 | 60.7006% |
| historical_top100 | cross_word | 4 | 295,897 | 2,975.29 | 0.023307 | 0.00582678 | 2.5085% |
| historical_top100 | complete_word | 33 | 750,343 | 8,370.35 | 0.065570 | 0.00198696 | 7.0572% |
| historical_top100 | no_lexical_span | 0 | 0 | 0.00 | 0.000000 | N/A | 0.0000% |

全量補算核對了 97,948,234 個稀疏非零值和 135,903,377 次已擬合 n-gram 出現。同一範圍內，各列貢獻合計已與稀疏矩陣原始貢獻核對，所有占比加總為 100%（浮點精度）。限制回 toxic 的歷史 Top 100 時得到 **60.7006202%** 的詞界占比，與歷史抽樣估計一致到浮點精度。

[六標籤完整貢獻](exclusive_category_contributions.csv) · [歷史 Top 100 對照](historical_vs_exact_top100.csv) · [稽核紀錄](audit.json)
