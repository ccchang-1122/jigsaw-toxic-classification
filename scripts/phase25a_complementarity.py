"""Describe fixed and cross-fitted Word/Char LR disagreements on aligned IDs."""
from collections import defaultdict
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata

from scripts.error_analysis import CANONICAL_VARIANTS, RULES
from src.phase2.common import BASE, OUT as P2, metrics, target_matrix, validate_predictions
from src.phase2.thresholds import measure_binary
from src.phase25a.common import CACHE, OUT, coef, data, historical, load_sparse, peak_mib, save_plot
from src.phase25a.features import REPEAT, punctuation
from src.preprocessing import tokenize
from src.utils import LABELS, write_json

DEST = OUT / "error_complementarity"
KEYS = ("both_wrong", "word_only_correct", "char_only_correct", "both_correct")
LIMITS = [32, 64, 128, 256, 512]
MODEL_KEYS = ("word_lr", "char_lr", "textcnn")


def load_decisions(val, folds, probs):
    labels = target_matrix(val)
    fixed, oof, thresholds = {}, {}, {}
    chosen = pd.read_csv(P2 / "threshold/per_label_thresholds.csv")
    for key in MODEL_KEYS:
        source = pd.read_csv(P2 / "threshold/oof" / f"{key}.csv", dtype={"id": str}).set_index("id")
        if not source.index.is_unique or set(source.index) != set(val.id):
            raise ValueError("Phase 2 OOF IDs do not match")
        frame = source.loc[val.id]
        np.testing.assert_array_equal(frame.fold, folds)
        np.testing.assert_array_equal(frame[[f"y_{label}" for label in LABELS]], labels)
        np.testing.assert_allclose(frame[[f"p_{label}" for label in LABELS]], probs[key], rtol=0, atol=1e-12)
        used = chosen[(chosen.model == key) & (chosen.strategy == "per_label")]
        pivot = used.pivot(index="fold", columns="label", values="threshold")
        thresholds[key] = pivot.loc[folds, list(LABELS)].to_numpy()
        fixed[key] = probs[key] >= .5
        oof[key] = frame[[f"per_label_{label}" for label in LABELS]].to_numpy(dtype=bool)
        np.testing.assert_array_equal(probs[key] >= thresholds[key], oof[key])
    return {"fixed": fixed, "cross_fitted": oof}, thresholds


def property_table(val, models, matrices):
    w, c = models["word_lr"][0], models["char_lr"][0]
    analyzer_w, analyzer_c = w.build_analyzer(), c.build_analyzer()
    wn, cn = [np.diff(matrices[name].indptr) for name in MODEL_KEYS[:2]]
    rows = []
    for j, doc in enumerate(val.comment_text):
        tokens = tokenize(doc)
        word_candidates, char_candidates = len(set(analyzer_w(doc))), len(set(analyzer_c(doc)))
        if wn[j] > word_candidates or cn[j] > char_candidates:
            raise ValueError("Sparse feature counts exceed emitted analyzer candidates")
        unusual = [t for t in tokens if t not in w.vocabulary_]
        rows.append({"token_length": len(tokens), "character_length": len(doc),
                     "word_unigram_oov_ratio": len(unusual) / max(len(tokens), 1),
                     "word_feature_coverage": wn[j] / max(word_candidates, 1),
                     "char_feature_coverage": cn[j] / max(char_candidates, 1),
                     "word_nnz": int(wn[j]), "char_nnz": int(cn[j]),
                     "punctuation_ratio": sum(map(punctuation, doc)) / max(len(doc), 1),
                     "repeated_character": int(bool(REPEAT.search(doc))),
                     "digit_occurrence": int(any(ch.isdecimal() for ch in doc)),
                     "non_alpha_token": int(any(not t.isalpha() for t in tokens)),
                     "phase1_spelling_rule": int(any(m.group(0).lower() not in CANONICAL_VARIANTS
                          for m in RULES["spelling_variation"].finditer(doc)))})
    return pd.DataFrame(rows)


def groups_and_props(y, probs, decisions, properties):
    raw, grouped, sample_rows, label_rows, compare = [], [], [], [], []
    tokens = properties.token_length.to_numpy()
    strata = np.searchsorted(LIMITS, tokens, side="left")
    trunc = tokens > 128
    label_codes = y @ (1 << np.arange(len(LABELS)))
    values = properties.to_numpy(dtype=float)
    for protocol, model_predictions in decisions.items():
        word = model_predictions["word_lr"] == y
        char = model_predictions["char_lr"] == y
        scope_defs = [("sample", "all_six", word.all(axis=1), char.all(axis=1), label_codes)]
        scope_defs.extend(("label", label, word[:, i], char[:, i], y[:, i]) for i, label in enumerate(LABELS))
        for scope, label, a, b, status in scope_defs:
            code = a.astype(np.int8) + 2*b.astype(np.int8)
            target = sample_rows if scope == "sample" else label_rows
            for selected_status in (None, *([0, 1] if scope == "label" else [])):
                status_mask = np.ones(len(y), bool) if selected_status is None else status == selected_status
                for i, label_group in enumerate(KEYS):
                    count = int(((code == i) & status_mask).sum())
                    target.append({"protocol": protocol, "label": label, "ground_truth": "all" if selected_status is None else selected_status,
                                   "group": label_group, "rows": count, "support": int(status_mask.sum()), "rate": count / status_mask.sum()})
            for selected_status in (None, *([0, 1] if scope == "label" else [])):
                status_mask = np.ones(len(y), bool) if selected_status is None else status == selected_status
                for i in (1, 2):
                    subset = values[(code == i) & status_mask]
                    for j, name in enumerate(properties):
                        raw.append({"protocol": protocol, "scope": scope, "label": label, "group": KEYS[i],
                                    "ground_truth": "all" if selected_status is None else selected_status,
                                    "property": name, "n": len(subset), "mean": subset[:,j].mean() if len(subset) else np.nan,
                                    "median": np.median(subset[:,j]) if len(subset) else np.nan,
                                    "low_support_lt10": len(subset) < 10})
            for cell in np.unique(status):
                for size in range(len(LIMITS)+1):
                    mask = (status == cell) & (strata == size)
                    only_a = values[mask & (code == 1)]
                    only_b = values[mask & (code == 2)]
                    shared = min(len(only_a), len(only_b))
                    if len(only_a) + len(only_b) == 0:
                        continue
                    for j, name in enumerate(properties):
                        grouped.append({"protocol": protocol, "scope": scope, "label": label, "ground_truth_or_label_vector": int(cell),
                                        "length_bin": size, "above_128_full_text_control": size >= 3,
                                        "property": name, "word_only_n": len(only_a), "char_only_n": len(only_b),
                                        "matched_weight_per_side": shared, "low_support_lt5": shared < 5,
                                        "word_mean": only_a[:,j].mean() if len(only_a) else np.nan,
                                        "char_mean": only_b[:,j].mean() if len(only_b) else np.nan,
                                        "char_minus_word": (only_b[:,j].mean()-only_a[:,j].mean()) if shared else np.nan})
        for model_key in MODEL_KEYS:
            scores, labels = metrics(y, probs[model_key])
            overall, per = measure_binary(y, model_predictions[model_key], scores, labels)
            compare.extend({"protocol": protocol, "model": model_key, **row} for row in [{"label": "overall", **overall}, *per])
    raw_df = pd.DataFrame(raw)
    grouped_df = pd.DataFrame(grouped)
    standardized = []
    for key, cells in grouped_df.groupby(["protocol", "scope", "label", "property"], sort=False):
        for policy, minimum in (("any_overlap", 1), ("both_groups_ge_5", 5)):
            eligible = cells.matched_weight_per_side >= minimum
            kept = cells[eligible]
            weights = kept.matched_weight_per_side
            standardized.append(dict(zip(("protocol", "scope", "label", "property"), key, strict=True),
                                granularity="standardized", support_rule=policy,
                                word_only_n=int(cells.word_only_n.sum()), char_only_n=int(cells.char_only_n.sum()),
                                matched_weight_per_side=int(weights.sum()), support_cells=int(eligible.sum()),
                                word_mean=float(np.average(kept.word_mean, weights=weights)) if len(kept) else np.nan,
                                char_mean=float(np.average(kept.char_mean, weights=weights)) if len(kept) else np.nan,
                                char_minus_word=float(np.average(kept.char_minus_word, weights=weights)) if len(kept) else np.nan))
    strata_df = pd.concat([grouped_df.assign(granularity="cell"), pd.DataFrame(standardized)], ignore_index=True)
    return pd.DataFrame(sample_rows), pd.DataFrame(label_rows), raw_df, strata_df, pd.DataFrame(compare)


def ranking(y, p):
    rows = []
    _, a = metrics(y, p["word_lr"])
    _, b = metrics(y, p["char_lr"])
    for i, label in enumerate(LABELS):
        rw, rc = [(rankdata(p[key][:, i], method="average") - 1) / (len(y)-1) for key in MODEL_KEYS[:2]]
        delta = rc-rw
        for status in (0, 1):
            mask = y[:,i] == status
            q = delta[mask]
            rows.append({"label": label, "ground_truth": status, "rows": int(mask.sum()),
                         "word_mean_rank_percentile": rw[mask].mean(), "char_mean_rank_percentile": rc[mask].mean(),
                         "mean_rank_change": q.mean(), "median_rank_change": np.median(q),
                         "ranked_higher_by_char": int((q>0).sum()), "ranked_lower_by_char": int((q<0).sum()),
                         "rank_unchanged": int((q==0).sum()), "roc_auc_delta": b[i]["roc_auc"]-a[i]["roc_auc"],
                         "ap_delta": b[i]["average_precision"]-a[i]["average_precision"]})
    return pd.DataFrame(rows)


def stratified_sample(indices, keys, limit, rng):
    buckets = [rng.permutation(indices[keys[indices] == key]).tolist() for key in np.unique(keys[indices])]
    rng.shuffle(buckets)
    result = []
    while buckets and len(result) < limit:
        for bucket in buckets:
            if len(result) < limit:
                result.append(bucket.pop())
        buckets = [bucket for bucket in buckets if bucket]
    return result


def local_cases(val, y, probs, decisions, thresholds, models, matrices, properties):
    rows, feature_rows, availability = [], [], []
    names = {k: v[0].get_feature_names_out() for k,v in models.items()}
    parameters = {k: coef(v[1]) for k,v in models.items()}
    bins = np.searchsorted(LIMITS, properties.token_length.to_numpy(), side="left")
    rng = np.random.default_rng(42)
    for protocol, preds in decisions.items():
        for i, label in enumerate(LABELS):
            correct = (preds["word_lr"][:,i] == y[:,i]).astype(int) + 2*(preds["char_lr"][:,i] == y[:,i])
            status_size = y[:,i] * (len(LIMITS)+1) + bins
            for code, limit in ((2,20), (1,20), (0,10), (3,5)):
                available = np.flatnonzero(correct == code)
                samples = stratified_sample(available, status_size, min(limit, len(available)), rng)
                availability.append({"protocol": protocol, "label": label, "group": KEYS[code],
                                     "requested": limit, "available": len(available), "selected": len(samples)})
                for idx in samples:
                    case = f"{protocol}-{label}-{val.id.iloc[idx]}"
                    doc = val.comment_text.iloc[idx]
                    novel = [t for t in tokenize(doc) if t not in models["word_lr"][0].vocabulary_]
                    nums = {f"{name}_p": probs[name][idx,i] for name in MODEL_KEYS}
                    cuts = {f"{name}_threshold": .5 if protocol == "fixed" else thresholds[name][idx,i] for name in MODEL_KEYS}
                    attribution = {}
                    for key, matrix in matrices.items():
                        w, intercepts = parameters[key]
                        row = matrix[idx]
                        columns, amounts = row.indices, row.data * w[i, row.indices]
                        observed_logit = float(models[key][1].estimators_[i].decision_function(row)[0])
                        manual = float(intercepts[i] + amounts.sum())
                        np.testing.assert_allclose(observed_logit, manual, atol=1e-10, rtol=0)
                        np.testing.assert_allclose(expit(manual), probs[key][idx,i], atol=1e-12, rtol=0)
                        chosen_pos = [j for j in np.argsort(-amounts, kind="stable")[:8] if amounts[j] > 0]
                        chosen_neg = [j for j in np.argsort(amounts, kind="stable")[:8] if amounts[j] < 0]
                        remainder = float(amounts.sum() - amounts[chosen_pos+chosen_neg].sum())
                        attribution.update({f"{key}_intercept": intercepts[i], f"{key}_logit": observed_logit,
                                            f"{key}_remaining": remainder, f"{key}_abs_reconstruction_error": abs(manual-observed_logit)})
                        for sign, selected in (("positive", chosen_pos), ("negative", chosen_neg)):
                            for rank, j in enumerate(selected, 1):
                                feature_rows.append({"case": case, "id": val.id.iloc[idx], "model": key, "protocol": protocol,
                                    "label": label, "feature": str(names[key][columns[j]]), "sign": sign, "rank": rank,
                                    "coefficient": w[i, columns[j]], "tfidf": row.data[j], "signed_contribution": amounts[j]})
                    positive_score_needed = bool(y[idx, i])
                    raw_pattern = "word score and character score differ relative to their cutoff"
                    if code == 2:
                        raw_pattern = ("Char LR recovered a positive" if positive_score_needed else "Char LR avoided a false positive")
                    elif code == 1:
                        raw_pattern = ("Word LR recovered a positive" if positive_score_needed else "Word LR avoided a false positive")
                    explanation = f"{raw_pattern}; {len(novel)} word unigram token occurrences outside the fitted vocabulary. Signed features show model bookkeeping."
                    rows.append({"case": case, "id": val.id.iloc[idx], "protocol": protocol, "label": label,
                                 "actual": int(y[idx,i]), "group": KEYS[code], "comment_text": doc, "unique_oov_tokens": repr(sorted(set(novel))[:30]),
                                 "explanation": explanation, **properties.iloc[idx].to_dict(), **nums, **cuts, **attribution})
    return pd.DataFrame(rows), pd.DataFrame(feature_rows), pd.DataFrame(availability)


def plots(sample, label, standardized, ranks, cases, values):
    fig, ax = plt.subplots(figsize=(8,4.4))
    grid = sample.pivot(index="protocol",columns="group",values="rate").reindex(columns=KEYS)
    grid.plot.bar(stacked=True, ax=ax, rot=0)
    ax.set(title="Six-label exact match • validation n=31,915", xlabel="", ylabel="Fraction")
    ax.legend(fontsize=8)
    save_plot(fig, DEST, "sample_complementarity")

    fig, ax = plt.subplots(figsize=(9,4.5))
    rows = label[(label.protocol == "cross_fitted") & (label.ground_truth.astype(str) == "all")]
    rows.pivot(index="label", columns="group", values="rate").loc[list(LABELS), list(KEYS)].plot.bar(stacked=True, ax=ax, rot=25)
    ax.set(title="Label decisions • OOF • n=31,915 per label", xlabel="", ylabel="Fraction")
    ax.legend(fontsize=8)
    save_plot(fig, DEST, "label_complementarity")

    sel = standardized.query("scope == 'sample' and granularity == 'standardized' and support_rule == 'any_overlap' and protocol == 'cross_fitted'")
    fig, ax = plt.subplots(figsize=(9, 5))
    subset = sel[sel.property.isin(["word_unigram_oov_ratio", "word_feature_coverage", "char_feature_coverage",
                                   "punctuation_ratio", "repeated_character", "digit_occurrence", "non_alpha_token"])].copy()
    subset["delta_pp"] = subset.char_minus_word * 100
    ax.barh(subset.property, subset.delta_pp)
    ax.set(title="Exact-match disagreement • OOF • same label vector and length bin",
           xlabel="Char-only minus Word-only (percentage points)")
    save_plot(fig, DEST, "matched_group_properties")

    fig, ax = plt.subplots(figsize=(8,4.6))
    r = ranks[ranks.ground_truth == 1].set_index("label").reindex(LABELS)
    r[["roc_auc_delta","ap_delta","mean_rank_change"]].plot.bar(rot=20, ax=ax)
    ax.set(title="Char LR minus Word LR • validation n=31,915 • average ranks for ties",xlabel="",ylabel="Absolute difference")
    save_plot(fig, DEST, "ranking_improvements")

    usable = cases[(cases.protocol == "cross_fitted") & (cases.group == "char_only_correct") & (cases.label == "toxic")]
    if len(usable):
        one = usable.iloc[0]
        fig, axes = plt.subplots(1,2,figsize=(11,4.6))
        for ax, key in zip(axes, MODEL_KEYS[:2], strict=True):
            data = values[(values.case == one.case) & (values.model == key)].sort_values("signed_contribution")
            ax.barh([ascii(v) for v in data.feature], data.signed_contribution)
            ax.set(title=key, xlabel="Contribution to logit")
        fig.suptitle("One seeded validation case • toxic • top signed features • local only")
        save_plot(fig, DEST, "local_contributions_example")


def main():
    start = perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)
    _, val, folds = data()
    y = target_matrix(val)
    models = {key: historical(key, val)[:2] for key in MODEL_KEYS[:2]}
    p = {key: validate_predictions(BASE[key][0] / "validation_predictions.csv", val) for key in MODEL_KEYS}
    x = {key: load_sparse(CACHE / key / "validation") for key in MODEL_KEYS[:2]}
    predictions, cutoffs = load_decisions(val, folds, p)
    props = property_table(val, models, x)
    sample, label, raw, matched, compare = groups_and_props(y, p, predictions, props)
    cases, contrib, allocation = local_cases(val, y, p, predictions, cutoffs, models, x, props)
    ranks = ranking(y,p)
    tables = {"sample_level_complementarity": sample, "label_level_complementarity": label,
              "error_group_property_comparison": raw, "stratified_group_comparison": matched,
              "representative_cases": cases, "local_feature_contributions": contrib,
              "case_sampling_support": allocation, "ranking_analysis": ranks}
    for protocol, name in (("fixed","fixed_threshold_comparison"),("cross_fitted","cross_fitted_threshold_comparison")):
        tables[name] = compare[compare.protocol==protocol]
    for name, table in tables.items():
        table.to_csv(DEST / f"{name}.csv", index=False, na_rep="N/A")
    plots(sample, label, matched, ranks, cases, contrib)
    focus = sample[sample.protocol=="cross_fitted"].set_index("group").rows
    support = matched.query("protocol == 'cross_fitted' and scope == 'sample' and granularity == 'standardized' and support_rule == 'any_overlap'").set_index("property")
    desc = "\n".join(f"- {name}: {support.loc[name, 'char_minus_word']:+.4f}" for name in
                    ("token_length", "word_unigram_oov_ratio", "punctuation_ratio", "repeated_character", "phase1_spelling_rule"))
    (DEST / "error_complementarity_summary.md").write_text(
        f"# 錯誤互補\n\n固定 validation n={len(val):,}。OOF exact-match：Char only {focus.char_only_correct:,}，"
        f"Word only {focus.word_only_correct:,}，both wrong {focus.both_wrong:,}。TextCNN 是比較表的次要參照。"
        "OOF 完全沿用 Phase 2 的 fold、cutoff 與原始機率。\n\n"
        "Word unigram OOV 是沒出現在擬合 Word TF-IDF unigram 詞表的 token occurrence 比例，包含被裁掉的 token。"
        "Word / Char coverage 是模型非零特徵數除以該文件 analyzer 發出的 distinct n-grams 數。"
        "標點用 Unicode P／原字元數，重複用相同非空白字元 ≥3，數字用 Unicode decimal；非字母 token 包含撇號等，拼字規則沿用 Phase 1。"
        "兩個 LR 都看全文；>128 以 TextCNN 的截斷界線標註。逐標籤以 label × 正負 × 長度分層，"
        "exact-match 以真實六標籤向量 × 長度分層。共同支持按每層兩組較小樣本數加權，另有兩組皆 ≥5 的敏感度。\n\n"
        f"共同支持標準化後 Char-only 減 Word-only（權重 {int(support.matched_weight_per_side.iloc[0]):,}/組）：\n\n"
        + desc + "\n\n特徵貢獻與 logit 已逐筆核對。病例表及含文字的局部圖僅留本機。"
        "排名百分位以每標籤全體 validation 排序、同分取平均，無需正負配對矩陣。"
        "互補描述表示兩種模型各有錯例，尚無獨立證據證明融合會改善。\n", encoding="utf-8")
    write_json(DEST / "analysis.json",{"seconds":perf_counter()-start,"peak_rss_mib":peak_mib(),"cases":len(cases),
               "max_logit_error":float(cases[["word_lr_abs_reconstruction_error","char_lr_abs_reconstruction_error"]].max().max())})
    print("Complementarity, matching, rank percentiles, local attribution complete.",flush=True)


if __name__ == "__main__":
    main()
