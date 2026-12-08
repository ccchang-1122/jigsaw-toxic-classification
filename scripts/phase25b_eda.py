"""Phase 2.5B: reproduce labels and profile official train without touching official test."""
from itertools import combinations
import re
from time import perf_counter
import unicodedata

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.dataset import development_splits, official_train
from src.phase2.common import BASE, OUT as PHASE2
from src.phase25a.features import REPEAT
from src.preprocessing import tokenize
from src.utils import LABELS, OUTPUTS, PROCESSED, RAW, SPLITS, read_json, sha256_file, write_json

OUT = OUTPUTS / "phase2_5b"
LEGACY = OUTPUTS / "eda"
N_LABELS = len(LABELS)
POWERS = 1 << np.arange(N_LABELS)
LENGTH_CAPS = (64, 128, 256, 512)
LENGTH_NAMES = ("0–32", "33–64", "65–128", "129–256", "257–512", "513+")
TARGET_RARE = ("threat", "identity_hate", "severe_toxic")
URL = re.compile(r"(?:https?://|www\.)", re.IGNORECASE)


def csv(name, data):
    pd.DataFrame(data).to_csv(OUT / f"{name}.csv", index=False, na_rep="N/A")


def plot(fig, name):
    path = OUT / "figures"
    path.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def label_name(code):
    return "+".join(label for i, label in enumerate(LABELS) if code & (1 << i)) or "(all negative)"


def safe_ratio(a, b):
    return a / b if b else np.nan


def matrix_for(frame):
    return frame[list(LABELS)].to_numpy(dtype=np.int64)


def masks_for(frame, train, validation):
    overlap = pd.read_csv(PHASE2 / "robustness/validation_overlap_ids.csv", dtype={"id": str})
    if not overlap.id.is_unique or set(overlap.id) != set(validation.id):
        raise ValueError("Historical overlap rows do not match the fixed validation set")
    train_ids, val_ids = set(train.id), set(validation.id)
    if train_ids & val_ids or (train_ids | val_ids) != set(frame.id):
        raise ValueError("Invalid official-train split coverage")
    near = set(overlap.loc[overlap.detected_near_overlap, "id"])
    union = set(overlap.loc[overlap.phase1_union, "id"])
    if (len(near), len(union)) != (1430, 1491) or not near <= union:
        raise ValueError("Unexpected locked Phase 2 overlap counts")
    val_select = frame.id.isin(val_ids).to_numpy()
    return {
        "official_train": np.ones(len(frame), dtype=bool),
        "development_train": frame.id.isin(train_ids).to_numpy(),
        "validation": val_select,
        "validation_exclude_near": val_select & ~frame.id.isin(near).to_numpy(),
        "validation_exclude_phase1_union": val_select & ~frame.id.isin(union).to_numpy(),
    }


def historical_checks(y):
    code = y @ POWERS
    counts = np.bincount(code, minlength=1 << N_LABELS)
    current = {label_name(code): int(n) for code, n in enumerate(counts) if n}
    old_table = pd.read_csv(LEGACY / "label_combinations.csv")
    assert current == dict(zip(old_table.labels, old_table["count"], strict=True))
    old_pairs = pd.read_csv(LEGACY / "label_cooccurrence.csv", index_col=0).loc[list(LABELS), list(LABELS)]
    np.testing.assert_array_equal(y.T @ y, old_pairs.to_numpy())
    return {"observed_label_combinations": len(current), "official_train_legacy_label_combinations_match": True,
            "official_train_legacy_cooccurrence_matrix_match": True}


def labels_overview(y, masks):
    prevalence, cardinality, combinations_table, itemsets = [], [], [], []
    for scope, keep in masks.items():
        part = y[keep]
        n = len(part)
        supports = part.sum(axis=0)
        binary = part @ POWERS
        counts = np.bincount(binary, minlength=1 << N_LABELS)
        nonzero = n-int(counts[0])
        for i, label in enumerate(LABELS):
            pos = int(supports[i])
            prevalence.append({"scope": scope, "label": label, "rows": n, "positives": pos, "negatives": n-pos,
                               "positive_rate": pos/n, "negative_to_positive": safe_ratio(n-pos,pos)})
        for k, count in enumerate(np.bincount(part.sum(axis=1), minlength=N_LABELS+1)):
            cardinality.append({"scope": scope, "positive_labels": k, "count": int(count), "share_all": count/n,
                                "mean_label_cardinality": part.sum(axis=1).mean(),
                                "label_density": part.mean()})
        for code, count in enumerate(counts):
            combinations_table.append({"scope": scope, "combination_code": code, "labels": label_name(code),
                "label_count": code.bit_count(), "count": int(count), "share_all": count/n,
                "share_among_any_positive": safe_ratio(count, nonzero) if code else np.nan,
                "observed": bool(count), "low_support_lt20": 0 < count < 20})
            if code:
                size = code.bit_count()
                if size < 2:
                    continue
                hit = counts[(np.arange(len(counts)) & code) == code].sum()
                included = (code & POWERS) != 0
                expected = n * np.prod(supports[included]/n)
                itemsets.append({"scope": scope, "labels": label_name(code), "label_count": size,
                    "inclusive_support": int(hit), "exclusive_support": int(count),
                    "expected_inclusive_support_independence": expected, "lift": safe_ratio(hit, expected),
                    "low_support_lt20": hit < 20})
    names = ("label_prevalence","label_cardinality","label_combination_distribution","inclusive_label_itemsets")
    tables = [pd.DataFrame(items) for items in (prevalence,cardinality,combinations_table,itemsets)]
    for name, table in zip(names,tables,strict=True):
        csv(name, table)
    return tables


def label_pair_table(y, masks, filename="label_pair_associations"):
    rows = []
    for scope, keep in masks.items():
        part = y[keep]
        n = len(part)
        co = part.T @ part
        margins = np.diag(co)
        for i,j in combinations(range(N_LABELS),2):
            both = int(co[i,j])
            pos_a, pos_b = int(margins[i]),int(margins[j])
            a, b, neither = pos_a-both,pos_b-both,n-pos_a-pos_b+both
            expected = pos_a*pos_b/n
            denominator = np.sqrt(float(pos_a)*pos_b*(n-pos_a)*(n-pos_b))
            cells = np.array([both,a,b,neither],dtype=float)
            corrected = not cells.all()
            if corrected:
                cells += .5
            rows.append({"scope": scope, "label_a":LABELS[i], "label_b":LABELS[j],"rows":n,
                "both_positive":both, "a_only":a, "b_only":b,"both_negative":neither,
                "positive_a":pos_a,"positive_b":pos_b, "joint_rate":both/n,
                "expected_both_if_independent":expected, "p_b_given_a":safe_ratio(both,pos_a),
                "p_a_given_b":safe_ratio(both,pos_b), "p_b_given_not_a":safe_ratio(b,n-pos_a),
                "p_a_given_not_b":safe_ratio(a,n-pos_b),"jaccard":safe_ratio(both,both+a+b),
                "phi": safe_ratio(n*both-pos_a*pos_b,denominator),"lift":safe_ratio(both,expected),
                "odds_ratio": cells[0]*cells[3]/(cells[1]*cells[2]),
                "odds_ratio_zero_cell_corrected":corrected, "low_joint_support_lt20":both<20})
    result = pd.DataFrame(rows)
    csv(filename,result)
    return result


def robustness(prevalence, combination_table, pairs):
    difference_tables = {
        "overlap_sensitivity_label_prevalence":(prevalence,["label"],["positive_rate"]),
        "overlap_sensitivity_label_combinations":(combination_table,["combination_code","labels"],["share_all"]),
        "overlap_sensitivity_pair_associations":(pairs,["label_a","label_b"],["phi","lift","p_a_given_b","p_b_given_a"]),
        "train_validation_prevalence_shift":(prevalence,["label"],["positive_rate"]),
    }
    results = {}
    for name,(source,keys,fields) in difference_tables.items():
        train_shift = name.startswith("train")
        left = "development_train" if train_shift else "validation"
        base = source[source.scope==left].set_index(keys)
        options = ("validation",) if train_shift else ("validation_exclude_near","validation_exclude_phase1_union")
        updates = []
        for target in options:
            tested = source[source.scope==target].set_index(keys)
            deltas = pd.DataFrame({f"delta_{key}":tested[key]-base[key] for key in fields})
            deltas["reference_scope"] = left
            deltas["comparison_scope"] = target
            updates.append(deltas.reset_index())
        frame = pd.concat(updates,ignore_index=True)
        csv(name,frame)
        results[name] = frame
    return results


def feature_matrix(frame):
    vocab = set(read_json(PROCESSED / "vocabulary.json")["tokens"][2:])
    word_lr = joblib.load(BASE["word_lr"][1])["vectorizer"]
    word_vocab = word_lr.vocabulary_
    rows = []
    for text in frame.comment_text:
        tokens = tokenize(text)
        chars, nt = len(text),len(tokens)
        letters = sum(c.isalpha() for c in text)
        punctuation = sum(unicodedata.category(c).startswith("P") for c in text)
        rows.append({"characters":chars, "whitespace_words":len(text.split()),"tokens":nt,"blank":not text.strip(),
                     "punctuation_fraction":safe_ratio(punctuation,chars),
                     "uppercase_among_letters":safe_ratio(sum(c.isupper() for c in text),letters),
                     "contains_line_break":"\n" in text or "\r" in text,
                     "contains_digit":any(c.isdecimal() for c in text), "contains_url_pattern": bool(URL.search(text)),
                     "contains_non_ascii":not text.isascii(), "contains_repeated_character": bool(REPEAT.search(text)),
                     "textcnn_vocab_oov_fraction":safe_ratio(sum(token not in vocab for token in tokens),nt),
                     "word_lr_unigram_oov_fraction":safe_ratio(sum(token not in word_vocab for token in tokens),nt)})
    return pd.DataFrame(rows)


def profile(y, masks, features):
    profile_rows, bins, cutoffs = [], [], []
    lengths = features.tokens.to_numpy()
    length_bins = np.searchsorted((32,64,128,256,512), lengths, side="left")
    measure = features.to_numpy(dtype=float)
    y_positive = y.any(axis=1)
    for scope, keep in masks.items():
        masks_for_labels=[("all","all",keep), ("any_label","negative",keep & ~y_positive),("any_label","positive",keep & y_positive)]
        masks_for_labels.extend((label,condition,keep & (y[:,i]==status))
                                for i,label in enumerate(LABELS) for condition,status in (("negative",0),("positive",1)))
        for label, condition, mask in masks_for_labels:
            if not mask.any():
                continue
            n = int(mask.sum())
            part = measure[mask]
            with np.errstate(invalid="ignore"):
                percentiles = np.nanpercentile(part,[10,25,50,75,90,95,99],axis=0)
                means = np.nanmean(part,axis=0)
            for j, metric in enumerate(features):
                profile_rows.append({"scope":scope,"label":label,"status":condition,"feature":metric,"rows":n,
                    "defined_rows":int(np.isfinite(part[:,j]).sum()),"mean":means[j],
                    **{f"p{pct}":percentiles[k,j] for k,pct in enumerate((10,25,50,75,90,95,99))}})
            cutoffs.extend({"scope":scope,"label":label,"status":condition,"max_seq_len":cap,"rows":n,
                        "truncated":int((lengths[mask]>cap).sum()),"truncation_ratio":float((lengths[mask]>cap).mean())}
                        for cap in LENGTH_CAPS)
        for level, label in enumerate(LENGTH_NAMES):
            use = keep & (length_bins==level)
            n=int(use.sum())
            for i, tag in enumerate(LABELS):
                p=int(y[use,i].sum())
                bins.append({"scope":scope,"length_bin":label,"label":tag,"rows":n,"positives":p,
                             "prevalence":safe_ratio(p,n),"low_positive_support_lt20":p<20})
    outputs=[pd.DataFrame(part) for part in (profile_rows,bins,cutoffs)]
    for name,part in zip(("text_feature_profiles","labels_by_original_length","truncation_by_label"),outputs,strict=True):
        csv(name,part)
    return outputs


def combination_coverage(table):
    columns = ["combination_code","labels","label_count","count","share_all"]
    train = table[table.scope=="development_train"][columns]
    val = table[table.scope=="validation"][columns]
    compare = train.merge(val,on=columns[:3],suffixes=("_train","_validation"),validate="one_to_one")
    compare["seen_train"] = compare.count_train.gt(0)
    compare["seen_validation"] = compare.count_validation.gt(0)
    compare["delta_validation_minus_train"] = compare.share_all_validation - compare.share_all_train
    compare["support_band_train"] = pd.cut(compare.count_train,[-1,0,4,19,99,np.inf],
                                           labels=("unseen","1–4","5–19","20–99","100+"))
    csv("combination_split_coverage",compare)
    return compare


def length_adjustment(y, features, pairs):
    bins = np.searchsorted((32,64,128,256,512),features.tokens.to_numpy(),side="left")
    strata = {label:bins==index for index,label in enumerate(LENGTH_NAMES) if (bins==index).any()}
    stratum_table = label_pair_table(y,strata,"label_pairs_by_length")
    adjusted = stratum_table.groupby(["label_a","label_b"],sort=False).expected_both_if_independent.sum()
    baseline = pairs[pairs.scope=="official_train"].set_index(["label_a","label_b"])
    output = baseline[["both_positive","expected_both_if_independent","lift","phi"]].copy()
    output["expected_both_conditional_independence_within_length_bin"] = adjusted
    output["length_standardized_lift"] = output.both_positive / adjusted
    output["length_bins"] = len(strata)
    csv("pair_length_standardized_lift",output.reset_index())


def overview_plots(prevalence, cardinality, exact, pairs, profiles, lengths, cutoffs):
    n=int(prevalence[prevalence.scope=="official_train"].rows.iloc[0])
    off=exact[(exact.scope=="official_train") & (exact.label_count>0)].nlargest(12,"count").iloc[::-1]
    all_negative = int(exact[(exact.scope=="official_train") & (exact.label_count==0)].iloc[0]["count"])
    fig, ax=plt.subplots(figsize=(10,6.6))
    ax.barh(off.labels.str.replace("+"," + ",regex=False),100*off.share_among_any_positive,color="#307a8c")
    for pos,count in enumerate(off["count"]):
        ax.text(100*off.iloc[pos].share_among_any_positive+.3,pos,f"{count:,}",va="center",fontsize=8)
    ax.set(xlabel="Share of comments with at least one label (%)",xlim=(0,42),
           title=f"Top exact positive label combinations • positive n={n-all_negative:,}\n"
                 f"All-negative excluded from this chart: {all_negative:,}/{n:,}")
    plot(fig,"label_combination_distribution")

    fig, axes=plt.subplots(1,2,figsize=(11,4.8))
    select = prevalence[prevalence.scope.isin(["development_train","validation"])]
    select.pivot(index="label",columns="scope",values="positive_rate").reindex(LABELS).mul(100).plot.bar(
        ax=axes[0],rot=27,color=["#307a8c","#cf8a39"])
    axes[0].set(yscale="log",ylabel="Positive prevalence (%) • log scale",xlabel="",title="Frozen development split")
    card=cardinality[cardinality.scope=="official_train"]
    axes[1].bar(card.positive_labels,card["count"],color="#307a8c")
    axes[1].set(yscale="log",ylabel="Comments • log scale",xlabel="Number of positive labels",title=f"Official train • n={n:,}")
    plot(fig,"prevalence_and_label_cardinality")

    part=pairs[pairs.scope=="official_train"]
    correlation=np.eye(N_LABELS)
    conditional=np.eye(N_LABELS)
    for row in part.itertuples():
        a,b=LABELS.index(row.label_a),LABELS.index(row.label_b)
        correlation[a,b]=correlation[b,a]=row.phi
        conditional[a,b]=row.p_b_given_a
        conditional[b,a]=row.p_a_given_b
    fig,axes=plt.subplots(1,2,figsize=(13,5.5))
    for ax,table,title in zip(axes,(correlation,conditional),("Phi / Pearson","P(column positive | row positive)"),strict=True):
        sns.heatmap(pd.DataFrame(table,index=LABELS,columns=LABELS),ax=ax,annot=True,fmt=".2f",
                    cmap="Blues",vmin=0,vmax=1,cbar=False)
        ax.set_title(title)
    fig.suptitle(f"Label associations • official train n={n:,}")
    plot(fig,"label_correlation_and_conditional")

    fig,axes=plt.subplots(1,2,figsize=(13,5))
    chart=lengths[lengths.scope=="official_train"]
    for label, rows in chart.groupby("label",sort=False):
        series = rows.prevalence.where(rows.prevalence.gt(0))
        axes[0].plot(rows.length_bin,100*series,label=label,marker="o")
    axes[0].set(yscale="log",xlabel="Original token length",ylabel="Positive prevalence (%)",
                title="Original length groups • positive support varies")
    axes[0].legend(fontsize=7)
    chart=cutoffs[(cutoffs.scope=="official_train") & (cutoffs.status=="positive") & cutoffs.label.isin(LABELS)]
    chart.pivot(index="label",columns="max_seq_len",values="truncation_ratio").reindex(LABELS).mul(100).plot.bar(ax=axes[1],rot=24)
    axes[1].set(xlabel="",ylabel="Truncated label-positive comments (%)",title="Truncation by sequence cap")
    fig.suptitle(f"Text length and labels • official train n={n:,}")
    plot(fig,"text_length_and_truncation")

    fig, ax=plt.subplots(figsize=(9.6,5.0))
    wanted=["punctuation_fraction","contains_non_ascii","contains_repeated_character","textcnn_vocab_oov_fraction","word_lr_unigram_oov_fraction"]
    select=profiles[(profiles.scope=="official_train") & (profiles.status=="positive") & profiles.label.isin(LABELS)]
    table=select.pivot(index="label",columns="feature",values="mean").loc[list(LABELS),wanted]*100
    table.columns=["Punctuation\nper character","Non-ASCII\nany","Repeated\ncharacter","TextCNN token\nOOV","Word LR token\nOOV"]
    sns.heatmap(table,annot=True,fmt=".1f",cmap="crest",ax=ax,cbar_kws={"label":"Mean (%)"})
    ax.set(xlabel="",ylabel="",title="Text surface and vocabulary profiles • positive subsets • row-wise means")
    plot(fig,"text_surface_profiles")


def markdown(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |","| " + " | ".join(["---"]*len(headers)) + " |",
                      *("| " + " | ".join(map(str,row)) + " |" for row in rows)])


def report(prevalence, card, exact, itemsets, coverage, pairs, overlap, profiles, cutoffs, audit):
    official=prevalence[prevalence.scope=="official_train"].set_index("label")
    train=prevalence[prevalence.scope=="development_train"].set_index("label")
    val=prevalence[prevalence.scope=="validation"].set_index("label")
    n=audit["rows_by_scope"]["official_train"]
    before=pairs[pairs.scope=="official_train"].sort_values("phi",ascending=False)
    canonical=before.iloc[0]
    both_max=before.sort_values("both_positive",ascending=False).iloc[0]
    exact_top=exact[(exact.scope=="official_train")].nlargest(7,"count")
    neg=int(exact_top[exact_top.label_count==0].iloc[0]["count"])
    uncommon=coverage[(coverage.label_count>0) & (coverage.count_train>=1) & (coverage.count_train<20)]
    uncovered=coverage[~coverage.seen_train & coverage.seen_validation]
    positive_dist=card[(card.scope=="official_train") & (card.positive_labels>=2)]["count"].sum()
    truncated=cutoffs[(cutoffs.scope=="official_train") & (cutoffs.max_seq_len==128)].set_index(["label","status"])
    length_profile=profiles[(profiles.scope=="official_train") & (profiles.feature=="tokens")].set_index(["label","status"])
    all_features=profiles[(profiles.scope=="validation") & (profiles.label=="all")].set_index("feature")
    severe_cond=before[(before.label_a=="toxic") & (before.label_b=="severe_toxic")].iloc[0]
    passes=overlap["overlap_sensitivity_pair_associations"].query("comparison_scope=='validation_exclude_phase1_union'")
    top_change=passes.loc[passes.delta_phi.abs().idxmax()]
    high_lift=before[before.both_positive.ge(20)].sort_values("lift",ascending=False).iloc[0]
    high_order=itemsets[(itemsets.scope=="official_train") & (itemsets.label_count>=3)].nlargest(3,"inclusive_support")
    rare_table=markdown(["標籤","官方 train 正例","dev train 正例","validation 正例","dev train 負／正","正例 token 中位數","長於 128 的正例"],
        [(label,f"{int(official.loc[label,'positives']):,}",f"{int(train.loc[label,'positives']):,}",
          f"{int(val.loc[label,'positives']):,}",f"{train.loc[label,'negative_to_positive']:.1f}",
          f"{length_profile.loc[(label,'positive'),'p50']:.0f}",f"{truncated.loc[(label,'positive'),'truncation_ratio']:.2%}")
         for label in LABELS])
    combo_table=markdown(["完整組合","筆數","占全部","占任一標籤為正"],[(r.labels,f"{r.count:,}",f"{r.share_all:.2%}",
                    "—" if r.label_count==0 else f"{r.share_among_any_positive:.2%}") for r in exact_top.itertuples()])
    pair_table=markdown(["A","B","同時正例","若獨立之期望","P(B｜A)","P(A｜B)","Phi","Lift"],
        [(r.label_a,r.label_b,f"{r.both_positive:,}",f"{r.expected_both_if_independent:.1f}",
          f"{r.p_b_given_a:.2%}",f"{r.p_a_given_b:.2%}",f"{r.phi:.3f}",f"{r.lift:.2f}") for r in before.head(6).itertuples()])
    summary=f"""# Phase 2.5B 完整 EDA 與標籤關聯分析

**六標籤確實經常共同出現，但正例支持差異很大。** 有 **{neg/n:.2%}** 的留言六標籤全負。兩兩關聯以 {canonical.label_a} 和 {canonical.label_b} 的 Phi 最高（{canonical.phi:.3f}）；threat 在固定 training split 僅 **{int(train.loc['threat','positives']):,}** 個正例，在 validation 只有 **{int(val.loc['threat','positives']):,}** 個。

## 資料範圍與重現

本分析讀取 **{n:,} 筆官方 train**，維持 {audit['rows_by_scope']['development_train']:,} 筆 dev train 與 {audit['rows_by_scope']['validation']:,} 筆 validation。資料檔和切分雜湊已核對，Phase 1 的組合與兩兩共現逐格重現。瀏覽資料或計算衍生特徵均限這份官方 train；不含官方 test。所有輸出為彙整統計，不含留言原文或逐筆 ID。

## 組合分布、稀有度與切分

{combo_table}

全 64 種可能向量中觀察到 **{audit['observed_label_combinations']} 種**，包括全負。共有 **{n-neg:,}** 筆帶正標籤，其中 **{positive_dist:,}** 筆至少有兩個正標籤（{positive_dist/(n-neg):.2%}）。固定 dev train 存在 {len(uncommon)} 種有 1–19 筆的正標籤組合；validation 中有 {int(uncovered.count_validation.sum())} 筆屬於 dev train 未觀察到的完整組合。這說明有效樣本數要同時看單標籤和完整組合。

完整組合是剛好等於表中的正標籤集合。包含式支持數允許額外正標籤。三標籤以上的前三個包含式組合為 {", ".join(f"{r.labels}（{r.inclusive_support:,}）" for r in high_order.itertuples())}。 [組合圖](figures/label_combination_distribution.png) · [64 種完整組合](label_combination_distribution.csv) · [兩種支持定義比較](inclusive_label_itemsets.csv) · [切分覆蓋](combination_split_coverage.csv)

{rare_table}

## 標籤關聯

{pair_table}

Phi 是兩個二元變數的 Pearson 關聯；Jaccard 是同時為正除以至少一個為正；Lift 是實際共現除以獨立時的期望共現。共現數最多的是 {both_max.label_a} × {both_max.label_b}（{both_max.both_positive:,}）。在共現至少 20 筆的配對裡，Lift 最高的是 {high_lift.label_a} × {high_lift.label_b}（{high_lift.lift:.2f} 倍，仍需看支持數）。例如 P(toxic｜severe_toxic) = {severe_cond.p_a_given_b:.2%}，但 P(severe_toxic｜toxic) = {severe_cond.p_b_given_a:.2%}，條件方向影響解讀。

另以六個 token 長度分組計算共現。長度標準化 Lift 的分母是每個長度層內、假設兩標籤獨立時的期望共現總和。這只是檢查邊際關聯是否可能由長度組成造成，未控制主題、來源或標註行為。支持很小的 Lift 不能直接與大樣本相比；有零格的 odds ratio 會加 0.5 並明記。 [關聯矩陣圖](figures/label_correlation_and_conditional.png) · [15 組配對完整表](label_pair_associations.csv) · [長度標準化](pair_length_standardized_lift.csv)

## 文字長度、字元與 OOV

全體 token 中位數 **{length_profile.loc[('all','all'),'p50']:.0f}**，P90 **{length_profile.loc[('all','all'),'p90']:.0f}**；以 128 為上限會截斷 **{truncated.loc[('all','all'),'truncation_ratio']:.2%}** 的留言。上表逐類列出正例長度，長段較稀有的正例分組另有支持數警示。原始字串統計包含標點比例、大寫比例、數字、URL 形狀、非 ASCII、換行與連續重複字元。這些都是字面特徵。

Validation 的 TextCNN 詞表 OOV 每文件平均 **{all_features.loc['textcnn_vocab_oov_fraction','mean']:.2%}**；Word LR 已擬合 unigram 詞表外率 **{all_features.loc['word_lr_unigram_oov_fraction','mean']:.2%}**。兩者分母都是同一 tokenizer 提取的原始 token 次數，詞表不同，空文件略過，比率再逐文件平均。Word LR 的 OOV 也包含訓練時被裁除的 token。 [文字長度圖](figures/text_length_and_truncation.png) · [文字特徵表](text_feature_profiles.csv) · [表面特徵圖](figures/text_surface_profiles.png)

## 重疊敏感度與下一步

Validation 排除 Phase 2 所記錄的 1,430 筆近似重疊，以及排除含正規化重疊的 1,491 筆聯集，都另有結果；training split 維持原樣。排除聯集時，15 組中最大的絕對 Phi 變化出現在 {top_change.label_a} × {top_change.label_b}（{top_change.delta_phi:+.4f}）。已知近似匹配可能有漏報，共現數字不代表標籤之間有因果關係，也沒有量測模型是否能從共現訊號改善表現。 [重疊敏感度](overlap_sensitivity_pair_associations.csv)

2.5C 可優先檢查稀有標籤及真實共現組合是否被保留。預先設定 train-only 的增強方案，維持同一 validation，並一起觀察稀有標籤 AP、recall、FP 和組合分布。Phase 2.5B 到此完成。
"""
    (OUT/"phase2_5b_summary.md").write_text(summary,encoding="utf-8")


def main():
    t=perf_counter()
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=read_json(RAW/"manifest.json")
    raw_hash=sha256_file(RAW/"train.csv.gz")
    if raw_hash!=manifest["sha256"]["train.csv.gz"]:
        raise ValueError("Official-train file no longer matches pinned bytes")
    split_hash=sha256_file(SPLITS/"assignments.csv")
    recorded=read_json(LEGACY/"split_verification.json")
    if split_hash!=recorded["assignments_sha256"]:
        raise ValueError("Existing split differs from Phase 1")
    original=official_train()
    train, val=development_splits()
    y=matrix_for(original)
    masks=masks_for(original,train,val)
    audit={"rows_by_scope":{scope:int(mask.sum()) for scope,mask in masks.items()},
           "train_raw_sha256":raw_hash,"split_sha256":split_hash,**historical_checks(y),
           "official_test_read":False,"label_order":list(LABELS),"duplicate_exclusions":"Prior Phase 2 overlap IDs, no resplitting"}
    csv("data_quality",[{"scope":scope,"rows":int(keep.sum()),"unique_ids":original.id[keep].nunique(),
            "exact_text_duplicate_rows_beyond_first":int(original.comment_text[keep].duplicated().sum()),
            "blank_text_rows":int(original.comment_text[keep].str.strip().eq("").sum()),
            "nonbinary_label_rows":int((~original.loc[keep,list(LABELS)].isin((0,1)).all(axis=1)).sum())}
                for scope,keep in masks.items()])
    p,c,a,i=labels_overview(y,masks)
    pairs=label_pair_table(y,masks)
    cover=combination_coverage(a)
    o=robustness(p,a,pairs)
    print("Label combinations and pair associations written. Computing text profiles.",flush=True)
    features=feature_matrix(original)
    d,b,u=profile(y,masks,features)
    length_adjustment(y,features,pairs)
    overview_plots(p,c,a,pairs,d,b,u)
    report(p,c,a,i,cover,pairs,o,d,u,audit)
    audit["elapsed_seconds"]=perf_counter()-t
    write_json(OUT/"verification.json",audit)
    print(f"Phase 2.5B complete in {audit['elapsed_seconds']:.1f}s",flush=True)


if __name__=="__main__":
    main()
