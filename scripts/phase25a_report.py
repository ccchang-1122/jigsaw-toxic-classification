"""Assemble the research report and copy aggregate-only artifacts for Git."""
from collections import Counter
from shutil import copyfile

import pandas as pd

from src.phase25a.common import BUDGET_SECONDS, OUT, STATES, unchanged
from src.phase25a.features import GROUPS
from src.utils import LABELS, ROOT, read_json, write_json

REPORTS=ROOT/"reports/phase2_5a"
A=OUT/"feature_importance"
B=OUT/"error_complementarity"
C=OUT/"feature_ablation"
D=OUT/"feature_capacity"
R=OUT/"robustness"


def text_table(columns,rows):
    return "\n".join(["| "+" | ".join(columns)+" |","| "+" | ".join(["---"]*len(columns))+" |",
                       *("| "+" | ".join(map(str,row))+" |" for row in rows)])


def take(folder,name,index=None):
    frame=pd.read_csv(folder/f"{name}.csv")
    return frame.set_index(index) if index else frame


def write_ledgers():
    source=[read_json(p) for p in sorted(STATES.glob("*/result.json"))]
    manifest=[]
    for row in source:
        manifest.append({"experiment":row["experiment"],"family":row["family"],"status":row["status"],
                         "seed":row["seed"],"removal_seed":row.get("removal_seed"),"split_sha256":row["split_sha256"],
                         "preprocessing":row.get("preprocessing","original text"),
                         "actual_feature_dimension":row["train_features"],"seconds":row["seconds"],
                         "configuration":repr(row.get("configuration")),"lr":repr(row.get("lr")),
                         "alias_of":row.get("alias_of"),"output":row["output"],"failure_reason":None})
    ledger=[read_json(p) for p in sorted((OUT/"compute_ledger").glob("*.json"))]
    for row in ledger:
        if row["status"]!="completed":
            manifest.append({"experiment":row["experiment"],"status":row["status"],"seconds":row["seconds"],
                             "failure_reason":row["reason"],"output":row.get("log")})
    paths=("feature_importance/audit.json","feature_importance/analysis.json","error_complementarity/analysis.json",
           "table_stage.json","robustness/analysis.json")
    stages={name:read_json(OUT/name)["seconds"] for name in paths}
    for name,stage,family,configuration in (
        ("A-AUDIT",paths[0],"audit","Historical fitted Word/Char LR and actual parameters"),
        ("A-IMPORTANCE",paths[1],"importance","Training-only sparse statistics and 12,000 seeded texts for taxonomy"),
        ("B-COMPLEMENTARITY",paths[2],"complementarity","Fixed 0.5 and Phase 2 five-fold OOF score replay"),
        ("ABCD-BOOTSTRAP",paths[4],"robustness","1,000 paired validation resamples and fixed Phase 1 overlap exclusions"),
    ):
        manifest.append({"experiment":name,"family":family,"status":"completed","seed":42,
                         "configuration":configuration,"seconds":stages[stage],"output":f"outputs/phase2_5a/{stage}",
                         "split_sha256":source[0]["split_sha256"]})

    compute=sum(stages.values())+sum(row["seconds"] for row in ledger)
    write_json(OUT/"compute_budget.json",{"budget_seconds":BUDGET_SECONDS,"active_recorded_seconds":compute,
               "within_budget":compute<BUDGET_SECONDS,"model_process_ledger":ledger,"other_stages_seconds":stages,
               "scope":"Sum of isolated child wall times and measured analysis. Phase 1 reused fit time is not included."})
    cols=("experiment","family","status","train_features","parameters_including_intercepts","train_nnz","train_density",
          "train_mean_active","train_csr_bytes","validation_nnz","validation_density","model_bytes","tfidf_fit_seconds",
          "shared_count_fit_seconds","model_specific_tfidf_seconds","lr_fit_seconds","inference_model_seconds",
          "inference_end_to_end_seconds","peak_rss_mib","seconds","converged","cost_scope","alias_of")
    pd.DataFrame([{key:row.get(key) for key in cols} for row in source]).to_csv(OUT/"computational_cost.csv",index=False,na_rep="N/A")
    pd.DataFrame(manifest).to_csv(OUT/"experiment_manifest.csv",index=False,na_rep="N/A")
    return compute, source, ledger


def summary(compute,ledger):
    settings=take(A,"model_settings")
    a=take(A,"per_label_feature_statistics")
    aov=take(A,"coefficient_contribution_overlap")
    sample=take(B,"sample_level_complementarity",["protocol","group"])
    x=take(B,"stratified_group_comparison")
    props=x.query("protocol=='cross_fitted' and scope=='sample' and granularity=='standardized' and support_rule=='any_overlap'").set_index("property")
    raw=take(B,"error_group_property_comparison").query("protocol=='cross_fitted' and scope=='sample'").pivot(
        index="property",columns="group",values="mean")
    ranks=take(B,"ranking_analysis").query("ground_truth==1").set_index("label")
    cinput=take(C,"input_ablation_comparison","experiment")
    cmask=take(C,"feature_masking_comparison","group")
    cref=take(C,"feature_retraining_comparison","group")
    cper=take(C,"per_label_metrics")
    hist=take(D,"feature_budget_comparison")
    control=take(D,"controlled_setting_comparison")
    analyzer=take(D,"char_vs_char_wb_comparison")
    regular=take(D,"regularization_sensitivity")
    boot=take(R,"paired_bootstrap")
    duplicate=take(R,"duplicate_sensitivity")
    audit=read_json(B/"analysis.json")
    local=take(B,"local_oov_feature_overlap").groupby("group")[["local_cases","cases_with_directional_feature_inside_oov"]].sum()
    wins=local.loc["char_only_correct"]
    direct_only=cper[(cper.scope=="full") & cper.experiment.isin(cref.experiment)]
    hardest=direct_only.loc[direct_only.groupby("label").delta_average_precision.idxmin()]
    label_variation=", ".join(f"{r.label} {r.experiment.removeprefix('C-').removesuffix('-REFIT')} ({r.delta_average_precision:+.4f})" for r in hardest.itertuples())
    base=cinput.loc["C-ORIGINAL"]
    overlap=aov[aov.model=="char_lr"].positive_top100_overlap
    joined=hist.pivot(index="budget",columns="analyzer",values=["macro_roc_auc","macro_ap","cross_fitted_macro_f1","train_mean_active"])
    compact_density=joined.loc[5000,"train_mean_active"]
    early_ap=joined.loc[20000,("macro_ap","char")]-joined.loc[5000,("macro_ap","char")]
    late_ap=joined.loc[100000,("macro_ap","char")]-joined.loc[50000,("macro_ap","char")]
    ctrl=control.pivot(index="budget",columns="analyzer",values="macro_ap")
    reg=regular.pivot(index="C",columns="analyzer",values=["macro_ap","macro_roc_auc"])
    char_wb=analyzer.pivot(index="budget",columns="analyzer",values=["macro_ap","macro_roc_auc"])
    budget_pairs=list(joined.index)
    rank_char=joined["macro_ap"]["char"]-joined["macro_ap"]["word"]
    word_full=joined["macro_ap"].loc[100000,"word"]
    within_budgets=[int(n) for n in budget_pairs if joined["macro_ap"].loc[n,"char"]>=word_full]
    lower=cinput.loc["C-LOWERCASE"]
    largest=cinput.drop(index=["C-ORIGINAL","C-CASE-SENSITIVE","C-NORMALIZE-SPACE"]).delta_macro_ap.idxmin()
    strongest=cref.delta_macro_ap.idxmin()
    largest_stat=cinput.loc[largest, "delta_macro_ap"]
    input_note=("五個實際重訓的輸入變更均未降低此 validation 的 Macro AP。" if largest_stat>=0 else "")
    input_note+=f"最小差為 {largest} 的 {largest_stat:+.4f}。"

    consistency=cref.delta_macro_ap < cref.random_macro_ap_delta_min
    rng_groups=", ".join(consistency[consistency].index) or "無"
    quiet=duplicate[(duplicate.experiment.isin(["word_lr","C-ORIGINAL"]))].pivot(index="scope",columns="experiment",values="macro_ap")
    ci=boot[(boot.left=="C-ORIGINAL") & (boot.right=="word_lr")].set_index("metric")
    rare_char=ranks.ap_delta.idxmax()
    n_words=int(settings.loc[settings.model=="word_lr","train_nnz"].iloc[0])
    n_char=int(settings.loc[settings.model=="char_lr","train_nnz"].iloc[0])
    reg_diff=reg["macro_ap"]["char"]-reg["macro_ap"]["word"]
    analyzer_diff=char_wb["macro_ap"]["char"]-char_wb["macro_ap"]["char_wb"]
    wb_data=analyzer.set_index(["budget","analyzer"])
    wb_scope=f"20k 的 char_wb AP 為 {wb_data.loc[(20000,'char_wb'),'macro_ap']:.4f}，100k 為 {wb_data.loc[(100000,'char_wb'),'macro_ap']:.4f}。"
    if analyzer_diff.loc[20000]<0 and abs(analyzer_diff.loc[100000])<.005:
        wb_scope+="在 20k 較好、100k 接近，因此這些對照沒有顯示跨詞 n-gram 是維持 Char 表現的必要條件。"
    all_ap_winners=", ".join(str(n) for n in rank_char[rank_char>0].index) or "無"
    table_a=text_table(["標籤","詞界","詞內","跨詞","Top 正係數與實際貢獻重疊"],
        [(label,*[f"{a.set_index(['label','category']).loc[(label,cat),'estimated_share_of_top100_abs_contribution']:.1%}"
                   for cat in ("word_boundary","within_word","cross_word")],
          int(aov[(aov.model=="char_lr") & (aov.label==label)].positive_top100_overlap.iloc[0])) for label in LABELS])
    table_b=text_table(["樣本屬性","Char-only 減 Word-only，原始","分層後差值"],
        [(name,f"{raw.loc[key,'char_only_correct']-raw.loc[key,'word_only_correct']:+.4f}",f"{props.loc[key,'char_minus_word']:+.4f}")
         for name,key in (("Token 數","token_length"),("Word unigram OOV 比率","word_unigram_oov_ratio"),
                          ("標點比率","punctuation_ratio"),("重複字元比例","repeated_character"),
                          ("拼字規則命中比例","phase1_spelling_rule"))])
    table_c=text_table(["移除欄位","數量","遮罩 ΔAP","重訓 ΔAP","隨機重訓 ΔAP 三 seed 範圍"],
        [(key,f"{int(cref.loc[key,'removed_columns']):,}",f"{cmask.loc[key,'delta_macro_ap']:+.4f}",
          f"{cref.loc[key,'delta_macro_ap']:+.4f}",f"[{cref.loc[key,'random_macro_ap_delta_min']:+.4f}, {cref.loc[key,'random_macro_ap_delta_max']:+.4f}]")
         for key in GROUPS])
    table_d=text_table(["維度","Word AUC","Char AUC","Word AP","Char AP","Char − Word AP"],
        [(f"{int(n):,}",*[f"{joined.loc[n,(metric,kind)]:.4f}" for metric in ("macro_roc_auc","macro_ap") for kind in ("word","char")],
          f"{rank_char.loc[n]:+.4f}") for n in budget_pairs])
    table_ci=text_table(["配對差（左減右）","指標","點估計","95% 區間"],
        [(f"{r.left} − {r.right}", r.metric, f"{r.point_delta:+.4f}",f"[{r.ci95_low:+.4f}, {r.ci95_high:+.4f}]")
         for r in boot[boot.metric.isin(("macro_ap","cross_fitted_macro_f1"))].itertuples()])
    notes=Counter(row["status"] for row in ledger)
    return f"""# Jigsaw Phase 2.5A 字元特徵研究

**Char LR 的優勢在等維下仍可觀察到。詞界是六個標籤的高貢獻特徵中最常見的類型；字元群組的額外價值則要看重訓、隨機對照與 analyzer 比較。** 所有分數來自固定的 31,915 筆 validation。

## 已驗證事實

沿用 Phase 1 的 127,656 筆 train、31,915 筆 validation、Seed 42、六標籤及 Phase 2 的五折門檻流程。兩個歷史 LR 的所有 validation 機率已重現。兩者皆保留大小寫、使用 100,000 維、L2、C=1、liblinear，且各有 600,006 個參數含截距。Word tokenizer 保留標點和詞內撇號，其他符號可為獨立 token。Char 使用 `analyzer="char"`、3–5 字元。訓練矩陣非零值為 {n_words:,} 與 {n_char:,}，相差 **{n_char/n_words:.2f} 倍**。Phase 1 和 Phase 2 工件雜湊前後一致，官方 test 持續封存。[原模型設定](feature_importance/model_settings.csv)

## RQ1 字元特徵的用途

{table_a}

類別使用訓練樣本中的實際出現位置。有些 n-gram 在不同文本中是完整詞、詞內片段或詞界，依位置計算。重疊類別比例可超過 100%，上述為每標籤前 100 名實際貢獻的抽樣估計。Char 正係數前 100 與平均絕對貢獻前 100 的交集只有 {int(overlap.min())}–{int(overlap.max())} 個。權重與訓練文件出現頻率都會影響實際貢獻。六標籤的主類別一致，但詞內、跨詞和其他類型的比例不同。沒有動詞、形態或人工拼字標註，所以不能把 threat 的權重解讀為已驗證的動詞模式。[類別貢獻](feature_importance/per_label_feature_statistics.csv)

## RQ2 Char LR 多答對了哪些案例

OOF 六標籤全對時，Char-only **{int(sample.loc[("cross_fitted","char_only_correct"),"rows"])}**、Word-only **{int(sample.loc[("cross_fitted","word_only_correct"),"rows"])}**、兩個皆錯 **{int(sample.loc[("cross_fitted","both_wrong"),"rows"])}**。固定 0.5 的 Char-only、Word-only 分別為 {int(sample.loc[("fixed","char_only_correct"),"rows"])}、{int(sample.loc[("fixed","word_only_correct"),"rows"])}。

{table_b}

分層控制真實標籤組合或逐標籤正負狀態、原始長度及 >128 指標，兩個 LR 都看全文。表列樣本層級共同支持權重 {int(props.matched_weight_per_side.iloc[0])}／組。分箱後仍有長度差，因此長度殘餘混雜存在。OOV 是 Word TF-IDF 擬合後 unigram 詞表的 token occurrence 比率，含裁掉的詞；不是 TextCNN 的 OOV。Phase 1 拼字規則命中很少，不能解釋整體優勢。Char 相對 Word AP 提升最大的是 {rare_char}（{ranks.loc[rare_char,'ap_delta']:+.4f}）；threat AP 為 {ranks.loc['threat','ap_delta']:+.4f}。所有 {audit['cases']} 筆抽樣案例的最大 logit 重構誤差為 {audit['max_logit_error']:.2e}。在 OOF 逐標籤抽樣 Char-only 的 {int(wins.local_cases)} 筆案例中，有 {int(wins.cases_with_directional_feature_inside_oov)} 筆至少一個方向一致的高貢獻 char 特徵出現在 Word unigram 詞表外 token 內，這顯示表示可用性，不能視為這個特徵導致答對。互補具有開發價值，但目前沒有測量融合增益。[錯誤分組](error_complementarity/sample_level_complementarity.csv) · [排序結果](error_complementarity/ranking_analysis.csv)

## RQ3 移除字元資訊

{input_note}真正轉小寫的對照從 {base.macro_ap:.4f} 到 **{lower.macro_ap:.4f}**，OOF Macro F1 從 {base.cross_fitted_macro_f1:.4f} 到 **{lower.cross_fitted_macro_f1:.4f}**。原本就區分大小寫，C-CASE-SENSITIVE 重用歷史結果；歷史 char 已塌縮多重空白，C-NORMALIZE-SPACE 的有效改變為 0，故亦重用。空白欄位移除是另一個消融，與輸入空白塌縮不同。

{table_c}

重訓最大 AP 降幅為 {strongest}（{cref.loc[strongest,'delta_macro_ap']:+.4f}）。重訓下降超出同欄位數隨機對照的群組：{rng_groups}。遮罩對照保留原權重與 TF-IDF 值，重訓允許其他欄位補償，兩者皆未重新 L2 normalize。輸入消融會同時改變多種 n-gram，也可能改變留言語意。條件表對相同 affected 和 unaffected rows 重算原始參照，逐標籤 AP、ROC-AUC、precision、recall 和 F1 都有保留。各標籤在四個重訓消融中最大的 AP 下降（若有）為 {label_variation}。[重訓結果](feature_ablation/feature_retraining_comparison.csv) · [原始輸入對照](feature_ablation/input_ablation_comparison.csv) · [隨機對照](feature_ablation/random_removal_control.csv)

## RQ4 維度、密度與正則化

{table_d}

歷史設定下 AP 領先的等維預算是 {all_ap_winners}；Char 達到 100,000 維 Word AP 的最小已測預算為 {f"{min(within_budgets):,}" if within_budgets else "無"}。Char AP 在 5k → 20k 的變化為 {early_ap:+.4f}，50k → 100k 為 {late_ap:+.4f}，可比較後段是否趨緩。受控 min_df=3 的 AP 差為 {", ".join(f"{int(n):,}: {v:+.4f}" for n,v in (ctrl.char-ctrl.word).items())}。20k 下 C=0.1、1、10 的 Char 減 Word AP 差為 {", ".join(f"{v:+.4f}" for v in reg_diff)}。char 減 char_wb 的 AP 差為 {", ".join(f"{int(i):,}: {v:+.4f}" for i,v in analyzer_diff.items())}。{wb_scope} char_wb 有自身 padding，這個對照同時改變跨詞與邊界表示。相同維度排除了「欄位更多」作為唯一原因；等維仍不等密度、每筆可見特徵數或資訊容量。5k 時 Char、Word 訓練留言平均分別活躍 {compact_density.char:.1f} 與 {compact_density.word:.1f} 個欄位，Char 的 AP 差為 {rank_char.loc[5000]:+.4f}，單純活躍欄位較多不足以保證優勢。[容量比較](feature_capacity/feature_budget_comparison.csv) · [char 與 char_wb](feature_capacity/char_vs_char_wb_comparison.csv)

## 不確定性與重複敏感度

{table_ci}

每個區間基於 1,000 次配對重抽，以同樣的留言索引同時抽兩模型。已擬合的分數與 OOF 決策固定，沒有重新估計門檻。排除 1,430 筆既有近重疊、排除近重疊與正規化重疊聯集（1,491 筆）的兩種口徑下，Char 減 Word Macro AP 依序為 {quiet.loc['exclude_detected_near','C-ORIGINAL']-quiet.loc['exclude_detected_near','word_lr']:+.4f}、{quiet.loc['exclude_phase1_union','C-ORIGINAL']-quiet.loc['exclude_phase1_union','word_lr']:+.4f}。完整資料的 Char 減 Word Macro AP 為 {ci.loc['macro_ap','point_delta']:+.4f}。可用重抽次數與逐類 AP 區間保留在表中。近似重複可能破壞列獨立性；重複使用 validation、選擇性消融及多重比較也會限制解讀。這些都是開發集結果。[配對區間](robustness/paired_bootstrap.csv) · [重疊敏感度](robustness/duplicate_sensitivity.csv)

## 整體解讀

| 候選解釋 | 支持證據 | 反證或限制與剩餘不確定性 | 強度 | 對未來模型的含意 |
| --- | --- | --- | --- | --- |
| 詞內形態 | 實際位置中觀察到詞內、完整詞及詞界的高貢獻 | 詞界占比最高，沒有拆分詞根、詞綴或做純詞內消融 | Moderate（字元位置），Weak（形態） | 可分別對照保留詞界及純詞內表示 |
| 拼字變形 | 字元模型能表示詞表外字串的一部分 | 規則命中少且共同支持差異不支持主要解釋，未人工標註 | Weak | 需先有可靠標註再做拼字定向設計 |
| 標點 | 原始與分層後的 Char-only 樣本可比較標點比例，也有輸入、遮罩、重訓控制 | 取代符號會改變 n-gram，隨機對照未控制文件頻率 | {"Moderate" if bool(consistency.loc["punctuation"]) else "Weak"} | 保留原標點作可逆對照，依重訓結果決定是否加入專門訊號 |
| 重複字元 | 重複屬性及刪除對照有實測 | 重複也可能是模板或格式，不能由相關性推斷是主要來源 | {"Moderate" if bool(consistency.loc["repeated"]) else "Weak"} | 先用定義一致的重複模式做單變因測試 |
| 未知詞處理 | Char-only 與 Word-only 在 OOV 有量到差異，局部歸因可核對字元貢獻 | 分層後效應有限，未知詞也包含低頻被剪除的詞 | Weak | 比較訓練詞表外資料的獨立子集 |
| 跨詞訊息 | 移除空白欄位造成超過等欄數隨機對照的損失 | 不跨詞的 char_wb 在 20k 較好，在 100k AP 接近；padding 同時改變詞界表示 | Moderate（空白或詞界），Weak（跨詞獨立效應） | 單獨匹配 padding、詞界及跨詞 receptive field |
| 特徵維度 | 多個相同維度、相同參數數量的結果仍有 Char 優勢 | 相同欄數不保證相同資訊，不能把控制外推到更大維度 | Strong（排除唯一原因） | 神經對照至少報告參數和有效特徵數 |
| 特徵密度 | 同維且密度差大，這可能改變能分散到多少相關特徵 | 未做密度匹配，既有控制無法獨立估計密度效果 | Weak（未分離） | 後續以固定密度或每筆活躍特徵數做對照 |
| 正則化 | 三個共享 C 值有獨立結果，且匹配其他基本設定 | 同一 C 的有效正則仍受表示與共線性影響 | Moderate | 共享一組預先定義的 C 掃描，保留全部分數 |
| 大小寫等其他因素 | 單獨改小寫提高這次開發 AP 及 OOF F1 | 新詞表及密度也會改變；單一切分無法保證泛化 | Moderate | 大小寫保留與合併可做預先固定的表示對照 |

Phase 2.5A 有效量測運算 {compute/60:.1f} 分鐘（預算 120 分鐘）。歷史擬合重用不計入新運算。方法性重用與未觸發的延伸組列在 manifest；本次獨立子程序結果計數為 {dict(notes)}。原始留言、詳細歸因、逐筆預測、稀疏矩陣與模型均留在本機。[計算成本](computational_cost.csv)

## 下一階段待辦

1. **Phase 2.5B — Full Exploratory Data Analysis and Label Correlation Analysis**。先完成完整 EDA 與標籤關聯分析。
2. **Phase 2.5C — Data Augmentation for Class Imbalance**。再依 EDA 結果研究資料增強。
"""


PUBLIC=[
    "feature_importance/model_settings.csv","feature_importance/per_label_feature_statistics.csv",
    "feature_importance/coefficient_contribution_overlap.csv","feature_importance/feature_importance_summary.md",
    "feature_importance/figures/category_across_labels.png","feature_importance/figures/category_contribution.png",
    "error_complementarity/sample_level_complementarity.csv","error_complementarity/label_level_complementarity.csv",
    "error_complementarity/ranking_analysis.csv","error_complementarity/local_oov_feature_overlap.csv",
    "error_complementarity/error_complementarity_summary.md",
    "error_complementarity/figures/matched_group_properties.png",
    "feature_ablation/input_ablation_comparison.csv","feature_ablation/feature_retraining_comparison.csv",
    "feature_ablation/random_removal_control.csv","feature_ablation/feature_ablation_summary.md",
    "feature_ablation/normalization_definitions.md","feature_ablation/figures/targeted_vs_random.png",
    "feature_capacity/feature_budget_comparison.csv","feature_capacity/controlled_setting_comparison.csv",
    "feature_capacity/char_vs_char_wb_comparison.csv","feature_capacity/regularization_sensitivity.csv",
    "feature_capacity/feature_capacity_summary.md","feature_capacity/figures/dimension_performance_and_runtime.png",
    "robustness/paired_bootstrap.csv","robustness/duplicate_sensitivity.csv","computational_cost.csv",
    "phase2_5a_summary.md",
]


def main():
    unchanged()
    seconds,runs,ledger=write_ledgers()
    content=summary(seconds,ledger)
    (OUT/"phase2_5a_summary.md").write_text(content,encoding="utf-8")
    for name in PUBLIC:
        target=REPORTS/name
        target.parent.mkdir(parents=True,exist_ok=True)
        copyfile(OUT/name,target)
    print(f"Phase 2.5A complete • {len(runs)} experiment records • {seconds/60:.1f} measured minutes",flush=True)


if __name__=="__main__":
    main()
