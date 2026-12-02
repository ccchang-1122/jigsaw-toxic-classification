"""Publish aggregate tables and a research summary from completed Phase 2 artifacts."""
from shutil import copyfile

import numpy as np
import pandas as pd

from scripts.audit_phase2 import assert_prior_unchanged
from src.phase2.common import CHAR_SEQUENCE, CNN_SEQUENCE, LOSSES, OUT, RARE, TRUNCATION
from src.utils import ROOT, read_json, write_json

REPORTS = ROOT / "reports/phase2"


def get(path):
    return pd.read_csv(OUT / path)


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |",
                      *("| " + " | ".join(str(field) for field in row) + " |" for row in rows)])


def format_value(value, decimals=4):
    return "N/A" if pd.isna(value) else f"{value:.{decimals}f}"


def rank_text(frame, subset, names, field):
    rows = frame[(frame.subset == subset) & frame.experiment.isin(names)].sort_values(field, ascending=False)
    return " > ".join(rows.experiment)


def catalog():
    files = sorted((OUT / "runs").glob("*/seed-*/result.json"))
    records = [read_json(path) for path in files]
    if len({r["meta"]["split_sha256"] for r in records}) != 1:
        raise ValueError("Run split hashes differ")
    return records


def save_aggregate(records):
    columns = ("experiment", "kind", "seed", "strategy", "objective", "max_seq_len", "best_epoch", "epochs", "parameters",
               "training_seconds", "inference_model_only_seconds", "inference_end_to_end_seconds", "peak_allocated_mib",
               "peak_reserved_mib", "process_peak_rss_mib", "delta_host_swap_mib", "checkpoint", "source", "run_seconds")
    compare, costs = [], []
    for record in records:
        meta = record["meta"]
        row = {key: meta.get(key) for key in columns}
        compare.append({"analysis": "fixed_threshold", **row, **record["overall"]})
        rss_scope = ("timing replay only" if meta["source"].startswith("Phase 1") else "fit and timing process") if meta["kind"] == "char_lr" else None
        costs.append({**row, "process_peak_rss_scope": rss_scope, "training_rows": meta["training_rows"], "validation_rows": meta["validation_rows"],
                      "inference_repeats": meta["inference_repeats"], "inference_scope": meta["inference_scope"],
                      "training_scope": ("TextCNN fit includes epoch loop, validation and checkpoints; encoding separate."
                                         if meta["kind"] == "textcnn" else "Prefix preparation, sparse TF-IDF fit and classifier fit.")})
    for path, id_col, stage in (("threshold/threshold_comparison.csv", "model", "B_threshold"),
                                ("class_imbalance/threshold_adjusted_comparison.csv", "experiment", "C_threshold")):
        for row in get(path).to_dict(orient="records"):
            compare.append({"analysis": stage, "seed": 42, "experiment": row.pop(id_col), **row})
    pd.DataFrame(compare).to_csv(OUT / "phase2_comparison.csv", index=False, na_rep="N/A")
    pd.DataFrame(costs).to_csv(OUT / "computational_cost.csv", index=False, na_rep="N/A")

    stage_seconds = {path: read_json(OUT / path)["seconds"] for path in (
        "audit/phase1_audit.json", "audit/cpu_replay.json", "threshold/protocol.json",
        "class_imbalance/analysis.json", "robustness/analysis.json", "inference/verification.json")}
    run_seconds = sum(r["meta"]["run_seconds"] for r in records)
    total = float(sum(stage_seconds.values()) + run_seconds)
    write_json(OUT / "compute_budget.json", {"budget_seconds": 7200, "tracked_compute_seconds": total,
               "fit_and_timing_runs_seconds": run_seconds, "other_measured_stages": stage_seconds,
               "within_budget": total < 7200, "counting_scope": "Sum of serial measured runs/stages. Reused Phase 1 fit costs, code development, small uninstrumented reporting, and tool overhead are outside this total. Repeated-seed runs count once."})
    return total


def build_summary(total):
    a = get("sequence_length/experiment_comparison.csv").set_index("experiment")
    lengths = get("sequence_length/length_group_metrics.csv").set_index(["experiment", "length_group"])
    overfit = get("sequence_length/overfitting.csv").set_index("experiment")
    b = get("threshold/threshold_comparison.csv").set_index(["model", "strategy"])
    b_label = get("threshold/per_label_metrics.csv").set_index(["model", "strategy", "label"])
    b_stats = get("threshold/probability_statistics.csv").set_index(["model", "label", "actual"])
    b_cal = get("threshold/calibration_metrics.csv").set_index(["model", "label"])
    stable = get("threshold/threshold_stability.csv").set_index(["model", "strategy", "label"])
    c = get("class_imbalance/loss_comparison.csv").set_index("experiment")
    c_label = get("class_imbalance/per_label_metrics.csv").set_index(["experiment", "label"])
    c_oof = get("class_imbalance/threshold_adjusted_comparison.csv").set_index(["experiment", "strategy"])
    c_weights = get("class_imbalance/class_weights.csv").set_index(["experiment", "label"])
    boundary = get("class_imbalance/bce_boundary_diagnostic.csv").set_index(["experiment", "label"])
    repeated = get("repeated_seeds/mean_std.csv").set_index("experiment")
    per_seed = get("repeated_seeds/seed_comparison.csv").set_index(["experiment", "seed"])
    long_seed = get("repeated_seeds/length_mean_std.csv").set_index(["experiment", "length_group"])
    robust = get("robustness/duplicate_sensitivity.csv")
    intervals = get("robustness/paired_bootstrap.csv")
    selected = read_json(OUT / "repeated_seeds/selection.json")
    infer = get("inference/consistency.csv")
    n = int(a.loc["A-CNN-128", "rows"])
    best_len, best_loss = selected["selected_length"], selected["selected_loss"]
    best_len_cap = int(a.loc[best_len, "max_seq_len"])
    best_len_char = f"A-CHAR-{best_len_cap:03}"
    rare_best = c.loc[best_loss]
    original = c.loc["C-BCE"]
    best_rare_ap = str(c.rare_macro_ap.idxmax())
    best_rare_auc = str(c.rare_macro_roc_auc.idxmax())
    best_fixed_f1 = str(c.macro_f1.idxmax())
    best_oof_f1 = str(c_oof.xs("per_label", level="strategy").macro_f1.idxmax())
    worst_common_delta = min((c_label.loc[(best_loss, label), "average_precision"] -
                              c_label.loc[("C-BCE", label), "average_precision"], label)
                             for label in ("toxic", "obscene", "insult"))
    threshold_delta = [(b_label.loc[(model, "per_label", label), "recall"] -
                        b_label.loc[(model, "fixed", label), "recall"], model, label)
                       for model in ("word_lr", "char_lr", "textcnn") for label in RARE]
    strongest = max(threshold_delta)
    calc = lambda left, right: float(left - right)
    orig_long = lengths.loc[("A-CNN-128", "257+"), "macro_roc_auc"]
    new_long = lengths.loc[(best_len, "257+"), "macro_roc_auc"]
    long_gap_full = lengths.loc[("A-CHAR-FULL", "257+"), "macro_roc_auc"] - orig_long
    long_gap_new = lengths.loc[("A-CHAR-FULL", "257+"), "macro_roc_auc"] - new_long
    char128_gap = lengths.loc[("A-CHAR-128", "257+"), "macro_roc_auc"] - orig_long
    matched_long_new = lengths.loc[(best_len_char, "257+"), "macro_roc_auc"] - new_long
    matched_ap_new = lengths.loc[(best_len_char, "257+"), "macro_ap"] - lengths.loc[(best_len, "257+"), "macro_ap"]
    headtail_cost = a.loc["A-HEADTAIL", "training_seconds"]
    ht_gap = a.loc["A-HEADTAIL", "macro_roc_auc"] - a.loc["A-HEAD", "macro_roc_auc"]
    headtail_long_gap = lengths.loc[("A-HEADTAIL", "257+"), "macro_roc_auc"] - lengths.loc[("A-HEAD", "257+"), "macro_roc_auc"]
    gap_fixed = b.loc[("textcnn", "fixed"), "macro_f1"] - b.loc[("char_lr", "fixed"), "macro_f1"]
    gap_oof = b.loc[("textcnn", "per_label"), "macro_f1"] - b.loc[("char_lr", "per_label"), "macro_f1"]
    per_seed_deltas = [per_seed.loc[(best_loss, seed), "rare_macro_ap"] -
                       per_seed.loc[("C-BCE", seed), "rare_macro_ap"] for seed in (42, 123, 2026)]
    baseline_boundary = boundary.loc["C-BCE"].loc[list(RARE), "average_precision"].mean()
    focal_1_boundary = boundary.loc["C-FOCAL-1"].loc[list(RARE), "average_precision"].mean()
    focal_2_boundary = boundary.loc["C-FOCAL-2"].loc[list(RARE), "average_precision"].mean()
    scopes = ("full_validation", "exclude_detected_near", "exclude_phase1_normalized_or_near")
    models_for_robustness = ["A-CHAR-FULL", "A-CNN-128", best_len, best_loss]
    missing = infer.status.ne("PASS").sum()
    score_columns = ("macro_roc_auc", "macro_ap", "macro_f1")
    a_table = table(["實驗", "Macro ROC-AUC", "Macro AP", "Macro F1", "257+ ROC-AUC", "截斷率",
                     "訓練 s", "峰值 allocated MiB"],
                    [(name, *[format_value(a.loc[name, key]) for key in score_columns],
                      format_value(lengths.loc[(name, "257+"), "macro_roc_auc"]),
                      f"{a.loc[name, 'validation_truncation_ratio']:.2%}", format_value(a.loc[name, "training_seconds"], 2),
                      format_value(a.loc[name, "peak_allocated_mib"], 1)) for name in (*CNN_SEQUENCE, *CHAR_SEQUENCE, *TRUNCATION)])
    b_table = table(["模型", "門檻策略", "Macro F1", "Micro F1", "FP", "FN"],
                    [(model, rule, f"{row.macro_f1:.4f}", f"{row.micro_f1:.4f}", int(row.fp), int(row.fn))
                      for (model, rule), row in b.iterrows()])
    rare_threshold = table(["模型", "標籤", "Recall 0.5 → OOF", "Precision 0.5 → OOF", "FP 0.5 → OOF", "OOF FPR", "OOF Threshold 範圍"],
                           [(model, label,
                             f"{b_label.loc[(model, 'fixed', label), 'recall']:.2%} → {b_label.loc[(model, 'per_label', label), 'recall']:.2%}",
                             f"{b_label.loc[(model, 'fixed', label), 'precision']:.2%} → {b_label.loc[(model, 'per_label', label), 'precision']:.2%}",
                             f"{int(b_label.loc[(model, 'fixed', label), 'fp'])} → {int(b_label.loc[(model, 'per_label', label), 'fp'])}",
                             f"{b_label.loc[(model, 'per_label', label), 'fpr']:.2%}",
                             f"{stable.loc[(model, 'per_label', label), 'min']:.4f}–{stable.loc[(model, 'per_label', label), 'max']:.4f}")
                            for model in ("char_lr", "textcnn") for label in RARE])
    c_table = table(["Loss", "Macro ROC-AUC", "Macro AP", "稀有均 AP", "0.5 Macro F1", "OOF Macro F1",
                     "稀有均 Recall", "稀有 FP", "共同 BCE", "Best epoch"],
                    [(name, *[format_value(row[key]) for key in ("macro_roc_auc", "macro_ap", "rare_macro_ap", "macro_f1")],
                      format_value(c_oof.loc[(name, "per_label"), "macro_f1"]), f"{row.rare_mean_recall:.2%}",
                      int(row.rare_total_fp), format_value(row.unweighted_bce_from_logits), int(row.best_epoch))
                     for name, row in c.iterrows()])
    seeds_table = table(["三個 Seed", "Macro ROC-AUC", "Macro AP", "稀有均 AP", "Macro F1"],
                        [(name, *[f"{row[f'{m}_mean']:.4f} ± {row[f'{m}_std']:.4f}"
                                  for m in ("macro_roc_auc", "macro_ap", "rare_macro_ap", "macro_f1")]) for name, row in repeated.iterrows()])
    interval_table = table(["配對差值（A − B）", "指標 / 範圍", "點估計", "95% CI", "有效重抽"],
                           [(f"{row.model_a} − {row.model_b}", f"{row.metric} / {row.scope}", f"{row.difference:+.4f}",
                             f"[{row.ci95_lower:+.4f}, {row.ci95_upper:+.4f}]", int(row.valid_replicates))
                            for row in intervals.itertuples()])
    stable_length_score = repeated.loc[best_len, "macro_roc_auc_mean"] - repeated.loc["C-BCE", "macro_roc_auc_mean"]
    near_top = [rank_text(robust, scope, models_for_robustness, "macro_roc_auc") for scope in scopes]
    best_recalls = c_label.loc[best_loss].loc[list(RARE), "recall"]
    best_recall = np.mean(best_recalls)
    char_threat = b_stats.loc[("char_lr", "threat", 1)]
    char_threat_cal = b_cal.loc[("char_lr", "threat")]

    summary = f"""# Jigsaw Phase 2 受控實驗

**長度控制顯示 {best_len_cap} tokens 在 257+ 組的 AUC 差為 {new_long-orig_long:+.4f}，相同可見範圍仍可觀察到模型間差異。跨 fold 門檻調整改變了 F1 的模型比較。{best_loss} 是 Seed 42 的非原始 loss 中稀有標籤平均 AP 最高者。** 下文分開呈現這三種變化，以及三個 seed 是否支持它們。

## 已驗證事實

Phase 1 報表、模型權重、預測及核心程式的 SHA-256 前後一致。重新計算的 validation 指標與歷史報表一致。Word LR、Char LR 的既有 checkpoint 重放復現所有機率。從頭重訓 A-HEAD 也逐筆重現原有 TextCNN 的機率與第 3 個 best epoch。沿用 127,656 筆 train、{n:,} 筆 validation、六標籤 mapping、20,000 詞表、Seed 42、BF16、effective batch 64、AdamW、LR 0.001 及 Macro ROC-AUC checkpoint 選擇。官方 test 保持封存，所有分數均為開發結果。

## RQ1 可見文字與截斷

{a_table}

- **整體與長文。** Seed 42 下，128 → {best_len_cap} 的整體 ROC-AUC 差 {calc(a.loc[best_len, 'macro_roc_auc'], a.loc['A-CNN-128', 'macro_roc_auc']):+.4f}，Macro AP 差 {calc(a.loc[best_len, 'macro_ap'], a.loc['A-CNN-128', 'macro_ap']):+.4f}。129+ 組的 ROC-AUC 由 {lengths.loc[('A-CNN-128', '129+'), 'macro_roc_auc']:.4f} 變為 {lengths.loc[(best_len, '129+'), 'macro_roc_auc']:.4f}，257+ 組由 {orig_long:.4f} 變為 {new_long:.4f}，共 {int(lengths.loc[(best_len, '257+'), 'rows']):,} 筆，僅 {int(lengths.loc[(best_len, '257+'), 'threat_positives'])} 個 threat 正例。三個 seed 的整體 ROC-AUC 平均差 {stable_length_score:+.4f}。
- **等範圍字元對照。** 257+ 組在 Phase 1 式的全文 Char LR 對 128 CNN 的 AUC 差為 {long_gap_full:+.4f}（Char 減 CNN）。限制 Char LR 只看相同 128 tokens 時，差為 {char128_gap:+.4f}；兩邊都看前 {best_len_cap} tokens 時，差為 {matched_long_new:+.4f}。CNN 放寬上限後，相對全文 Char LR 的差為 {long_gap_new:+.4f}。同為 {best_len_cap} tokens 時，Char LR 在這組的 AP 差仍為 {matched_ap_new:+.4f}（Char 減 CNN）。字元截斷保留原字串 offset，所有 validation 前綴已逐筆確認 token 範圍。
- **保留位置。** Head-tail 以 64+64 個 token 維持總長 128，整體 AUC 相對 head-only {ht_gap:+.4f}，257+ 組 {headtail_long_gap:+.4f}，正式訓練花 {headtail_cost:.2f} 秒。三種策略均重新訓練。Head-tail 接合處可形成原文中沒有的 convolution window，這是此控制的限制。
- **過擬合與成本。** A-CNN-128 的 AUC 從最佳 epoch 至最後下降 {overfit.loc['A-CNN-128', 'auc_drop_after_peak']:.4f}，{best_len} 下降 {overfit.loc[best_len, 'auc_drop_after_peak']:.4f}。同一 validation 上一個 seed 的曲線不足以推斷長度本身提高過擬合風險。128 → {best_len_cap} 的正式訓練時間為 {a.loc['A-CNN-128', 'training_seconds']:.2f} → {a.loc[best_len, 'training_seconds']:.2f} 秒，峰值 allocated {a.loc['A-CNN-128', 'peak_allocated_mib']:.1f} → {a.loc[best_len, 'peak_allocated_mib']:.1f} MiB。全 validation 的 model-only 與 end-to-end 計時分別列出。[長度比較](sequence_length/experiment_comparison.csv) · [分組結果](sequence_length/length_group_metrics.csv) · [曲線圖](sequence_length/figures/sequence_cap_comparison.png)

**解讀。** Seed 42 的結果支持截斷是原本 257+ 組 AUC 差距的重要來源，因為等長比較和延長 CNN 都讓差距縮小或翻轉。等長 AP 與整體排序仍有差距，須分指標解讀。此實驗同時有表示方式差異、稀有標籤樣本少與固定 validation 選模，CNN 的卷積視窗維持 3–5 tokens。放寬上限可讓它找到更多局部線索，這個控制沒有證明需要長距離語意交互。

## RQ2 門檻與排序

{b_table}

TextCNN 減 Char LR 的 Macro F1 差由固定門檻的 {gap_fixed:+.4f} 變為逐標籤 OOF 的 {gap_oof:+.4f}。本次逐標籤門檻下，Char LR 的 Macro 和 Micro F1 都高於 TextCNN。兩者的原始 AUC 和 AP 各自在三種決策策略下完全相同。門檻只改變二元分類，不改分數排序。最明顯的稀有標籤 recall 變化為 {strongest[1]} 的 {strongest[2]}，增加 {strongest[0]*100:.1f} 個百分點。

{rare_threshold}

Char LR 的 threat 正例中有 {char_threat.below_0_5_fraction:.2%} 的分數低於 0.5（中位數 {char_threat['median']:.4f}）。是否校準合理另看 Brier {char_threat_cal.brier:.6f}、只猜 prevalence 的 Brier {char_threat_cal.prevalence_only_brier:.6f}、10-bin ECE {char_threat_cal.ece_10_equal_width:.6f}、BCE 及 reliability diagram。稀有標籤的平均誤差容易受負樣本影響。五個 folds 以多標籤分層固定，從另外四 fold 選閾值，最大化 F1 後近 0.5 優先，再取較高值。沒有可用二類時回退 0.5。Recall 提高伴隨更多誤報。是否值得這個代價要依部署的誤報容忍度判斷。這裡用的是曾參與 TextCNN checkpoint 選擇的 validation，只能解讀為門檻敏感度。[門檻結果](threshold/threshold_comparison.csv) · [各標籤機率統計](threshold/probability_statistics.csv) · [校準圖](threshold/figures/reliability_diagrams.png)

## RQ3 類別不平衡與訓練目標

{c_table}

- **稀有排序與取捨。** 六組的稀有平均 AP 最高為 {best_rare_ap}，稀有平均 ROC-AUC 最高為 {best_rare_auc}。{best_loss} 的稀有平均 AP 相對 BCE 差 {rare_best.rare_macro_ap-original.rare_macro_ap:+.4f}，稀有平均 AUC 差 {rare_best.rare_macro_roc_auc-original.rare_macro_roc_auc:+.4f}。在 0.5 門檻下稀有平均 recall 由 {original.rare_mean_recall:.2%} 變為 {best_recall:.2%}，三類 FP 由 {int(original.rare_total_fp)} 變為 {int(rare_best.rare_total_fp)}。固定門檻整體 Macro F1 最佳為 {best_fixed_f1}，逐標籤 OOF 最佳為 {best_oof_f1}。門檻調整後，{best_loss} 的稀有平均 recall 與 FP 為 {c_oof.loc[(best_loss, "per_label"), "rare_mean_recall"]:.2%}、{int(c_oof.loc[(best_loss, "per_label"), "rare_total_fp"])}，原始 BCE 為 {c_oof.loc[("C-BCE", "per_label"), "rare_mean_recall"]:.2%}、{int(c_oof.loc[("C-BCE", "per_label"), "rare_total_fp"])}。固定門檻的 recall 大幅上升在這項對照下沒有保留。
- **機率與常見類別。** {best_loss} 相對 BCE 的常見類別 AP 最小差為 {worst_common_delta[1]} 的 {worst_common_delta[0]:+.4f}。Weighted BCE 的 threat 權重為 sqrt {c_weights.loc[('C-WBCE-SQRT', 'threat'), 'pos_weight']:.2f}、clip {c_weights.loc[('C-WBCE-CLIP', 'threat'), 'pos_weight']:.2f}、full {c_weights.loc[('C-WBCE-FULL', 'threat'), 'pos_weight']:.2f}，僅由 train 推算。不同目標的 train/val objective 不宜相比；表中的共同 BCE 使用相同未加權 logits BCE。
- **Focal。** 以 BCE 分數在 0.2–0.8 的固定子集作困難案例診斷，三個稀有標籤的平均 AP 分別為 BCE {baseline_boundary:.4f}、Focal-1 {focal_1_boundary:.4f}、Focal-2 {focal_2_boundary:.4f}。這個條件子集是探索用途，不能代替完整稀有排序結果。Gamma=0 與 BCE 一致，極端 logits 的 loss 和梯度均有限。[Loss 比較](class_imbalance/loss_comparison.csv) · [逐標籤結果](class_imbalance/per_label_metrics.csv) · [調門檻後比較](class_imbalance/threshold_adjusted_comparison.csv)

### 固定切分下的三組 seed

{seeds_table}

Seed 42 先探索，選擇「長度 >128 的 Macro ROC-AUC 最高的長度變體」和「稀有平均 AP 最高的非原始 loss」。續跑 123、2026，固定切分。{best_loss} 對 BCE 的稀有 AP 差依 seed 42、123、2026 為 {', '.join(f'{value:+.4f}' for value in per_seed_deltas)}，其中 {sum(value>0 for value in per_seed_deltas)}/3 組 seed 為正。257+ 組的三 seed Macro ROC-AUC 由 BCE 128 的 {long_seed.loc[("C-BCE", "257+"), "macro_roc_auc_mean"]:.4f} ± {long_seed.loc[("C-BCE", "257+"), "macro_roc_auc_std"]:.4f} 變為 {best_len} 的 {long_seed.loc[(best_len, "257+"), "macro_roc_auc_mean"]:.4f} ± {long_seed.loc[(best_len, "257+"), "macro_roc_auc_std"]:.4f}。SD 只反映訓練隨機性，不反映重新切分。[Seed 明細](repeated_seeds/seed_comparison.csv) · [Mean ± SD](repeated_seeds/mean_std.csv)

## 近似重複、配對不確定性與一致性

Phase 1 偵測的近似重疊有 1,430 筆，與正規化重疊取聯集為 1,491 筆。完整、排除近似、排除聯集後，在主要四個比較組中的 Macro ROC-AUC 排序依序為 `{near_top[0]}`、`{near_top[1]}`、`{near_top[2]}`。這是同一批已訓練模型的敏感度分析，近似搜尋有漏報可能。[重疊敏感度](robustness/duplicate_sensitivity.csv)

{interval_table}

CI 以留言配對重抽固定預測，百分位數法。近似重複可能使留言彼此不獨立，且模型已在同一 validation 選過 checkpoint 與設定。區間不代表獨立測試的顯著性。[配對區間](robustness/paired_bootstrap.csv)

獨立 CLI 共核對 {len(infer)} 組 run，每組 40 筆。失敗 {int(missing)} 組，總門檻決策差異 {int(infer.prediction_mismatches.sum())}，最大 logit 差 {infer.max_abs_logit_delta.max():.5g}，最大機率差 {infer.max_abs_probability_delta.max():.5g}。Phase 2 量測的有效運算共 {total/60:.1f} 分鐘，預算 120 分鐘。計時涵蓋已量測的訓練、預測、審計和部分分析，不含程式開發及少量未獨立計時的彙整。[推論驗證](inference/consistency.csv) · [成本](computational_cost.csv) · [預算口徑](compute_budget.json)

## 架構方向與下一個實驗

| 方向 | 支持證據 | 反證或未解 | 預期成本與下一個實驗 |
| --- | --- | --- | --- |
| SSM 上下文建模 | 128 上限下長文排序較差，增加範圍有可量到的變化 | 等範圍仍混合表示差異、主題和標籤支持數。這些實驗沒有量到遠處語意關係 | 涉及序列建模和額外效能驗收，成本高於固定 CNN 對照，未實測。先在匹配長度內以人類標註位置或局部上下文規則定位錯誤 |
| Char-aware NN | 同範圍字元基準的實測差值可見上表，字元 n-gram 在 Phase 1 的整體排序也較好 | 拼字變形規則原本樣本極少，字元基準的優勢不能全歸於拼字 | 需新 token/embedding，成本未實測。若需求明確，先做相同可見範圍的簡單字元卷積控制 |
| 類別不平衡 | 不改架構即可改變稀有 recall、FP 和部分排序 | 共同 BCE、三 seed 及 OOF 結果顯示取捨，同一 validation 有選擇偏差 | 已實測 loss 訓練成本如表。先用獨立 calibration 固定每類門檻與 FP 代價，再確認是否仍需要改 loss |
| 標籤關聯 | Phase 1 共現矩陣證明有標籤共同出現 | Phase 2 沒控制 label dependency，不能證明有可用的額外訊號 | 小型 head 的預期成本低，未實測。先以條件錯誤表找有沒有可驗證的共錯或漏判模式 |
| 局部與全域特徵融合 | 字元 LR 和 CNN 的排序、決策各有不同表現 | 保留頭尾的位置對照和門檻變化已能解釋部分差距，沒有測到融合增益 | 兩條處理路徑增加成本，未實測。先在固定分組與門檻下確認特徵能否獨立補足錯例 |
| 正則化 | 多個 CNN 訓練後期 AUC 或共同 validation BCE 惡化 | 單 seed 曲線無法拆分正則化、長度和 checkpoint 選擇；早停已限制部署風險 | 低成本單變因重訓，實際成本待量。先固定 128 或所選長度，逐 seed 對比單一 weight decay 設定 |

最直接的後續決策是先確認 **獨立校準下的稀有類別 Precision–Recall 取捨**，再按同範圍和具體錯誤案例檢驗字元訊號或上下文假設。本階段只保留控制實驗、診斷及建議。
"""
    return summary


def save_public_summary(summary):
    (OUT / "phase2_summary.md").write_text(summary, encoding="utf-8")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "phase2_summary.md").write_text(summary, encoding="utf-8")
    files = [
        "phase2_comparison.csv", "computational_cost.csv", "compute_budget.json",
        "sequence_length/experiment_comparison.csv", "sequence_length/length_group_metrics.csv",
        "sequence_length/truncation_comparison.csv", "sequence_length/overfitting.csv",
        "sequence_length/figures/sequence_cap_comparison.png",
        "sequence_length/figures/original_length_groups.png",
        "threshold/threshold_comparison.csv", "threshold/probability_statistics.csv", "threshold/threshold_stability.csv",
        "threshold/figures/reliability_diagrams.png", "threshold/figures/fixed_vs_cross_fitted.png",
        "class_imbalance/loss_comparison.csv", "class_imbalance/per_label_metrics.csv",
        "class_imbalance/threshold_adjusted_comparison.csv", "class_imbalance/figures/learning_curves.png",
        "robustness/duplicate_sensitivity.csv", "robustness/paired_bootstrap.csv",
        "repeated_seeds/seed_comparison.csv", "repeated_seeds/mean_std.csv",
        "repeated_seeds/length_mean_std.csv", "inference/consistency.csv",
    ]
    for relative in files:
        target = REPORTS / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(OUT / relative, target)


def main():
    assert_prior_unchanged()
    verification = read_json(OUT / "inference/verification.json")
    if verification["status"] != "PASS":
        raise RuntimeError("Inference verification must pass before reporting")
    records = catalog()
    timing = save_aggregate(records)
    save_public_summary(build_summary(timing))
    print(f"Phase 2 report and aggregate artifacts written. Measured compute={timing/60:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
