"""Assemble Phase 1 deliverables from completed validation measurements."""
from hashlib import sha256

import pandas as pd

from src.utils import OUTPUTS, ROOT, read_json

MODELS = (
    ("B0_all_negative", "B0 · All negative", OUTPUTS / "baselines/B0_all_negative"),
    ("B1_word_lr", "B1 · Word TF-IDF + LR", OUTPUTS / "baselines/B1_word_lr"),
    ("B2_char_lr", "B2 · Character TF-IDF + LR", OUTPUTS / "baselines/B2_char_lr"),
    ("B3_word_nb", "B3 · Word TF-IDF + MNB", OUTPUTS / "baselines/B3_word_nb"),
    ("V1_textcnn", "V1 · TextCNN", OUTPUTS / "textcnn"),
)
METRIC_MAP = {
    "Macro_ROC_AUC": "macro_roc_auc", "Micro_ROC_AUC": "micro_roc_auc",
    "Macro_AP": "macro_ap", "Micro_AP": "micro_ap", "Macro_F1": "macro_f1", "Micro_F1": "micro_f1",
    "Hamming_Loss": "hamming_loss", "Subset_Accuracy": "subset_accuracy",
    "Label_Wise_Accuracy": "label_wise_accuracy", "BCE_Log_Loss": "bce_log_loss",
}


def pct(value):
    return f"{value:.2%}"


def markdown_table(columns, rows):
    return "\n".join(["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def build_comparisons():
    metrics, costs, comparison, compute = {}, {}, [], []
    for key, name, path in MODELS:
        metric = metrics[key] = read_json(path / "metrics.json")["overall"]
        cost = costs[key] = read_json(path / "cost.json")
        comparison.append({"Model": name, **{label: metric[field] for label, field in METRIC_MAP.items()},
                           "Training_Time": cost["training_seconds"], "Inference_Time": cost["inference_seconds"],
                           "Peak_VRAM": cost["peak_vram_mib"], "Total_Parameters": cost["total_parameters"],
                           "Trainable_Parameters": cost["trainable_parameters"]})
        compute.append({"stage": "formal_validation_experiment", "model": name,
                        "device": "CUDA" if key == "V1_textcnn" else "CPU", **cost})
    benchmark = pd.read_csv(OUTPUTS / "textcnn/gpu_benchmark.csv")
    compute.extend({"stage": "gpu_benchmark", "model": "V1 · TextCNN", "device": "CUDA", **row}
                   for row in benchmark.to_dict(orient="records"))
    pd.DataFrame(comparison).to_csv(OUTPUTS / "baseline_comparison.csv", index=False, na_rep="N/A")
    pd.DataFrame(compute).to_csv(OUTPUTS / "computational_cost.csv", index=False, na_rep="N/A")
    return metrics, costs, benchmark


def main():
    eda = OUTPUTS / "eda"
    error = OUTPUTS / "error_analysis"
    textcnn = OUTPUTS / "textcnn"
    consistency = read_json(textcnn / "inference_consistency.json")
    if consistency["status"] != "PASS":
        raise ValueError("Inference equivalence must pass before completing Phase 1")
    metrics, costs, benchmark = build_comparisons()
    stats = read_json(eda / "dataset_statistics.json")
    split = read_json(eda / "split_verification.json")
    overfit = read_json(error / "overfitting.json")
    leakage = read_json(error / "validation_duplicate_sensitivity.json")
    sample = pd.read_csv(eda / "near_duplicate_review_sample.csv", dtype={"id_a": str, "id_b": str})
    sample["pair_sha256"] = [sha256(f"{a}:{b}".encode()).hexdigest()
                             for a, b in zip(sample.id_a, sample.id_b, strict=True)]
    annotations = pd.read_csv(ROOT / "docs/phase1_near_duplicate_review.csv")
    review = sample[["id_a", "id_b", "similarity", "same_labels", "pair_sha256"]].merge(
        annotations, on="pair_sha256", how="left", validate="one_to_one")
    review.to_csv(eda / "near_duplicate_review_findings.csv", index=False)
    reviewed_pairs = int(review.finding.notna().sum())
    corpus_rows = stats["official_train_rows"]
    val_rows = split["validation_rows"]
    train_rows = split["train_rows"]
    exact = stats["duplicates"]["exact"]
    norm = stats["duplicates"]["normalized"]
    near = stats["duplicates"]["near_duplicate"]
    verified = stats["verification"]
    test_rows = verified["files"]["test.csv.gz"]["rows"]
    test_labels = verified["files"]["test_labels.csv.gz"]["binary_label_rows"]
    test_no_labels = verified["files"]["test_labels.csv.gz"]["all_minus_one_rows"]
    label_dist = pd.read_csv(eda / "label_distribution.csv").set_index("label")
    val_dist = pd.read_csv(eda / "split_label_distribution.csv").query("split == 'validation'").set_index("label")
    truncate = pd.read_csv(eda / "truncation.csv").query("max_seq_len == 128").set_index("label_positive_subset")
    stats_len = pd.read_csv(eda / "text_length_statistics.csv").set_index("unit").loc["model_tokens"]
    vocab = pd.read_csv(eda / "vocabulary_coverage.csv").query(
        "split == 'validation' and capacity_including_specials == 20000").iloc[0]
    label_errors = pd.read_csv(error / "per_label_errors.csv").set_index(["model", "label"])
    lengths = pd.read_csv(error / "length_bins.csv").set_index(["model", "length_bin"])
    rules = pd.read_csv(error / "language_rule_subsets.csv").set_index(["model", "rule", "present"])
    sensitivity = pd.read_csv(error / "validation_duplicate_sensitivity.csv").set_index(["model", "subset"])
    overlapping = pd.read_csv(error / "complementarity_pairs.csv").query(
        "scope == 'sample_exact_match' and model_a == 'B2_char_lr' and model_b == 'V1_textcnn'").iloc[0]
    instability = pd.read_csv(error / "per_label_epoch_variability.csv")
    train_history = pd.read_csv(textcnn / "training_history.csv")
    best = int(overfit["best_auc_epoch"])
    model_metrics = markdown_table(["模型", "Macro ROC-AUC", "Micro ROC-AUC", "Macro AP", "Micro AP", "Macro F1", "Micro F1"],
        [(name, *[f"{metrics[key][metric]:.4f}" for metric in ("macro_roc_auc", "micro_roc_auc", "macro_ap",
                                                              "micro_ap", "macro_f1", "micro_f1")])
         for key, name, _ in MODELS])
    label_table = markdown_table(["標籤", "官方 train 正例", "正例比例", "負例/正例", "Validation 正例", "128-token 正例截斷"],
        [(label, f"{row.positive:,.0f}", pct(row.positive_ratio), f"{row.negative_to_positive:.1f}",
          int(val_dist.loc[label, "positive"]), pct(truncate.loc[label, "truncation_ratio"]))
         for label, row in label_dist.iterrows()])
    rare_table = markdown_table(["標籤", "TextCNN recall", "TextCNN FN / FP", "Char LR recall", "TextCNN / Char LR AP"],
        [(label, pct(label_errors.loc[("V1_textcnn", label), "recall"]),
          f"{label_errors.loc[('V1_textcnn', label), 'fn']} / {label_errors.loc[('V1_textcnn', label), 'fp']}",
          pct(label_errors.loc[("B2_char_lr", label), "recall"]),
          f"{label_errors.loc[('V1_textcnn', label), 'average_precision']:.3f} / "
          f"{label_errors.loc[('B2_char_lr', label), 'average_precision']:.3f}")
         for label in ("threat", "severe_toxic", "identity_hate")])
    bench_table = markdown_table(["Batch", "Train samples/s", "平均 step（ms）", "峰值 allocated / reserved（MiB）",
                                  "估計 train epoch（s）", "實測 validation（s）"],
        [(int(row.batch_size), f"{row.train_samples_per_s:,.0f}", f"{row.avg_step_seconds * 1000:.2f}",
          f"{row.peak_allocated_mib:.1f} / {row.peak_reserved_mib:.1f}", f"{row.estimated_train_epoch_seconds:.2f}",
          f"{row.measured_full_validation_seconds:.2f}") for row in benchmark.itertuples()])
    word, char, cnn = (metrics[key] for key in ("B1_word_lr", "B2_char_lr", "V1_textcnn"))
    preflight = read_json(textcnn / "smoke_test.json")
    tiny = read_json(textcnn / "tiny_overfit.json")
    cnn_cost = costs["V1_textcnn"]
    negated = rules.loc[("V1_textcnn", "negation", True)]
    no_negation = rules.loc[("V1_textcnn", "negation", False)]
    quoted = rules.loc[("V1_textcnn", "quotation", True)]
    no_quote = rules.loc[("V1_textcnn", "quotation", False)]
    long = lengths.loc[("V1_textcnn", "257+")]
    char_long = lengths.loc[("B2_char_lr", "257+")]
    short = lengths.loc[("V1_textcnn", "65-128")]
    spelling = rules.loc[("V1_textcnn", "spelling_variation", True)]
    filt = "exclude_normalized_and_detected_near"
    plateau = ("沒有符合定義的持續平台期" if overfit["stable_auc_plateau_epoch"] is None else
               f"符合定義的平台從第 {overfit['stable_auc_plateau_epoch']} 個 epoch 開始")
    review_counts = review.finding.value_counts()

    report = f"""# Jigsaw Phase 1 實驗結果

在固定 validation 切分上，**Char TF-IDF + Logistic Regression 的排序最佳**（Macro ROC-AUC {char['macro_roc_auc']:.4f}、Macro AP {char['macro_ap']:.4f}）。**TextCNN 在 0.5 門檻的 F1 最佳**（Macro {cnn['macro_f1']:.4f}、Micro {cnn['micro_f1']:.4f}），但排序較差。所有數值以 Seed 42 的同一份 validation 為準。

## 已驗證事實

- [資料驗證](eda/dataset_verification.json)。指定資料集為 Jigsaw Toxic Comment Classification。官方 train 有 {corpus_rows:,} 筆，六個標籤均為合法二元值。官方 test 有 {test_rows:,} 筆，其中 {test_labels:,} 筆具二元標籤、{test_no_labels:,} 筆的六個標籤皆為 -1。兩份 test 檔 ID 完全對齊。原始文字的 train/test exact overlap 為 {verified['cross_official_exact']['distinct_texts']}。Phase 1 未產生官方 test 預測或指標。
- [固定切分](eda/split_verification.json)。以 exact text SHA-256 group 及每組標籤聯集做多標籤分層，得到 {train_rows:,} train 和 {val_rows:,} validation，沒有共享 ID 或 exact group。Vocabulary、TF-IDF 和所有參數僅由 train 擬合，模型比較一律使用 0.5 門檻。
- [資料特性](eda/eda_summary.md)。全負例 {stats['all_negative']:,} 筆（{pct(stats['all_negative'] / corpus_rows)}）。例如 threat 只有 {stats['positive_counts']['threat']} 個正例。全負 baseline 仍有 {pct(metrics['B0_all_negative']['subset_accuracy'])} subset accuracy 和 {pct(metrics['B0_all_negative']['label_wise_accuracy'])} label-wise accuracy，兩種 F1 皆為 0。
- [長度與詞彙](eda/text_length_statistics.csv)。模型 token 長度中位數 {stats_len['median']:.0f}、P90 {stats_len.p90:.0f}、P95 {stats_len.p95:.0f}、P99 {stats_len.p99:.0f}。128 tokens 截斷 {pct(truncate.loc['all', 'truncation_ratio'])} 的官方 train。20,000 詞表下 validation token coverage 為 {pct(vocab.coverage)}，OOV 為 {pct(vocab.oov_rate)}。各正標籤的截斷率均低於全體，稀有標籤仍有被截斷的案例。

{label_table}

## 實驗觀察

{model_metrics}

- **字元特徵**。B2 比 B1 增加 {char['macro_roc_auc'] - word['macro_roc_auc']:.4f} Macro ROC-AUC 和 {char['macro_ap'] - word['macro_ap']:.4f} Macro AP。B2 的 sparse train 矩陣有 {costs['B2_char_lr']['training_nonzero']:,} 個非零元素，B1 有 {costs['B1_word_lr']['training_nonzero']:,} 個。拼字變形規則僅命中 {int(spelling.rows)} 筆，無法單憑這個子集解釋整體提升。完整指標含 Hamming、Subset Accuracy 和 BCE log loss。[模型比較 CSV](baseline_comparison.csv)
- **TextCNN 的主要錯誤**。在 0.5 門檻下比 B2 提高稀有類別 recall，但 FP 增加且三個稀有類別 AP 均較低。以 threat 為例，TextCNN 漏掉 {label_errors.loc[("V1_textcnn", "threat"), "fn"]}/{label_errors.loc[("V1_textcnn", "threat"), "positive_support"]} 個正例。B2 與 TextCNN 在留言層級都正確 {overlapping.both_correct:,} 筆、都錯 {overlapping.both_wrong:,} 筆，只有 B2 正確 {overlapping.only_a_correct:,} 筆，只有 TextCNN 正確 {overlapping.only_b_correct:,} 筆。逐標籤的錯誤互補另有紀錄。[逐標籤錯誤](error_analysis/per_label_errors.csv) · [互補統計](error_analysis/complementarity_pairs.csv)

{rare_table}

- **長文字與上下文**。在 65–128 tokens，TextCNN Macro ROC-AUC 為 {short.macro_roc_auc:.4f}。257+ tokens 時降至 {long.macro_roc_auc:.4f}，B2 為 {char_long.macro_roc_auc:.4f}。該組只有 {int(long.rows):,} 筆及 {int(long.threat_positive)} 個 threat 正例，且全部文字超過 TextCNN 的 128-token 上限。Negation 較無 negation 的 TextCNN Macro AP 為 {negated.macro_ap:.4f} 對 {no_negation.macro_ap:.4f}，quotation 較無 quotation 的 Macro ROC-AUC 為 {quoted.macro_roc_auc:.4f} 對 {no_quote.macro_roc_auc:.4f}。字串規則可能同時量到文字長度、主題和標籤比例差異。[長度分組](error_analysis/length_bins.csv) · [語言規則分組](error_analysis/language_rule_subsets.csv)
- **重複風險**。官方 train exact groups {exact['groups']} 組，正規化重複 {norm['groups']} 組（{norm['conflicting_label_groups']} 組標籤衝突）。MinHash 篩出 {near['verified_pairs']:,} 對經 Jaccard 驗證的近似文字，其中 {near['conflicting_label_pairs']:,} 對標籤向量不同，{split['near_candidate_pairs_cross_split']:,} 對跨開發切分。Codex 逐對檢視 {reviewed_pairs} 對，{int(review_counts.get('shared_template', 0))} 對為共用結構或模板，{int(review_counts.get('wrapper_only_conflicting_labels', 0))} 對主要差在引號而標籤不同。從既有 validation 預測排除 {leakage['union_excluded_rows']:,} 筆已偵測重疊的敏感度檢查中，B2、B1、V1 的 Macro ROC-AUC 順序不變，分別為 {sensitivity.loc[('B2_char_lr', filt), 'macro_roc_auc']:.4f}、{sensitivity.loc[('B1_word_lr', filt), 'macro_roc_auc']:.4f}、{sensitivity.loc[('V1_textcnn', filt), 'macro_roc_auc']:.4f}。[重複抽查](eda/near_duplicate_review_findings.csv) · [排除重疊敏感度](error_analysis/validation_duplicate_sensitivity.csv)
- **過擬合**。Macro ROC-AUC 在 epoch {best} 最高，validation loss 在 epoch {overfit['min_val_loss_epoch']} 最低（{overfit['min_val_loss']:.5f}）。到 epoch {overfit['last_epoch']}，train loss 從 {overfit['train_loss_at_min_val_loss']:.5f} 降到 {overfit['last_train_loss']:.5f}，validation loss 升至 {overfit['last_val_loss']:.5f}，Macro ROC-AUC 降至 {overfit['last_val_auc']:.4f}。{plateau}，有過擬合跡象。跨 epoch 的 F1 標準差最大為 {instability.loc[instability.f1_std.idxmax(), 'label']}，AP 波動最大為 {instability.loc[instability.average_precision_std.idxmax(), 'label']}。[訓練曲線](error_analysis/textcnn_learning_curves.png) · [逐 epoch 紀錄](textcnn/training_history.csv)

## RTX 5060 Laptop GPU 成本與推論驗收

Smoke test {preflight['status']}，驗證 6 個 logit、有效梯度與參數更新。192 筆 tiny-set test {tiny['status']}，BCE 從 {tiny['loss_before']:.5f} 降至 {tiny['loss_after']:.5f}，subset accuracy 為 {pct(tiny['subset_accuracy_after'])}。這是管線健全性檢查。

{bench_table}

正式訓練採 BF16、batch 64，保留原始超參數。訓練迴圈含 validation、指標與 checkpoint 寫入，共 {cnn_cost['training_seconds']:.2f} 秒，完整資料編碼另花 {cnn_cost['data_preparation_seconds']:.2f} 秒。實測訓練加驗證每 epoch 為 {train_history.epoch_seconds.min():.2f}–{train_history.epoch_seconds.max():.2f} 秒。峰值 allocated {cnn_cost['peak_vram_mib']:.2f} MiB，reserved {cnn_cost['peak_reserved_mib']:.2f} MiB。Best-epoch validation 在預先編碼的資料上耗時 {cnn_cost['inference_seconds']:.3f} 秒。B1 與 B2 的 validation inference 計時含 TF-IDF transform，分別為 {costs['B1_word_lr']['inference_seconds']:.2f}、{costs['B2_char_lr']['inference_seconds']:.2f} 秒，與 TextCNN 欄位的前處理範圍不同。[成本 CSV](computational_cost.csv)

獨立 checkpoint CLI 與 validation DataLoader 的 {consistency['samples']} 筆樣本一致。Token IDs、長度、詞表、標籤映射、權重和 precision 均相同。最大 logit 差 {consistency['max_abs_logit_delta']:.6g}，最大機率差 {consistency['max_abs_probability_delta']:.6g}，六標籤門檻決策差異 {consistency['prediction_disagreements']}。[一致性紀錄](textcnn/inference_consistency.json)

## 假設

較長文字上的排序差距可能部分來自截斷。這組實驗同時改變了模型與可見文字範圍，且長度分組的標籤組成不同，因此無法將差距歸因於長距依賴。引用和否定的規則也無法辨識引用者立場或否定範圍。另一個候選假設是共用模板讓部分樣本較容易排序，但已偵測重疊排除後，模型排序仍相同。

## 限制

單一 seed、單一 validation 切分，TextCNN checkpoint 使用同一 validation 選擇，因此所有分數都屬開發結果。近似重複搜尋有長度、bucket 和候選上限，計數是下限；Codex 抽查並非獨立人類標註。官方 test 的重疊查核僅計算原始文字的完全相等。宏平均 ROC-AUC 以六個標籤等權計算，任何標籤缺正例或負例時宏平均不填值。AP 使用 sklearn average precision 定義。效能比較採一次計時，稀有標籤及規則小子集的估計較不穩定。

## 建議的下一步實驗

優先釐清稀有類別的排序與決策門檻問題。以 Char LR 的排序作參照，在另外保留的 calibration 資料上比較固定門檻與每標籤門檻，然後用未參與校準的評估資料檢查 recall、FP 及 macro AP。若主要問題集中在長文，再根據既有分組以同一 TextCNN 比較 128 與 256 tokens，並讓 B2 同時看其截斷版本以拆開輸入範圍的效果。這些都是後續建議，Phase 1 已停止於基準與診斷。
"""
    (OUTPUTS / "phase1_summary.md").write_text(report, encoding="utf-8")
    print("Wrote baseline_comparison.csv, computational_cost.csv and phase1_summary.md", flush=True)


if __name__ == "__main__":
    main()
