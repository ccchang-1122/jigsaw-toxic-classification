# Jigsaw Phase 1 實驗結果

在固定 validation 切分上，**Char TF-IDF + Logistic Regression 的排序最佳**（Macro ROC-AUC 0.9801、Macro AP 0.6295）。**TextCNN 在 0.5 門檻的 F1 最佳**（Macro 0.5530、Micro 0.7090），但排序較差。所有數值以 Seed 42 的同一份 validation 為準。

## 已驗證事實

- [資料驗證](eda/dataset_verification.json)。指定資料集為 Jigsaw Toxic Comment Classification。官方 train 有 159,571 筆，六個標籤均為合法二元值。官方 test 有 153,164 筆，其中 63,978 筆具二元標籤、89,186 筆的六個標籤皆為 -1。兩份 test 檔 ID 完全對齊。原始文字的 train/test exact overlap 為 0。Phase 1 未產生官方 test 預測或指標。
- [固定切分](eda/split_verification.json)。以 exact text SHA-256 group 及每組標籤聯集做多標籤分層，得到 127,656 train 和 31,915 validation，沒有共享 ID 或 exact group。Vocabulary、TF-IDF 和所有參數僅由 train 擬合，模型比較一律使用 0.5 門檻。
- [資料特性](eda/eda_summary.md)。全負例 143,346 筆（89.83%）。例如 threat 只有 478 個正例。全負 baseline 仍有 89.78% subset accuracy 和 96.33% label-wise accuracy，兩種 F1 皆為 0。
- [長度與詞彙](eda/text_length_statistics.csv)。模型 token 長度中位數 44、P90 184、P95 279、P99 706。128 tokens 截斷 16.54% 的官方 train。20,000 詞表下 validation token coverage 為 95.08%，OOV 為 4.92%。各正標籤的截斷率均低於全體，稀有標籤仍有被截斷的案例。

| 標籤 | 官方 train 正例 | 正例比例 | 負例/正例 | Validation 正例 | 128-token 正例截斷 |
| --- | --- | --- | --- | --- | --- |
| toxic | 15,294 | 9.58% | 9.4 | 3059 | 9.76% |
| severe_toxic | 1,595 | 1.00% | 99.0 | 319 | 12.23% |
| obscene | 8,449 | 5.29% | 17.9 | 1690 | 9.08% |
| threat | 478 | 0.30% | 332.8 | 96 | 8.16% |
| insult | 7,877 | 4.94% | 19.3 | 1575 | 8.32% |
| identity_hate | 1,405 | 0.88% | 112.6 | 281 | 10.25% |

## 實驗觀察

| 模型 | Macro ROC-AUC | Micro ROC-AUC | Macro AP | Micro AP | Macro F1 | Micro F1 |
| --- | --- | --- | --- | --- | --- | --- |
| B0 · All negative | 0.5000 | 0.5000 | 0.0367 | 0.0367 | 0.0000 | 0.0000 |
| B1 · Word TF-IDF + LR | 0.9748 | 0.9788 | 0.5934 | 0.7873 | 0.4171 | 0.6356 |
| B2 · Character TF-IDF + LR | 0.9801 | 0.9836 | 0.6295 | 0.8216 | 0.4627 | 0.6815 |
| B3 · Word TF-IDF + MNB | 0.8992 | 0.9420 | 0.3877 | 0.6164 | 0.2923 | 0.5126 |
| V1 · TextCNN | 0.9720 | 0.9800 | 0.5838 | 0.7966 | 0.5530 | 0.7090 |

- **字元特徵**。B2 比 B1 增加 0.0053 Macro ROC-AUC 和 0.0361 Macro AP。B2 的 sparse train 矩陣有 97,948,234 個非零元素，B1 有 12,378,104 個。拼字變形規則僅命中 12 筆，無法單憑這個子集解釋整體提升。完整指標含 Hamming、Subset Accuracy 和 BCE log loss。[模型比較 CSV](baseline_comparison.csv)
- **TextCNN 的主要錯誤**。在 0.5 門檻下比 B2 提高稀有類別 recall，但 FP 增加且三個稀有類別 AP 均較低。以 threat 為例，TextCNN 漏掉 71/96 個正例。B2 與 TextCNN 在留言層級都正確 28,894 筆、都錯 2,105 筆，只有 B2 正確 471 筆，只有 TextCNN 正確 445 筆。逐標籤的錯誤互補另有紀錄。[逐標籤錯誤](error_analysis/per_label_errors.csv) · [互補統計](error_analysis/complementarity_pairs.csv)

| 標籤 | TextCNN recall | TextCNN FN / FP | Char LR recall | TextCNN / Char LR AP |
| --- | --- | --- | --- | --- |
| threat | 26.04% | 71 / 31 | 4.17% | 0.297 / 0.334 |
| severe_toxic | 44.51% | 177 / 166 | 22.57% | 0.426 / 0.463 |
| identity_hate | 25.62% | 209 / 97 | 14.95% | 0.299 / 0.438 |

- **長文字與上下文**。在 65–128 tokens，TextCNN Macro ROC-AUC 為 0.9834。257+ tokens 時降至 0.9577，B2 為 0.9811。該組只有 1,798 筆及 6 個 threat 正例，且全部文字超過 TextCNN 的 128-token 上限。Negation 較無 negation 的 TextCNN Macro AP 為 0.5258 對 0.6137，quotation 較無 quotation 的 Macro ROC-AUC 為 0.9549 對 0.9720。字串規則可能同時量到文字長度、主題和標籤比例差異。[長度分組](error_analysis/length_bins.csv) · [語言規則分組](error_analysis/language_rule_subsets.csv)
- **重複風險**。官方 train exact groups 0 組，正規化重複 235 組（41 組標籤衝突）。MinHash 篩出 60,071 對經 Jaccard 驗證的近似文字，其中 446 對標籤向量不同，20,133 對跨開發切分。Codex 逐對檢視 12 對，11 對為共用結構或模板，1 對主要差在引號而標籤不同。從既有 validation 預測排除 1,491 筆已偵測重疊的敏感度檢查中，B2、B1、V1 的 Macro ROC-AUC 順序不變，分別為 0.9796、0.9740、0.9710。[排除重疊敏感度](error_analysis/validation_duplicate_sensitivity.csv)
- **過擬合**。Macro ROC-AUC 在 epoch 3 最高，validation loss 在 epoch 4 最低（0.05498）。到 epoch 6，train loss 從 0.04355 降到 0.03253，validation loss 升至 0.06581，Macro ROC-AUC 降至 0.9586。沒有符合定義的持續平台期，有過擬合跡象。跨 epoch 的 F1 標準差最大為 severe_toxic，AP 波動最大為 threat。[訓練曲線](error_analysis/textcnn_learning_curves.png) · [逐 epoch 紀錄](textcnn/training_history.csv)

## RTX 5060 Laptop GPU 成本與推論驗收

Smoke test PASS，驗證 6 個 logit、有效梯度與參數更新。192 筆 tiny-set test PASS，BCE 從 0.93993 降至 0.00295，subset accuracy 為 100.00%。這是管線健全性檢查。

| Batch | Train samples/s | 平均 step（ms） | 峰值 allocated / reserved（MiB） | 估計 train epoch（s） | 實測 validation（s） |
| --- | --- | --- | --- | --- | --- |
| 32 | 10,530 | 3.04 | 113.4 / 138.0 | 12.12 | 1.30 |
| 64 | 19,337 | 3.31 | 123.9 / 130.0 | 6.60 | 0.72 |
| 128 | 37,127 | 3.45 | 150.6 / 166.0 | 3.44 | 0.40 |

正式訓練採 BF16、batch 64，保留原始超參數。訓練迴圈含 validation、指標與 checkpoint 寫入，共 41.59 秒，完整資料編碼另花 3.44 秒。實測訓練加驗證每 epoch 為 6.49–7.17 秒。峰值 allocated 123.87 MiB，reserved 130.00 MiB。Best-epoch validation 在預先編碼的資料上耗時 0.665 秒。B1 與 B2 的 validation inference 計時含 TF-IDF transform，分別為 1.86、10.89 秒，與 TextCNN 欄位的前處理範圍不同。[成本 CSV](computational_cost.csv)

獨立 checkpoint CLI 與 validation DataLoader 的 40 筆樣本一致。Token IDs、長度、詞表、標籤映射、權重和 precision 均相同。最大 logit 差 0，最大機率差 0，六標籤門檻決策差異 0。[一致性紀錄](textcnn/inference_consistency.json)

## 假設

較長文字上的排序差距可能部分來自截斷。這組實驗同時改變了模型與可見文字範圍，且長度分組的標籤組成不同，因此無法將差距歸因於長距依賴。引用和否定的規則也無法辨識引用者立場或否定範圍。另一個候選假設是共用模板讓部分樣本較容易排序，但已偵測重疊排除後，模型排序仍相同。

## 限制

單一 seed、單一 validation 切分，TextCNN checkpoint 使用同一 validation 選擇，因此所有分數都屬開發結果。近似重複搜尋有長度、bucket 和候選上限，計數是下限；Codex 抽查並非獨立人類標註。官方 test 的重疊查核僅計算原始文字的完全相等。宏平均 ROC-AUC 以六個標籤等權計算，任何標籤缺正例或負例時宏平均不填值。AP 使用 sklearn average precision 定義。效能比較採一次計時，稀有標籤及規則小子集的估計較不穩定。

## 建議的下一步實驗

優先釐清稀有類別的排序與決策門檻問題。以 Char LR 的排序作參照，在另外保留的 calibration 資料上比較固定門檻與每標籤門檻，然後用未參與校準的評估資料檢查 recall、FP 及 macro AP。若主要問題集中在長文，再根據既有分組以同一 TextCNN 比較 128 與 256 tokens，並讓 B2 同時看其截斷版本以拆開輸入範圍的效果。這些都是後續建議，Phase 1 已停止於基準與診斷。
