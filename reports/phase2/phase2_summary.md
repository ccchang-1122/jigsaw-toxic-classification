# Jigsaw Phase 2 受控實驗

**長度控制顯示 512 tokens 在 257+ 組的 AUC 差為 +0.0261，相同可見範圍仍可觀察到模型間差異。跨 fold 門檻調整改變了 F1 的模型比較。C-WBCE-SQRT 是 Seed 42 的非原始 loss 中稀有標籤平均 AP 最高者。** 下文分開呈現這三種變化，以及三個 seed 是否支持它們。

## 已驗證事實

Phase 1 報表、模型權重、預測及核心程式的 SHA-256 前後一致。重新計算的 validation 指標與歷史報表一致。Word LR、Char LR 的既有 checkpoint 重放復現所有機率。從頭重訓 A-HEAD 也逐筆重現原有 TextCNN 的機率與第 3 個 best epoch。沿用 127,656 筆 train、31,915 筆 validation、六標籤 mapping、20,000 詞表、Seed 42、BF16、effective batch 64、AdamW、LR 0.001 及 Macro ROC-AUC checkpoint 選擇。官方 test 保持封存，所有分數均為開發結果。

## RQ1 可見文字與截斷

| 實驗 | Macro ROC-AUC | Macro AP | Macro F1 | 257+ ROC-AUC | 截斷率 | 訓練 s | 峰值 allocated MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A-CNN-064 | 0.9674 | 0.5695 | 0.5506 | 0.9435 | 36.22% | 45.07 | 115.4 |
| A-CNN-128 | 0.9720 | 0.5838 | 0.5530 | 0.9577 | 16.56% | 41.59 | 123.9 |
| A-CNN-256 | 0.9724 | 0.5843 | 0.5603 | 0.9706 | 5.63% | 41.16 | 150.7 |
| A-CNN-512 | 0.9746 | 0.5798 | 0.5514 | 0.9838 | 1.71% | 66.56 | 204.6 |
| A-CHAR-064 | 0.9729 | 0.6154 | 0.4456 | 0.9492 | 36.22% | 59.24 | N/A |
| A-CHAR-128 | 0.9777 | 0.6248 | 0.4520 | 0.9551 | 16.56% | 75.89 | N/A |
| A-CHAR-256 | 0.9796 | 0.6289 | 0.4620 | 0.9705 | 5.63% | 97.23 | N/A |
| A-CHAR-512 | 0.9801 | 0.6295 | 0.4633 | 0.9794 | 1.71% | 106.10 | N/A |
| A-CHAR-FULL | 0.9801 | 0.6295 | 0.4627 | 0.9811 | 0.00% | 109.37 | N/A |
| A-HEAD | 0.9720 | 0.5838 | 0.5530 | 0.9577 | 16.56% | 40.44 | 123.9 |
| A-TAIL | 0.9726 | 0.5764 | 0.5514 | 0.9700 | 16.56% | 43.00 | 123.9 |
| A-HEADTAIL | 0.9730 | 0.5832 | 0.5493 | 0.9711 | 16.56% | 42.03 | 123.4 |

- **整體與長文。** Seed 42 下，128 → 512 的整體 ROC-AUC 差 +0.0026，Macro AP 差 -0.0040。129+ 組的 ROC-AUC 由 0.9669 變為 0.9821，257+ 組由 0.9577 變為 0.9838，共 1,798 筆，僅 6 個 threat 正例。三個 seed 的整體 ROC-AUC 平均差 +0.0033。
- **等範圍字元對照。** 257+ 組在 Phase 1 式的全文 Char LR 對 128 CNN 的 AUC 差為 +0.0233（Char 減 CNN）。限制 Char LR 只看相同 128 tokens 時，差為 -0.0026；兩邊都看前 512 tokens 時，差為 -0.0044。CNN 放寬上限後，相對全文 Char LR 的差為 -0.0027。同為 512 tokens 時，Char LR 在這組的 AP 差仍為 +0.0737（Char 減 CNN）。字元截斷保留原字串 offset，所有 validation 前綴已逐筆確認 token 範圍。
- **保留位置。** Head-tail 以 64+64 個 token 維持總長 128，整體 AUC 相對 head-only +0.0010，257+ 組 +0.0133，正式訓練花 42.03 秒。三種策略均重新訓練。Head-tail 接合處可形成原文中沒有的 convolution window，這是此控制的限制。
- **過擬合與成本。** A-CNN-128 的 AUC 從最佳 epoch 至最後下降 0.0133，A-CNN-512 下降 0.0099。同一 validation 上一個 seed 的曲線不足以推斷長度本身提高過擬合風險。128 → 512 的正式訓練時間為 41.59 → 66.56 秒，峰值 allocated 123.9 → 204.6 MiB。全 validation 的 model-only 與 end-to-end 計時分別列出。[長度比較](sequence_length/experiment_comparison.csv) · [分組結果](sequence_length/length_group_metrics.csv) · [曲線圖](sequence_length/figures/sequence_cap_comparison.png)

**解讀。** Seed 42 的結果支持截斷是原本 257+ 組 AUC 差距的重要來源，因為等長比較和延長 CNN 都讓差距縮小或翻轉。等長 AP 與整體排序仍有差距，須分指標解讀。此實驗同時有表示方式差異、稀有標籤樣本少與固定 validation 選模，CNN 的卷積視窗維持 3–5 tokens。放寬上限可讓它找到更多局部線索，這個控制沒有證明需要長距離語意交互。

## RQ2 門檻與排序

| 模型 | 門檻策略 | Macro F1 | Micro F1 | FP | FN |
| --- | --- | --- | --- | --- | --- |
| word_lr | fixed | 0.4171 | 0.6356 | 441 | 3544 |
| word_lr | global | 0.5508 | 0.6915 | 3351 | 1539 |
| word_lr | per_label | 0.5682 | 0.7111 | 1764 | 2174 |
| char_lr | fixed | 0.4627 | 0.6815 | 465 | 3151 |
| char_lr | global | 0.5927 | 0.7314 | 2543 | 1506 |
| char_lr | per_label | 0.6097 | 0.7432 | 1799 | 1805 |
| textcnn | fixed | 0.5530 | 0.7090 | 975 | 2629 |
| textcnn | global | 0.5887 | 0.7265 | 1829 | 1972 |
| textcnn | per_label | 0.5864 | 0.7272 | 1885 | 1932 |

TextCNN 減 Char LR 的 Macro F1 差由固定門檻的 +0.0902 變為逐標籤 OOF 的 -0.0233。本次逐標籤門檻下，Char LR 的 Macro 和 Micro F1 都高於 TextCNN。兩者的原始 AUC 和 AP 各自在三種決策策略下完全相同。門檻只改變二元分類，不改分數排序。最明顯的稀有標籤 recall 變化為 char_lr 的 severe_toxic，增加 43.3 個百分點。

| 模型 | 標籤 | Recall 0.5 → OOF | Precision 0.5 → OOF | FP 0.5 → OOF | OOF FPR | OOF Threshold 範圍 |
| --- | --- | --- | --- | --- | --- | --- |
| char_lr | severe_toxic | 22.57% → 65.83% | 51.80% → 44.12% | 67 → 266 | 0.84% | 0.1412–0.1732 |
| char_lr | threat | 4.17% → 30.21% | 80.00% → 43.94% | 1 → 37 | 0.12% | 0.0796–0.0952 |
| char_lr | identity_hate | 14.95% → 49.82% | 68.85% → 41.18% | 19 → 200 | 0.63% | 0.0909–0.1398 |
| textcnn | severe_toxic | 44.51% → 62.07% | 46.10% → 39.29% | 166 → 306 | 0.97% | 0.2069–0.3303 |
| textcnn | threat | 26.04% → 39.58% | 44.64% → 38.38% | 31 → 61 | 0.19% | 0.2309–0.3107 |
| textcnn | identity_hate | 25.62% → 40.57% | 42.60% → 32.11% | 97 → 241 | 0.76% | 0.2393–0.2967 |

Char LR 的 threat 正例中有 95.83% 的分數低於 0.5（中位數 0.0366）。是否校準合理另看 Brier 0.002530、只猜 prevalence 的 Brier 0.002999、10-bin ECE 0.000729、BCE 及 reliability diagram。稀有標籤的平均誤差容易受負樣本影響。五個 folds 以多標籤分層固定，從另外四 fold 選閾值，最大化 F1 後近 0.5 優先，再取較高值。沒有可用二類時回退 0.5。Recall 提高伴隨更多誤報。是否值得這個代價要依部署的誤報容忍度判斷。這裡用的是曾參與 TextCNN checkpoint 選擇的 validation，只能解讀為門檻敏感度。[門檻結果](threshold/threshold_comparison.csv) · [各標籤機率統計](threshold/probability_statistics.csv) · [校準圖](threshold/figures/reliability_diagrams.png)

## RQ3 類別不平衡與訓練目標

| Loss | Macro ROC-AUC | Macro AP | 稀有均 AP | 0.5 Macro F1 | OOF Macro F1 | 稀有均 Recall | 稀有 FP | 共同 BCE | Best epoch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C-BCE | 0.9720 | 0.5838 | 0.3408 | 0.5530 | 0.5864 | 32.06% | 294 | 0.0551 | 3 |
| C-WBCE-SQRT | 0.9738 | 0.5777 | 0.3349 | 0.5529 | 0.5808 | 66.79% | 1487 | 0.0770 | 3 |
| C-WBCE-CLIP | 0.9736 | 0.5750 | 0.3296 | 0.4806 | 0.5711 | 79.99% | 2685 | 0.1258 | 3 |
| C-WBCE-FULL | 0.9731 | 0.5624 | 0.3161 | 0.4404 | 0.5537 | 84.45% | 4142 | 0.1635 | 3 |
| C-FOCAL-1 | 0.9706 | 0.5715 | 0.3243 | 0.5606 | 0.5714 | 38.49% | 429 | 0.0713 | 3 |
| C-FOCAL-2 | 0.9672 | 0.5598 | 0.3085 | 0.5410 | 0.5596 | 37.90% | 447 | 0.1151 | 3 |

- **稀有排序與取捨。** 六組的稀有平均 AP 最高為 C-BCE，稀有平均 ROC-AUC 最高為 C-WBCE-SQRT。C-WBCE-SQRT 的稀有平均 AP 相對 BCE 差 -0.0059，稀有平均 AUC 差 +0.0044。在 0.5 門檻下稀有平均 recall 由 32.06% 變為 66.79%，三類 FP 由 294 變為 1487。固定門檻整體 Macro F1 最佳為 C-FOCAL-1，逐標籤 OOF 最佳為 C-BCE。門檻調整後，C-WBCE-SQRT 的稀有平均 recall 與 FP 為 45.35%、558，原始 BCE 為 47.41%、608。固定門檻的 recall 大幅上升在這項對照下沒有保留。
- **機率與常見類別。** C-WBCE-SQRT 相對 BCE 的常見類別 AP 最小差為 insult 的 -0.0098。Weighted BCE 的 threat 權重為 sqrt 18.25、clip 20.00、full 333.18，僅由 train 推算。不同目標的 train/val objective 不宜相比；表中的共同 BCE 使用相同未加權 logits BCE。
- **Focal。** 以 BCE 分數在 0.2–0.8 的固定子集作困難案例診斷，三個稀有標籤的平均 AP 分別為 BCE 0.3707、Focal-1 0.3490、Focal-2 0.3538。這個條件子集是探索用途，不能代替完整稀有排序結果。Gamma=0 與 BCE 一致，極端 logits 的 loss 和梯度均有限。[Loss 比較](class_imbalance/loss_comparison.csv) · [逐標籤結果](class_imbalance/per_label_metrics.csv) · [調門檻後比較](class_imbalance/threshold_adjusted_comparison.csv)

### 固定切分下的三組 seed

| 三個 Seed | Macro ROC-AUC | Macro AP | 稀有均 AP | Macro F1 |
| --- | --- | --- | --- | --- |
| A-CNN-512 | 0.9716 ± 0.0026 | 0.5728 ± 0.0101 | 0.3152 ± 0.0190 | 0.5451 ± 0.0201 |
| C-BCE | 0.9684 ± 0.0034 | 0.5633 ± 0.0186 | 0.3028 ± 0.0348 | 0.5282 ± 0.0240 |
| C-WBCE-SQRT | 0.9732 ± 0.0005 | 0.5764 ± 0.0125 | 0.3329 ± 0.0218 | 0.5487 ± 0.0145 |

Seed 42 先探索，選擇「長度 >128 的 Macro ROC-AUC 最高的長度變體」和「稀有平均 AP 最高的非原始 loss」。續跑 123、2026，固定切分。C-WBCE-SQRT 對 BCE 的稀有 AP 差依 seed 42、123、2026 為 -0.0059, +0.0377, +0.0585，其中 2/3 組 seed 為正。257+ 組的三 seed Macro ROC-AUC 由 BCE 128 的 0.9568 ± 0.0018 變為 A-CNN-512 的 0.9824 ± 0.0014。SD 只反映訓練隨機性，不反映重新切分。[Seed 明細](repeated_seeds/seed_comparison.csv) · [Mean ± SD](repeated_seeds/mean_std.csv)

## 近似重複、配對不確定性與一致性

Phase 1 偵測的近似重疊有 1,430 筆，與正規化重疊取聯集為 1,491 筆。完整、排除近似、排除聯集後，在主要四個比較組中的 Macro ROC-AUC 排序依序為 `A-CHAR-FULL > A-CNN-512 > C-WBCE-SQRT > A-CNN-128`、`A-CHAR-FULL > A-CNN-512 > C-WBCE-SQRT > A-CNN-128`、`A-CHAR-FULL > A-CNN-512 > C-WBCE-SQRT > A-CNN-128`。這是同一批已訓練模型的敏感度分析，近似搜尋有漏報可能。[重疊敏感度](robustness/duplicate_sensitivity.csv)

| 配對差值（A − B） | 指標 / 範圍 | 點估計 | 95% CI | 有效重抽 |
| --- | --- | --- | --- | --- |
| A-CNN-512 − A-CNN-128 | macro_roc_auc / all | +0.0026 | [+0.0010, +0.0046] | 400 |
| A-CNN-512 − A-CNN-128 | macro_roc_auc / 129+ | +0.0152 | [+0.0067, +0.0251] | 400 |
| A-CNN-512 − A-CNN-128 | macro_roc_auc / 257+ | +0.0261 | [+0.0102, +0.0465] | 399 |
| A-CNN-512 − A-CHAR-FULL | macro_roc_auc / 257+ | +0.0027 | [-0.0038, +0.0097] | 399 |
| A-CNN-512 − A-CHAR-512 | macro_ap / 257+ | -0.0737 | [-0.1387, +0.0232] | 399 |
| C-WBCE-SQRT − C-BCE | macro_ap / rare_labels | -0.0059 | [-0.0262, +0.0143] | 400 |
| A-CHAR-FULL − A-CNN-128 | macro_ap / all | +0.0457 | [+0.0276, +0.0629] | 400 |
| A-CHAR-FULL − A-CNN-128 | macro_f1 / all | +0.0233 | [+0.0080, +0.0397] | 400 |

CI 以留言配對重抽固定預測，百分位數法。近似重複可能使留言彼此不獨立，且模型已在同一 validation 選過 checkpoint 與設定。區間不代表獨立測試的顯著性。[配對區間](robustness/paired_bootstrap.csv)

獨立 CLI 共核對 19 組 run，每組 40 筆。失敗 0 組，總門檻決策差異 0，最大 logit 差 0，最大機率差 0。Phase 2 量測的有效運算共 26.0 分鐘，預算 120 分鐘。計時涵蓋已量測的訓練、預測、審計和部分分析，不含程式開發及少量未獨立計時的彙整。[推論驗證](inference/consistency.csv) · [成本](computational_cost.csv) · [預算口徑](compute_budget.json)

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
