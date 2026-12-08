# Phase 2.5B 完整 EDA 與標籤關聯分析

**六標籤確實經常共同出現，但正例支持差異很大。** 有 **89.83%** 的留言六標籤全負。兩兩關聯以 obscene 和 insult 的 Phi 最高（0.741）；threat 在固定 training split 僅 **382** 個正例，在 validation 只有 **96** 個。

## 資料範圍與重現

本分析讀取 **159,571 筆官方 train**，維持 127,656 筆 dev train 與 31,915 筆 validation。資料檔和切分雜湊已核對，Phase 1 的組合與兩兩共現逐格重現。瀏覽資料或計算衍生特徵均限這份官方 train；不含官方 test。所有輸出為彙整統計，不含留言原文或逐筆 ID。

在已有 Phase 1 產物及 Phase 2 重疊稽核紀錄的專案環境執行 `python -m scripts.phase25b_eda` 重建彙整表與圖。 [分析程式](../../scripts/phase25b_eda.py) · [驗證紀錄](verification.json)

## 組合分布、稀有度與切分

| 完整組合 | 筆數 | 占全部 | 占任一標籤為正 |
| --- | --- | --- | --- |
| (all negative) | 143,346 | 89.83% | — |
| toxic | 5,666 | 3.55% | 34.92% |
| toxic+obscene+insult | 3,800 | 2.38% | 23.42% |
| toxic+obscene | 1,758 | 1.10% | 10.84% |
| toxic+insult | 1,215 | 0.76% | 7.49% |
| toxic+severe_toxic+obscene+insult | 989 | 0.62% | 6.10% |
| toxic+obscene+insult+identity_hate | 618 | 0.39% | 3.81% |

全 64 種可能向量中觀察到 **41 種**，包括全負。共有 **16,225** 筆帶正標籤，其中 **9,865** 筆至少有兩個正標籤（60.80%）。固定 dev train 存在 18 種有 1–19 筆的正標籤組合；validation 中有 0 筆屬於 dev train 未觀察到的完整組合。這說明有效樣本數要同時看單標籤和完整組合。

完整組合是剛好等於表中的正標籤集合。包含式支持數允許額外正標籤。三標籤以上的前三個包含式組合為 toxic+obscene+insult（5,954）, toxic+severe_toxic+obscene（1,517）, toxic+severe_toxic+insult（1,371）。 [組合圖](figures/label_combination_distribution.png) · [64 種完整組合](label_combination_distribution.csv) · [兩種支持定義比較](inclusive_label_itemsets.csv) · [切分覆蓋](combination_split_coverage.csv)

| 標籤 | 官方 train 正例 | dev train 正例 | validation 正例 | dev train 負／正 | 正例 token 中位數 | 長於 128 的正例 |
| --- | --- | --- | --- | --- | --- | --- |
| toxic | 15,294 | 12,235 | 3,059 | 9.4 | 28 | 9.76% |
| severe_toxic | 1,595 | 1,276 | 319 | 99.0 | 22 | 12.23% |
| obscene | 8,449 | 6,759 | 1,690 | 17.9 | 26 | 9.08% |
| threat | 478 | 382 | 96 | 333.2 | 27 | 8.16% |
| insult | 7,877 | 6,302 | 1,575 | 19.3 | 26 | 8.32% |
| identity_hate | 1,405 | 1,124 | 281 | 112.6 | 26 | 10.25% |

## 標籤關聯

| A | B | 同時正例 | 若獨立之期望 | P(B｜A) | P(A｜B) | Phi | Lift |
| --- | --- | --- | --- | --- | --- | --- | --- |
| obscene | insult | 6,155 | 417.1 | 72.85% | 78.14% | 0.741 | 14.76 |
| toxic | obscene | 7,926 | 809.8 | 51.82% | 93.81% | 0.677 | 9.79 |
| toxic | insult | 7,344 | 755.0 | 48.02% | 93.23% | 0.648 | 9.73 |
| severe_toxic | obscene | 1,517 | 84.5 | 95.11% | 17.95% | 0.403 | 17.96 |
| severe_toxic | insult | 1,371 | 78.7 | 85.96% | 17.41% | 0.376 | 17.41 |
| insult | identity_hate | 1,160 | 69.4 | 14.73% | 82.56% | 0.338 | 16.73 |

Phi 是兩個二元變數的 Pearson 關聯；Jaccard 是同時為正除以至少一個為正；Lift 是實際共現除以獨立時的期望共現。共現數最多的是 toxic × obscene（7,926）。在共現至少 20 筆的配對裡，Lift 最高的是 severe_toxic × threat（23.44 倍，仍需看支持數）。例如 P(toxic｜severe_toxic) = 100.00%，但 P(severe_toxic｜toxic) = 10.43%，條件方向影響解讀。

另以六個 token 長度分組計算共現。長度標準化 Lift 的分母是每個長度層內、假設兩標籤獨立時的期望共現總和。這只是檢查邊際關聯是否可能由長度組成造成，未控制主題、來源或標註行為。支持很小的 Lift 不能直接與大樣本相比；有零格的 odds ratio 會加 0.5 並明記。 [關聯矩陣圖](figures/label_correlation_and_conditional.png) · [15 組配對完整表](label_pair_associations.csv) · [長度標準化](pair_length_standardized_lift.csv)

## 文字長度、字元與 OOV

全體 token 中位數 **44**，P90 **184**；以 128 為上限會截斷 **16.54%** 的留言。上表逐類列出正例長度，長段較稀有的正例分組另有支持數警示。原始字串統計包含標點比例、大寫比例、數字、URL 形狀、非 ASCII、換行與連續重複字元。這些都是字面特徵。

Validation 的 TextCNN 詞表 OOV 每文件平均 **5.23%**；Word LR 已擬合 unigram 詞表外率 **4.76%**。兩者分母都是同一 tokenizer 提取的原始 token 次數，詞表不同，空文件略過，比率再逐文件平均。Word LR 的 OOV 也包含訓練時被裁除的 token。 [文字長度圖](figures/text_length_and_truncation.png) · [文字特徵表](text_feature_profiles.csv) · [表面特徵圖](figures/text_surface_profiles.png)

## 重疊敏感度與下一步

Validation 排除 Phase 2 所記錄的 1,430 筆近似重疊，以及排除含正規化重疊的 1,491 筆聯集，都另有結果；training split 維持原樣。排除聯集時，15 組中最大的絕對 Phi 變化出現在 severe_toxic × obscene（-0.0074）。已知近似匹配可能有漏報，共現數字不代表標籤之間有因果關係，也沒有量測模型是否能從共現訊號改善表現。 [重疊敏感度](overlap_sensitivity_pair_associations.csv)

2.5C 可優先檢查稀有標籤及真實共現組合是否被保留。預先設定 train-only 的增強方案，維持同一 validation，並一起觀察稀有標籤 AP、recall、FP 和組合分布。Phase 2.5B 到此完成。
