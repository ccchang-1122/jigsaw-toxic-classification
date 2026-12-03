# Jigsaw Phase 2.5A 字元特徵研究

**Char LR 的優勢在等維下仍可觀察到。詞界是六個標籤的高貢獻特徵中最常見的類型；字元群組的額外價值則要看重訓、隨機對照與 analyzer 比較。** 所有分數來自固定的 31,915 筆 validation。

## 已驗證事實

沿用 Phase 1 的 127,656 筆 train、31,915 筆 validation、Seed 42、六標籤及 Phase 2 的五折門檻流程。兩個歷史 LR 的所有 validation 機率已重現。兩者皆保留大小寫、使用 100,000 維、L2、C=1、liblinear，且各有 600,006 個參數含截距。Word tokenizer 保留標點和詞內撇號，其他符號可為獨立 token。Char 使用 `analyzer="char"`、3–5 字元。訓練矩陣非零值為 12,378,104 與 97,948,234，相差 **7.91 倍**。Phase 1 和 Phase 2 工件雜湊前後一致，官方 test 持續封存。[原模型設定](feature_importance/model_settings.csv)

## RQ1 字元特徵的用途

| 標籤 | 詞界 | 詞內 | 跨詞 | Top 正係數與實際貢獻重疊 |
| --- | --- | --- | --- | --- |
| toxic | 60.7% | 29.9% | 2.5% | 14 |
| severe_toxic | 65.0% | 23.0% | 5.2% | 7 |
| obscene | 58.9% | 32.4% | 2.3% | 18 |
| threat | 67.0% | 17.0% | 8.8% | 25 |
| insult | 60.5% | 25.5% | 7.0% | 14 |
| identity_hate | 58.5% | 34.0% | 3.1% | 5 |

類別使用訓練樣本中的實際出現位置。有些 n-gram 在不同文本中是完整詞、詞內片段或詞界，依位置計算。重疊類別比例可超過 100%，上述為每標籤前 100 名實際貢獻的抽樣估計。Char 正係數前 100 與平均絕對貢獻前 100 的交集只有 5–25 個。權重與訓練文件出現頻率都會影響實際貢獻。六標籤的主類別一致，但詞內、跨詞和其他類型的比例不同。沒有動詞、形態或人工拼字標註，所以不能把 threat 的權重解讀為已驗證的動詞模式。[類別貢獻](feature_importance/per_label_feature_statistics.csv)

## RQ2 Char LR 多答對了哪些案例

OOF 六標籤全對時，Char-only **570**、Word-only **464**、兩個皆錯 **2232**。固定 0.5 的 Char-only、Word-only 分別為 356、222。

| 樣本屬性 | Char-only 減 Word-only，原始 | 分層後差值 |
| --- | --- | --- |
| Token 數 | +3.3346 | +10.3701 |
| Word unigram OOV 比率 | +0.0074 | +0.0040 |
| 標點比率 | +0.0093 | +0.0096 |
| 重複字元比例 | +0.0309 | +0.0339 |
| 拼字規則命中比例 | -0.0022 | -0.0024 |

分層控制真實標籤組合或逐標籤正負狀態、原始長度及 >128 指標，兩個 LR 都看全文。表列樣本層級共同支持權重 421／組。分箱後仍有長度差，因此長度殘餘混雜存在。OOV 是 Word TF-IDF 擬合後 unigram 詞表的 token occurrence 比率，含裁掉的詞；不是 TextCNN 的 OOV。Phase 1 拼字規則命中很少，不能解釋整體優勢。Char 相對 Word AP 提升最大的是 identity_hate（+0.0852）；threat AP 為 -0.0012。所有 612 筆抽樣案例的最大 logit 重構誤差為 2.49e-14。在 OOF 逐標籤抽樣 Char-only 的 120 筆案例中，有 39 筆至少一個方向一致的高貢獻 char 特徵出現在 Word unigram 詞表外 token 內，這顯示表示可用性，不能視為這個特徵導致答對。互補具有開發價值，但目前沒有測量融合增益。[錯誤分組](error_complementarity/sample_level_complementarity.csv) · [排序結果](error_complementarity/ranking_analysis.csv)

## RQ3 移除字元資訊

五個實際重訓的輸入變更均未降低此 validation 的 Macro AP。最小差為 C-NO-DIGIT 的 +0.0007。真正轉小寫的對照從 0.6295 到 **0.6499**，OOF Macro F1 從 0.6097 到 **0.6170**。原本就區分大小寫，C-CASE-SENSITIVE 重用歷史結果；歷史 char 已塌縮多重空白，C-NORMALIZE-SPACE 的有效改變為 0，故亦重用。空白欄位移除是另一個消融，與輸入空白塌縮不同。

| 移除欄位 | 數量 | 遮罩 ΔAP | 重訓 ΔAP | 隨機重訓 ΔAP 三 seed 範圍 |
| --- | --- | --- | --- | --- |
| punctuation | 23,585 | -0.0016 | -0.0024 | [-0.0133, -0.0058] |
| digit | 3,585 | -0.0002 | -0.0002 | [-0.0025, -0.0010] |
| repeated | 485 | +0.0002 | +0.0003 | [-0.0010, -0.0002] |
| whitespace | 62,075 | -0.0645 | -0.0652 | [-0.0533, -0.0439] |

重訓最大 AP 降幅為 whitespace（-0.0652）。重訓下降超出同欄位數隨機對照的群組：whitespace。遮罩對照保留原權重與 TF-IDF 值，重訓允許其他欄位補償，兩者皆未重新 L2 normalize。輸入消融會同時改變多種 n-gram，也可能改變留言語意。條件表對相同 affected 和 unaffected rows 重算原始參照，逐標籤 AP、ROC-AUC、precision、recall 和 F1 都有保留。各標籤在四個重訓消融中最大的 AP 下降（若有）為 identity_hate WHITESPACE (-0.0609), insult WHITESPACE (-0.0180), obscene WHITESPACE (-0.0182), severe_toxic WHITESPACE (-0.0266), threat WHITESPACE (-0.2437), toxic WHITESPACE (-0.0240)。[重訓結果](feature_ablation/feature_retraining_comparison.csv) · [原始輸入對照](feature_ablation/input_ablation_comparison.csv) · [隨機對照](feature_ablation/random_removal_control.csv)

## RQ4 維度、密度與正則化

| 維度 | Word AUC | Char AUC | Word AP | Char AP | Char − Word AP |
| --- | --- | --- | --- | --- | --- |
| 5,000 | 0.9652 | 0.9655 | 0.5668 | 0.5537 | -0.0131 |
| 10,000 | 0.9692 | 0.9724 | 0.5760 | 0.5894 | +0.0133 |
| 20,000 | 0.9725 | 0.9769 | 0.5893 | 0.6120 | +0.0227 |
| 50,000 | 0.9749 | 0.9796 | 0.5945 | 0.6285 | +0.0340 |
| 100,000 | 0.9748 | 0.9801 | 0.5934 | 0.6295 | +0.0361 |

歷史設定下 AP 領先的等維預算是 10000, 20000, 50000, 100000；Char 達到 100,000 維 Word AP 的最小已測預算為 20,000。Char AP 在 5k → 20k 的變化為 +0.0583，50k → 100k 為 +0.0009，可比較後段是否趨緩。受控 min_df=3 的 AP 差為 20,000: +0.0222, 100,000: +0.0355。20k 下 C=0.1、1、10 的 Char 減 Word AP 差為 +0.0323, +0.0222, +0.0235。char 減 char_wb 的 AP 差為 20,000: -0.0160, 100,000: +0.0007。20k 的 char_wb AP 為 0.6280，100k 為 0.6287。在 20k 較好、100k 接近，因此這些對照沒有顯示跨詞 n-gram 是維持 Char 表現的必要條件。 char_wb 有自身 padding，這個對照同時改變跨詞與邊界表示。相同維度排除了「欄位更多」作為唯一原因；等維仍不等密度、每筆可見特徵數或資訊容量。5k 時 Char、Word 訓練留言平均分別活躍 412.9 與 62.7 個欄位，Char 的 AP 差為 -0.0131，單純活躍欄位較多不足以保證優勢。[容量比較](feature_capacity/feature_budget_comparison.csv) · [char 與 char_wb](feature_capacity/char_vs_char_wb_comparison.csv)

## 不確定性與重複敏感度

| 配對差（左減右） | 指標 | 點估計 | 95% 區間 |
| --- | --- | --- | --- |
| C-ORIGINAL − word_lr | macro_ap | +0.0361 | [+0.0245, +0.0473] |
| C-ORIGINAL − word_lr | cross_fitted_macro_f1 | +0.0415 | [+0.0266, +0.0561] |
| C-ORIGINAL − C-NO-DIGIT | macro_ap | -0.0007 | [-0.0020, +0.0006] |
| C-ORIGINAL − C-NO-DIGIT | cross_fitted_macro_f1 | -0.0008 | [-0.0058, +0.0034] |
| C-ORIGINAL − C-WHITESPACE-REFIT | macro_ap | +0.0652 | [+0.0523, +0.0792] |
| C-ORIGINAL − C-WHITESPACE-REFIT | cross_fitted_macro_f1 | +0.0569 | [+0.0430, +0.0718] |
| C-LOWERCASE − C-ORIGINAL | macro_ap | +0.0205 | [+0.0135, +0.0276] |
| C-LOWERCASE − C-ORIGINAL | cross_fitted_macro_f1 | +0.0073 | [-0.0044, +0.0190] |
| D-controlled-char-20000-C1 − D-controlled-word-20000-C1 | macro_ap | +0.0222 | [+0.0101, +0.0337] |
| D-controlled-char-20000-C1 − D-controlled-word-20000-C1 | cross_fitted_macro_f1 | +0.0189 | [+0.0041, +0.0336] |
| D-controlled-char-100000-C1 − D-controlled-word-100000-C1 | macro_ap | +0.0355 | [+0.0238, +0.0467] |
| D-controlled-char-100000-C1 − D-controlled-word-100000-C1 | cross_fitted_macro_f1 | +0.0421 | [+0.0271, +0.0569] |
| D-analyzer-char-20000-C1 − D-analyzer-char_wb-20000-C1 | macro_ap | -0.0160 | [-0.0239, -0.0087] |
| D-analyzer-char-20000-C1 − D-analyzer-char_wb-20000-C1 | cross_fitted_macro_f1 | -0.0172 | [-0.0305, -0.0040] |
| D-analyzer-char-100000-C1 − D-analyzer-char_wb-100000-C1 | macro_ap | +0.0007 | [-0.0059, +0.0071] |
| D-analyzer-char-100000-C1 − D-analyzer-char_wb-100000-C1 | cross_fitted_macro_f1 | -0.0033 | [-0.0153, +0.0072] |

每個區間基於 1,000 次配對重抽，以同樣的留言索引同時抽兩模型。已擬合的分數與 OOF 決策固定，沒有重新估計門檻。排除 1,430 筆既有近重疊、排除近重疊與正規化重疊聯集（1,491 筆）的兩種口徑下，Char 減 Word Macro AP 依序為 +0.0359、+0.0366。完整資料的 Char 減 Word Macro AP 為 +0.0361。可用重抽次數與逐類 AP 區間保留在表中。近似重複可能破壞列獨立性；重複使用 validation、選擇性消融及多重比較也會限制解讀。這些都是開發集結果。[配對區間](robustness/paired_bootstrap.csv) · [重疊敏感度](robustness/duplicate_sensitivity.csv)

## 整體解讀

| 候選解釋 | 支持證據 | 反證或限制與剩餘不確定性 | 強度 | 對未來模型的含意 |
| --- | --- | --- | --- | --- |
| 詞內形態 | 實際位置中觀察到詞內、完整詞及詞界的高貢獻 | 詞界占比最高，沒有拆分詞根、詞綴或做純詞內消融 | Moderate（字元位置），Weak（形態） | 可分別對照保留詞界及純詞內表示 |
| 拼字變形 | 字元模型能表示詞表外字串的一部分 | 規則命中少且共同支持差異不支持主要解釋，未人工標註 | Weak | 需先有可靠標註再做拼字定向設計 |
| 標點 | 原始與分層後的 Char-only 樣本可比較標點比例，也有輸入、遮罩、重訓控制 | 取代符號會改變 n-gram，隨機對照未控制文件頻率 | Weak | 保留原標點作可逆對照，依重訓結果決定是否加入專門訊號 |
| 重複字元 | 重複屬性及刪除對照有實測 | 重複也可能是模板或格式，不能由相關性推斷是主要來源 | Weak | 先用定義一致的重複模式做單變因測試 |
| 未知詞處理 | Char-only 與 Word-only 在 OOV 有量到差異，局部歸因可核對字元貢獻 | 分層後效應有限，未知詞也包含低頻被剪除的詞 | Weak | 比較訓練詞表外資料的獨立子集 |
| 跨詞訊息 | 移除空白欄位造成超過等欄數隨機對照的損失 | 不跨詞的 char_wb 在 20k 較好，在 100k AP 接近；padding 同時改變詞界表示 | Moderate（空白或詞界），Weak（跨詞獨立效應） | 單獨匹配 padding、詞界及跨詞 receptive field |
| 特徵維度 | 多個相同維度、相同參數數量的結果仍有 Char 優勢 | 相同欄數不保證相同資訊，不能把控制外推到更大維度 | Strong（排除唯一原因） | 神經對照至少報告參數和有效特徵數 |
| 特徵密度 | 同維且密度差大，這可能改變能分散到多少相關特徵 | 未做密度匹配，既有控制無法獨立估計密度效果 | Weak（未分離） | 後續以固定密度或每筆活躍特徵數做對照 |
| 正則化 | 三個共享 C 值有獨立結果，且匹配其他基本設定 | 同一 C 的有效正則仍受表示與共線性影響 | Moderate | 共享一組預先定義的 C 掃描，保留全部分數 |
| 大小寫等其他因素 | 單獨改小寫提高這次開發 AP 及 OOF F1 | 新詞表及密度也會改變；單一切分無法保證泛化 | Moderate | 大小寫保留與合併可做預先固定的表示對照 |

Phase 2.5A 有效量測運算 38.9 分鐘（預算 120 分鐘）。歷史擬合重用不計入新運算。方法性重用與未觸發的延伸組列在 manifest；本次獨立子程序結果計數為 {'completed': 45, 'not_triggered': 1}。原始留言、詳細歸因、逐筆預測、稀疏矩陣與模型均留在本機。[計算成本](computational_cost.csv)

## 下一階段待辦

1. **Phase 2.5B — Full Exploratory Data Analysis and Label Correlation Analysis**。先完成完整 EDA 與標籤關聯分析。
2. **Phase 2.5C — Data Augmentation for Class Imbalance**。再依 EDA 結果研究資料增強。
