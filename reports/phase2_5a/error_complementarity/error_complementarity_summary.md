# 錯誤互補

固定 validation n=31,915。OOF exact-match：Char only 570，Word only 464，both wrong 2,232。TextCNN 是比較表的次要參照。OOF 完全沿用 Phase 2 的 fold、cutoff 與原始機率。

Word unigram OOV 是沒出現在擬合 Word TF-IDF unigram 詞表的 token occurrence 比例，包含被裁掉的 token。Word / Char coverage 是模型非零特徵數除以該文件 analyzer 發出的 distinct n-grams 數。標點用 Unicode P／原字元數，重複用相同非空白字元 ≥3，數字用 Unicode decimal；非字母 token 包含撇號等，拼字規則沿用 Phase 1。兩個 LR 都看全文；>128 以 TextCNN 的截斷界線標註。逐標籤以 label × 正負 × 長度分層，exact-match 以真實六標籤向量 × 長度分層。共同支持按每層兩組較小樣本數加權，另有兩組皆 ≥5 的敏感度。

共同支持標準化後 Char-only 減 Word-only（權重 421/組）：

- token_length: +10.3701
- word_unigram_oov_ratio: +0.0040
- punctuation_ratio: +0.0096
- repeated_character: +0.0339
- phase1_spelling_rule: -0.0024

特徵貢獻與 logit 已逐筆核對。病例表及含文字的局部圖僅留本機。排名百分位以每標籤全體 validation 排序、同分取平均，無需正負配對矩陣。互補描述表示兩種模型各有錯例，尚無獨立證據證明融合會改善。
