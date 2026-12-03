# 字元特徵與實際貢獻

兩個歷史模型均重現 validation 機率，使用區分大小寫的 100,000 維 TF-IDF 與相同 L2 LR（C=1）。詞級 tokenizer 保留標點、詞內撇號；連字號等符號是獨立 token。字元 analyzer 為 char。

全體訓練留言的平均絕對貢獻為 |weight| × mean TF-IDF。單看係數忽略了實際活躍頻率。分類依原始訓練文件經歷史空白規則後的詞界位置，以固定 12,000 筆訓練文件抽樣。下列是每標籤前 100 名平均絕對貢獻的最大類別；文字位置及字元屬性可重疊，比例可加總超過 100%。類別占比採每特徵的抽樣出現比例加權，屬於描述性估計。

- identity_hate: word_boundary, 58.5%
- insult: word_boundary, 60.5%
- obscene: word_boundary, 58.9%
- severe_toxic: word_boundary, 65.0%
- threat: word_boundary, 67.0%
- toxic: word_boundary, 60.7%

字元片段與跨詞、邊界和標點可以同時出現。此表沒有標註詞法、動詞、語意或故意拼寫變形；區分模型使用與額外效能需配合特徵消融。原始 feature strings 和係數圖留在本機。
