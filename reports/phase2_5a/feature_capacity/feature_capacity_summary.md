# 容量、analyzer 與正則化

歷史對照的等維 Macro AP 差（Char − Word）為 5,000: -0.0131, 10,000: +0.0133, 20,000: +0.0227, 50,000: +0.0340, 100,000: +0.0361。Char 首次達到 100,000 維 Word 的 Macro AP 所需的已測容量為 20,000。正則化對齊組的 AP 差為 C=0.1: +0.0323, C=1: +0.0222, C=10: +0.0235。char 減 char_wb 為 20,000: -0.0160, 100,000: +0.0007。字元 analyzer 的差異也包含邊界 padding，不能單獨歸因於跨詞。

都使用全文與同一切分。歷史 min_df 為詞級 2、字元 3；受控組雙方 min_df=3，其他對齊設定不變。稀疏 count fit 共享，按已安裝 sklearn 的原始頻率排序規則截列；歷史 100k 詞表已逐欄重現。成本表區分共用 count fit、專屬 TF-IDF、LR、model-only 和 end-to-end。Coverage 是固定抽樣 1,000 筆 validation 的平均 distinct analyzer feature coverage，另記錄有任一特徵的列比例。等維不等於等密度、尺度、相關性或相同資訊容量。三個 C 都保留，未挑選最佳值宣稱獨立泛化。
