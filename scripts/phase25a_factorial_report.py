"""Summarize factorial effects, conditional effects, and matched-input validation evidence."""
import itertools
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from scripts.phase25a_factorial import ARMS, BUDGET, CACHE, FACTORS, OUT, SEED
from src.phase2.bootstrap import BootstrapScores
from src.phase25a.common import OUT as P25, save_plot
from src.utils import LABELS, read_json, write_json

KEYS = ("macro_roc_auc","macro_ap","macro_f1","cross_fitted_macro_f1","cross_fitted_micro_f1")
REPS = 400


def load_runs():
    runs, sources, labels = [], [], []
    for arm in ARMS:
        path = OUT / "runs" / arm
        row = read_json(path / "result.json")
        for header in row.get("convergence_warnings", []):
            print(f"{arm} convergence warning: {header}",flush=True)
        if row["effective_fitted_columns"] != (BUDGET if ARMS[arm] else 0) or row["width"] != BUDGET:
            raise ValueError(f"Broken dimension constraint in {arm}")
        with np.load(path / "validation_local.npz") as data:
            source = {key:data[key] for key in data.files}
        if sources:
            reference = sources[0]
            for key in ("ids","folds","targets"):
                np.testing.assert_array_equal(source[key],reference[key])
        if not ARMS[arm] and len(np.unique(source["probabilities"],axis=0)) != 1:
            raise ValueError("A0 predictions are not constant per label")
        runs.append(row)
        sources.append(source)
        labels.append(pd.read_csv(path / "per_label.csv").assign(experiment=arm))
    expected = runs[0]["data_key"]
    lr = runs[0]["lr_settings"]
    if any(row["data_key"] != expected or row["lr_settings"] != lr for row in runs):
        raise ValueError("Training source, split or solver settings disagree")
    return runs,sources,pd.concat(labels,ignore_index=True)


def vector():
    return np.zeros(len(ARMS))


def contrasts():
    arms = list(ARMS)
    inverse = {members:arm for arm,members in ARMS.items()}
    factors = range(3)
    label = lambda i: FACTORS[i]
    sets = [state for n in range(1,4) for state in itertools.combinations(factors,n)]
    rows = []
    for interacting in sets:
        # Conventional two-level factorial effect, twice the coefficient on a (-1,+1) scale.
        coeff = np.array([np.prod([1 if item in ARMS[arm] else -1 for item in interacting])/4 for arm in arms])
        rows.append(("factorial"," × ".join(map(label,interacting)),coeff))
    for factor in factors:
        others = [j for j in factors if j != factor]
        for count in range(3):
            for condition in itertools.combinations(others,count):
                smaller = inverse[condition]
                larger = inverse[tuple(sorted((*condition,factor)))]
                w = vector()
                w[arms.index(larger)] = 1
                w[arms.index(smaller)] = -1
                rows.append(("conditional",f"{label(factor)} | {' + '.join(map(label,condition)) or 'none'} ({larger} − {smaller})",w))
    for a,b in itertools.combinations(factors,2):
        other = next(i for i in factors if i not in (a,b))
        for context in ((),(other,)):
            s0,s1,s2,s12 = [inverse[tuple(sorted(context+parts))] for parts in ((),(a,),(b,),(a,b))]
            w = vector()
            for arm,value in ((s12,1),(s1,-1),(s2,-1),(s0,1)):
                w[arms.index(arm)] = value
            rows.append(("interaction_difference",f"{label(a)} × {label(b)} | {' + '.join(map(label,context)) or 'none'}",w))
    return rows


def micro_f1(weights, target, decision):
    positives = weights @ target
    predicted = weights @ decision
    hits = weights @ (target & decision)
    denominator = positives.sum()+predicted.sum()
    return float(2*hits.sum()/denominator) if denominator else 0.0


def intervals(sources, spec):
    y = sources[0]["targets"].astype(bool)
    indices = list(range(len(LABELS)))
    ranks = [BootstrapScores(y, source["probabilities"], source["oof"]) for source in sources]
    fixed = [BootstrapScores(y, source["probabilities"], source["probabilities"]>=.5) for source in sources]
    rng = np.random.default_rng(SEED)
    n = len(y)
    oof = [row["oof"].astype(bool) for row in sources]
    all_stats = []
    for i in range(REPS+1):
        w = np.ones(n, dtype=np.int64) if i==0 else np.bincount(rng.integers(0,n,n),minlength=n)
        scores = []
        support = w @ y
        for j, model in enumerate(ranks):
            rank_result = np.array([rank.scores(w) for rank in model.ranks])
            rank_result[support==w.sum(),1] = 1.0
            scores.append([*rank_result.mean(axis=0),fixed[j].value("macro_f1",w,indices),
                           model.value("macro_f1",w,indices),micro_f1(w,y,oof[j])])
        all_stats.append(np.asarray(scores))
    measurements=np.stack(all_stats)
    results=[]
    for family, name, weights in spec:
        items=measurements[:,weights!=0,:]
        values=np.einsum("a,bam->bm",weights[weights!=0],items)
        formula=" ".join(f"{weight:+g}×{arm}" for arm,weight in zip(ARMS,weights,strict=True) if weight)
        for j,metric in enumerate(KEYS):
            sample=values[1:,j]
            sample=sample[np.isfinite(sample)]
            ci=np.quantile(sample,[.025,.975]) if len(sample) else [np.nan,np.nan]
            results.append({"family":family,"contrast":name,"metric":metric,"linear_contrast":formula,
                            "delta":values[0,j],"ci95_low":ci[0],"ci95_high":ci[1],"resamples":REPS,"valid_resamples":len(sample)})
    return pd.DataFrame(results),measurements[0]


def figure(frame):
    fig,axs=plt.subplots(2,2,figsize=(10,7))
    for key,ax in zip(("macro_roc_auc","macro_ap","macro_f1","cross_fitted_macro_f1"),axs.flat,strict=True):
        ax.bar(frame.experiment,frame[key],color="#4477AA")
        ax.set(ylabel=key.replace("_"," "),xlabel="Factor configuration")
    fig.suptitle(f"Char LR factorial • 18,000 columns, A0 all zero • validation n={int(frame.rows.iloc[0]):,}")
    save_plot(fig,OUT,"factorial_metrics")


def md_table(head,rows):
    return "\n".join(["| "+" | ".join(head)+" |","| "+" | ".join(["---"]*len(head))+" |",
                       *("| "+" | ".join(map(str,row))+" |" for row in rows)])


def main():
    start=perf_counter()
    runs,sources,labels=load_runs()
    summary=pd.DataFrame([{k:v for k,v in row.items() if isinstance(v,(str,int,float,bool))} for row in runs])
    spec=contrasts()
    contrasts_table, observed=intervals(sources,spec)
    np.testing.assert_allclose(observed,summary[list(KEYS)].to_numpy(),rtol=0,atol=1e-12)
    summary.to_csv(OUT/"experiment_comparison.csv",index=False)
    labels.to_csv(OUT/"per_label_metrics.csv",index=False,na_rep="N/A")
    contrasts_table.to_csv(OUT/"factorial_and_conditional_effects.csv",index=False,na_rep="N/A")
    figure(summary)
    by=summary.set_index("experiment")
    first=by.loc[["A1","A2","A3"],"macro_ap"].idxmax()
    winner=by.macro_ap.idxmax()
    increases=[]
    for pair, single in (("A4",("A1","A2")),("A5",("A1","A3")),("A6",("A2","A3"))):
        best=by.loc[list(single),"macro_ap"].idxmax()
        increases.append((pair,best,by.loc[pair,"macro_ap"]-by.loc[best,"macro_ap"]))
    best_pair=by.loc[["A4","A5","A6"],"macro_ap"].idxmax()
    all_three_delta=by.loc["A7","macro_ap"]-by.loc[best_pair,"macro_ap"]
    main_terms=contrasts_table.query("family == 'factorial' and metric == 'macro_ap'")
    prior=pd.read_csv(P25/"feature_ablation/input_ablation_comparison.csv").set_index("experiment").loc["C-ORIGINAL"]
    table=md_table(["組別","啟用因子","矩陣寬度 / 非零可用欄位","Macro AUC","Macro AP","固定 Macro F1","OOF Macro F1"],
                   [(arm," + ".join(FACTORS[i] for i in groups) or "Intercept only",
                     f"{int(by.loc[arm,'width']):,} / {int(by.loc[arm,'effective_fitted_columns']):,}",
                     *[f"{by.loc[arm,key]:.4f}" for key in ("macro_roc_auc","macro_ap","macro_f1","cross_fitted_macro_f1")])
                    for arm,groups in ARMS.items()])
    effects=md_table(["Factorial effect","Δ Macro AP","Paired 95% interval"],
                    [(r.contrast,f"{r.delta:+.4f}",f"[{r.ci95_low:+.4f}, {r.ci95_high:+.4f}]") for r in main_terms.itertuples()])
    comparison=md_table(["雙因子模型","較強的單因子","Δ Macro AP"],
                        [(pair,single,f"{delta:+.4f}") for pair,single,delta in increases])
    arm_roles = {"A1":"詞內","A2":"詞界","A3":"跨詞"}
    good_pairs = [pair for pair,_,delta in increases if delta>0]
    if good_pairs:
        note="超過各自較強單因子的雙因子組為 " + "、".join(good_pairs) + "。"
    else:
        note="三個雙因子組均未超過各自較強的單因子組。"
    fit_sum=summary.lr_fit_seconds.sum()
    total = read_json(CACHE/"training_metadata.json")
    repeat_note=f"{REPS} 次成對重抽使用固定的模型預測和 OOF 決策，每次重抽不重新擬合或重新估計門檻。"
    content=f"""# Phase 2.5A 詞內 × 詞界 × 跨詞三因子消融

固定 validation 下，單因子 Macro AP 最佳的是 **{first}（{arm_roles[first]}，{by.loc[first,'macro_ap']:.4f}）**，八組中最高的是 **{winner}（{by.loc[winner,'macro_ap']:.4f}）**。{note}

## 控制條件

同一份 127,656 筆 training、31,915 筆 validation，沿用 Seed 42 和 Phase 2 的五個門檻 folds。LR 為歷史基準同設定：liblinear、L2、C=1、max_iter=200，以及相同截距設定。最初字串候選來自歷史 train-only Char 詞表（區分大小寫、3–5 字元）。每個位置算獨立特徵；同字串在詞內與詞界的出現不共享欄位或 TF。Complete-word 和未碰到任何詞的出現對所有組別都排除，A7 代表三個因子都開啟。歷史 100k Char LR 作外部於此矩陣的描述性參照，validation Macro AP 為 {prior.macro_ap:.4f}。

固定維度 18,000。各因子內依 train 文件頻率至少 3 過濾，依 train 總出現次數由多到少，平手依字串順序。啟用因子平分容量：單因子 18,000 欄、雙因子各 9,000 欄、三因子各 6,000 欄。A0 使用同寬的全零 CSR 矩陣和相同的帶正則 LR，只有截距可影響輸出。每組用 train 擬合啟用欄位的次線性 TF、smoothed IDF 和 L2 行正規化；未啟用的因子不進入行範數。固定欄數不等於固定每篇文件的活躍欄數或密度。

## A0–A7 結果

{table}

## 互補比較

{comparison}

A7 相對最佳雙因子 {best_pair} 的 Macro AP 變化為 {all_three_delta:+.4f}。上表的比較是在**總欄數固定**下增減資訊種類。開啟一個因子時，其餘因子的配額下降，因此差值同時反映訊息互補與欄位重新分配。每種條件下的加法差值另見 [條件效應與交互作用](factorial_and_conditional_effects.csv)。

{effects}

表中 factorial effect 採標準二水準編碼；正負乘積決定哪些 cell 分數相加，最後除以 4。包含 A0 的主效應會受截距基準影響；應和各情境下差值、雙因子對較強單因子的比較一起看。{repeat_note} 這是開發集描述性區間，樣本近似重複、重複使用 validation 和多重比較都限制解讀。

## 計算與產物

位置標記 CSR 計數耗時 {total['seconds']:.1f} 秒，八組 LR 擬合總時間 {fit_sum:.1f} 秒。所有模型、逐筆機率、閾值與特徵詞表均保留於本機分組資料夾。官方 test 保持封存。

[各組指標與成本](experiment_comparison.csv) · [六標籤逐組指標](per_label_metrics.csv) · [比較圖](figures/factorial_metrics.png)
"""
    (OUT/"factorial_summary.md").write_text(content,encoding="utf-8")
    write_json(OUT/"verification.json",{"status":"PASS","arms":list(ARMS),"matrix_width":BUDGET,
               "matched_validation_rows":len(sources[0]["ids"]),"bootstrap_resamples":REPS,
               "seed":SEED,"analysis_seconds":perf_counter()-start})
    print(f"Verified and summarized {len(ARMS)} runs with paired contrasts.",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        main()
