"""Aggregate controlled input, sparse removal, and capacity experiment results."""
import argparse
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.phase25a.common import OUT, STATES, data, peak_mib, read_run, save_plot, separate_scope
from src.phase25a.features import GROUPS, INPUTS
from src.phase2.common import target_matrix
from src.utils import LABELS, read_json, write_json

ABLATION = OUT / "feature_ablation"
CAPACITY = OUT / "feature_capacity"
SCORES = ("macro_roc_auc", "micro_roc_auc", "macro_ap", "micro_ap", "macro_f1", "micro_f1",
          "cross_fitted_macro_f1", "cross_fitted_micro_f1")


def records():
    return [read_run(path.parent.name) for path in sorted(STATES.glob("*/result.json"))]


def format_pct(x):
    return f"{100*x:.2f} pp"


def clean_row(run):
    return {key:value for key,value in run.items() if not isinstance(value,(dict,list))}


def save_csv(dest, data):
    pd.DataFrame(data).to_csv(dest,index=False,na_rep="N/A")


def axis_title(ax, title, xlabel, ylabel):
    ax.set(title=title,xlabel=xlabel,ylabel=ylabel)
    ax.grid(axis="y",alpha=.18)


def conditioned_tables(ablation, val):
    y=target_matrix(val)
    reference=np.load(STATES/"C-ORIGINAL/validation.npz")
    subsets, labels = [], []
    for row in ablation:
        name=row["experiment"]
        folder=STATES/name
        mask=np.load(folder/"validation.npz")["affected"]
        masks={"full":np.ones(len(val),bool),"affected":mask,"unaffected":~mask}
        old_summary,old_labels=separate_scope(y,reference["probabilities"],reference["oof"],masks)
        old={row["scope"]:row for row in old_summary}
        old_per={(row["scope"],row["label"]):row for row in old_labels}
        for entry in pd.read_csv(folder/"subset_metrics.csv").to_dict(orient="records"):
            record=old[entry["scope"]]
            diffs={}
            for key in SCORES:
                value=entry.get(key)
                prev=record.get(key)
                diffs["baseline_"+key]=prev
                diffs["delta_"+key]=value-prev if prev is not None and value is not None else None
            subsets.append({"experiment":name,"family":row["family"],**entry,**diffs})
        for entry in pd.read_csv(folder/"per_label.csv").to_dict(orient="records"):
            record=old_per[entry["scope"],entry["label"]]
            fields=("roc_auc","average_precision","precision","recall","f1","oof_precision","oof_recall","oof_f1")
            diffs={}
            for key in fields:
                value,prev=entry[key],record[key]
                diffs["baseline_"+key]=prev
                diffs["delta_"+key]=value-prev if prev is not None and value is not None else None
            labels.append({"experiment":name,"family":row["family"],**entry,**diffs})
    return pd.DataFrame(subsets), pd.DataFrame(labels)


def render_ablation_figures(input_table, targeted, random, subsets, labels):
    columns=["delta_macro_roc_auc","delta_macro_ap","delta_cross_fitted_macro_f1"]
    fig, ax=plt.subplots(figsize=(10,4.8))
    input_table.set_index("experiment")[columns].plot.bar(ax=ax,rot=28)
    axis_title(ax,"Input normalization • validation n=31,915 • historical Char LR control","","Difference from original")
    save_plot(fig,ABLATION,"input_ablation")

    fig, ax=plt.subplots(figsize=(9,4.7))
    targeted.pivot(index="group",columns="family",values="delta_macro_ap").reindex(GROUPS).plot.bar(ax=ax,rot=22)
    axis_title(ax,"Direct column removal • validation n=31,915 • no row renormalization","","Macro AP difference")
    save_plot(fig,ABLATION,"direct_removal")

    fig, axes=plt.subplots(1,2,figsize=(11,4.6))
    for family, ax in zip(("masking","feature_retraining"),axes,strict=True):
        table=targeted[targeted.family==family].set_index("group").reindex(GROUPS)
        dist=random[random.family==family].groupby("group").delta_macro_ap.agg(["mean","min","max"]).reindex(GROUPS)
        x=np.arange(len(table))
        ax.bar(x-.18,table.delta_macro_ap,.36,label="Targeted")
        ax.bar(x+.18,dist["mean"],.36,label="Random mean",
               yerr=np.vstack([dist["mean"]-dist["min"],dist["max"]-dist["mean"]]),capsize=3)
        ax.set_xticks(x,GROUPS,rotation=22)
        axis_title(ax,family,"","Macro AP difference")
        ax.legend(fontsize=8)
    fig.suptitle("Feature-count matched • 3 random seeds (min/max) • validation n=31,915")
    save_plot(fig,ABLATION,"targeted_vs_random")

    fig, ax=plt.subplots(figsize=(10,5.3))
    picked=labels[(labels.scope=="full") & (labels.experiment.isin(targeted.experiment))]
    matrix=picked.pivot(index="experiment",columns="label",values="delta_average_precision").reindex(columns=LABELS)
    scale=max(abs(matrix.min().min()),abs(matrix.max().max()))
    im=ax.imshow(matrix,aspect="auto",cmap="RdBu_r",vmin=-scale,vmax=scale)
    ax.set(xticks=np.arange(len(LABELS)),xticklabels=LABELS,
           yticks=np.arange(len(matrix)),yticklabels=matrix.index,title="Direct removal • AP delta per label • validation n=31,915")
    ax.tick_params(axis="x",rotation=20)
    fig.colorbar(im,ax=ax,label="AP difference")
    save_plot(fig,ABLATION,"per_label_ap_delta")

    fig, ax=plt.subplots(figsize=(10,4.8))
    pick=subsets[subsets.experiment.isin(targeted.query("family=='feature_retraining'").experiment) & subsets.scope.isin(["affected","unaffected"])]
    matrix=pick.pivot(index="experiment",columns="scope",values="delta_macro_ap")
    matrix.plot.bar(ax=ax,rot=25)
    axis_title(ax,"Same-row affected/unaffected reference • support varies by removal","","Macro AP difference")
    save_plot(fig,ABLATION,"affected_subsets")


def summarize_ablation(runs,val):
    ABLATION.mkdir(parents=True,exist_ok=True)
    subset, per=conditioned_tables(runs,val)
    subset.to_csv(ABLATION/"affected_subset_metrics.csv",index=False,na_rep="N/A")
    per.to_csv(ABLATION/"per_label_metrics.csv",index=False,na_rep="N/A")
    full={row["experiment"]:row for row in subset.query("scope=='full'").to_dict(orient="records")}
    score_rows=[]
    for record in runs:
        actual=clean_row(record)
        actual.update({key:v for key,v in full[record["experiment"]].items() if key.startswith("delta_")})
        score_rows.append(actual)
    table=pd.DataFrame(score_rows)
    baseline=table.loc[table.experiment=="C-ORIGINAL"].iloc[0]
    table["delta_train_density"]=table.train_density-baseline.train_density
    table["delta_feature_dimension"]=table.train_features-baseline.train_features
    input_table=table[table.family=="input"].set_index("experiment").loc[list(INPUTS)].reset_index()
    targeted=table[(table.family!="input") & table.removal_seed.isna()].copy()
    random=table[(table.family!="input") & table.removal_seed.notna()].copy()
    ranges=random.groupby(["group","family"]).delta_macro_ap.agg(["mean","min","max","std"]).reset_index().rename(
        columns={key:"random_macro_ap_delta_"+key for key in ("mean","min","max","std")})
    targeted=targeted.merge(ranges,on=["group","family"],validate="one_to_one")
    target_lookup=targeted.set_index(["group","family"])
    random["targeted_macro_ap_delta"]=[target_lookup.loc[(row.group,row.family),"delta_macro_ap"] for row in random.itertuples()]
    save_csv(ABLATION/"input_ablation_comparison.csv",input_table)
    save_csv(ABLATION/"feature_masking_comparison.csv",targeted[targeted.family=="masking"])
    save_csv(ABLATION/"feature_retraining_comparison.csv",targeted[targeted.family=="feature_retraining"])
    save_csv(ABLATION/"random_removal_control.csv",random)
    impact=pd.concat([pd.read_csv(STATES/name/"impact.csv") for name in INPUTS],ignore_index=True)
    impact=impact.merge(input_table[["experiment","delta_train_density","delta_feature_dimension",
                                    "tfidf_fit_seconds","lr_fit_seconds"]],on="experiment",validate="many_to_one")
    impact.to_csv(ABLATION/"normalization_impact_statistics.csv",index=False,na_rep="N/A")
    (ABLATION/"normalization_definitions.md").write_text("""# Normalization definitions

| ID | Operation |
| --- | --- |
| C-ORIGINAL | Saved historical case-sensitive char analyzer, including historical whitespace normalization |
| C-CASE-SENSITIVE | Exact alias of historical preprocessing because lowercase was already false |
| C-LOWERCASE | Added isolated case control. Refit with sklearn lowercase=True, all other settings unchanged |
| C-NO-PUNCT | Replace each Unicode General Category P character with a space |
| C-NO-REPEAT | Compress runs of 3+ identical, case-sensitive, non-whitespace characters to 2 |
| C-NO-DIGIT | Replace Unicode decimal digits (Nd) with spaces |
| C-NORMALIZE-SPACE | Collapse runs of two or more whitespace characters to one ordinary space, exactly the installed historical char analyzer's rule. Single whitespace and surrounding content stay intact |
| C-ALPHA-ONLY | Keep ASCII English letters and whitespace; replace any other character with a space |

Raw affected counts use string inequality; effective affected counts compare analyzer input after the historical whitespace rule. Summary contains original-label positives affected and separate unaffected results. Numeric and punctuation replacement does not join adjacent words. The perturbations may alter meaning and the suitability of the original labels.

Direct removal uses columns with Unicode P, decimal digit, three identical non-whitespace characters, or any whitespace. Groups may overlap. Both masking and refitting retain original TF-IDF values, without row normalization. The mask preserves the original intercept. Random controls match each group's removed column count, using uniform sampling without replacement for seeds 42, 123 and 2026. They do not match document frequency. Affected rows are those with at least one removed nonzero column in the original feature matrix. Existing Phase 2 folds are used for every run and subset evaluation applies the decisions already chosen out of fold.
""",encoding="utf-8")
    mask=targeted[targeted.family=="masking"].set_index("group")
    refit=targeted[targeted.family=="feature_retraining"].set_index("group")
    inp=input_table.set_index("experiment")
    lines=[]
    for key in GROUPS:
        row=refit.loc[key]
        lines.append(f"- {key}，移除 {int(row.removed_columns):,} 欄。遮罩 AP 差 {mask.loc[key,'delta_macro_ap']:+.4f}，重訓差 {row.delta_macro_ap:+.4f}，隨機重訓三次範圍 [{row.random_macro_ap_delta_min:+.4f}, {row.random_macro_ap_delta_max:+.4f}]。")
    changed=inp.drop(index=["C-ORIGINAL","C-CASE-SENSITIVE","C-NORMALIZE-SPACE"])
    worst=changed.delta_macro_ap.idxmin()
    worst_delta=changed.loc[worst,"delta_macro_ap"]
    input_note=(f"輸入重訓中最低 Macro AP 差為 {worst}（{worst_delta:+.4f}）。"
                if worst_delta<0 else f"這次 validation 的五個實際重訓輸入變更皆沒有降低 Macro AP，最小差為 {worst}（{worst_delta:+.4f}）。")
    best_gain=changed.delta_macro_ap.idxmax()
    (ABLATION/"feature_ablation_summary.md").write_text(
        "# 字元資訊消融\n\n"
        + input_note +
        f"最高分變體 {best_gain} 的差為 {inp.loc[best_gain,'delta_macro_ap']:+.4f}。空白規則與大小寫保留均有 analyzer 等價對照。"
        "已另加真正改成小寫的訓練組。\n\n" + "\n".join(lines) + "\n\n"
        "遮罩測得現有權重對特徵的依賴，會帶來分布改變。重訓測得其他欄位重新分配權重後的結果。"
        "觀察到的差值受到表示方式和資料分布影響。空白同時包含詞首尾與跨詞訊息。"
        "隨機控制只配對被刪欄位數，資料密度、頻率與相關性仍可能不同。個別樣本的語意可能因輸入消融而改變。\n",
        encoding="utf-8")
    render_ablation_figures(input_table,targeted,random,subset,per)


def render_capacity_figures(all_tab):
    hist=all_tab[all_tab.protocol=="historical"]
    fig,axes=plt.subplots(2,2,figsize=(11,7.2))
    for ax, metric in zip(axes.flat,("macro_roc_auc","macro_ap","train_total_seconds","cross_fitted_macro_f1"),strict=True):
        for name,part in hist.groupby("analyzer"):
            group=part.sort_values("train_features")
            ax.plot(group.train_features,group[metric],marker="o",label=name)
        axis_title(ax,metric.replace("_"," "),"Actual feature dimension","seconds" if metric.endswith("seconds") else "Score")
        ax.legend()
    fig.suptitle("Historical parameter protocols • train n=127,656 • validation n=31,915")
    save_plot(fig,CAPACITY,"dimension_performance_and_runtime")

    fig,ax=plt.subplots(figsize=(7.5,4.5))
    for name,part in hist.groupby("analyzer"):
        ax.scatter(part.train_density*100,part.macro_ap,label=name)
    axis_title(ax,"Feature density is measured, not matched","Training CSR density (%)","Macro AP")
    ax.legend()
    save_plot(fig,CAPACITY,"density_vs_performance")

    fig,axes=plt.subplots(1,2,figsize=(9,4.3))
    for key,ax in zip(("macro_roc_auc","macro_ap"),axes,strict=True):
        all_tab[all_tab.protocol=="analyzer"].pivot(index="budget",columns="analyzer",values=key).plot.bar(ax=ax,rot=0)
        axis_title(ax,key.replace("_"," "),"Feature budget","Score")
    fig.suptitle("Character analyzers • validation n=31,915 • char_wb pads each token")
    save_plot(fig,CAPACITY,"char_vs_char_wb")

    fig,axes=plt.subplots(1,2,figsize=(9,4.3))
    for key,ax in zip(("macro_ap","cross_fitted_macro_f1"),axes,strict=True):
        for model,part in all_tab[all_tab.protocol=="regular"].groupby("analyzer"):
            ax.plot(part.C,part[key],marker="o",label=model)
        ax.set_xscale("log")
        axis_title(ax,key.replace("_"," "),"LR C","Score")
        ax.legend()
    fig.suptitle("Aligned min_df=3 • 20,000 features • validation n=31,915")
    save_plot(fig,CAPACITY,"regularization_sensitivity")


def summarize_capacity(runs):
    CAPACITY.mkdir(parents=True,exist_ok=True)
    table=pd.DataFrame([clean_row(row) for row in runs]).sort_values(["protocol","budget","analyzer","C"])
    table["train_total_seconds"]=table.tfidf_fit_seconds+table.lr_fit_seconds
    maps={"historical":"feature_budget_comparison","controlled":"controlled_setting_comparison",
          "analyzer":"char_vs_char_wb_comparison","regular":"regularization_sensitivity"}
    for kind,name in maps.items():
        select=table[table.protocol==kind].copy()
        select["actual_dimension_matched_within_comparison"]=select.groupby(["budget","C"]).train_features.transform("nunique").eq(1)
        save_csv(CAPACITY/f"{name}.csv",select)
    if (table.protocol=="analyzer_matched").any():
        save_csv(CAPACITY/"analyzer_dimension_matched_sensitivity.csv",table[table.protocol=="analyzer_matched"])
    dims=["experiment","protocol","analyzer","budget","C","train_features","parameters_including_intercepts",
          "train_matrix_shape","train_nnz","train_density","train_mean_active","train_rows_with_features_fraction",
          "validation_mean_active","feature_coverage_sampled","train_csr_bytes"]
    save_csv(CAPACITY/"feature_dimension_statistics.csv",table[dims])
    save_csv(CAPACITY/"computational_complexity.csv",table)
    render_capacity_figures(table)
    historical=table[table.protocol=="historical"]
    pivot=historical.pivot(index="budget",columns="analyzer",values="macro_ap")
    regular=table[table.protocol=="regular"].pivot(index="C",columns="analyzer",values="macro_ap")
    charbench=table[table.protocol=="analyzer"].pivot(index="budget",columns="analyzer",values="macro_ap")
    best_word=pivot.word.loc[100000]
    reaching=pivot.index[pivot.char>=best_word].tolist()
    reached=f"{min(reaching):,}" if reaching else "沒有符合的容量"
    diff=pivot.char-pivot.word
    rdiff=regular.char-regular.word
    wb=charbench.char-charbench.char_wb
    (CAPACITY/"feature_capacity_summary.md").write_text(
        "# 容量、analyzer 與正則化\n\n"
        f"歷史對照的等維 Macro AP 差（Char − Word）為 {', '.join(f'{int(i):,}: {v:+.4f}' for i,v in diff.items())}。"
        f"Char 首次達到 100,000 維 Word 的 Macro AP 所需的已測容量為 {reached}。"
        f"正則化對齊組的 AP 差為 {', '.join(f'C={i:g}: {v:+.4f}' for i,v in rdiff.items())}。"
        f"char 減 char_wb 為 {', '.join(f'{int(i):,}: {v:+.4f}' for i,v in wb.items())}。"
        "字元 analyzer 的差異也包含邊界 padding，不能單獨歸因於跨詞。\n\n"
        "都使用全文與同一切分。歷史 min_df 為詞級 2、字元 3；受控組雙方 min_df=3，其他對齊設定不變。"
        "稀疏 count fit 共享，按已安裝 sklearn 的原始頻率排序規則截列；歷史 100k 詞表已逐欄重現。"
        "成本表區分共用 count fit、專屬 TF-IDF、LR、model-only 和 end-to-end。"
        "Coverage 是固定抽樣 1,000 筆 validation 的平均 distinct analyzer feature coverage，"
        "另記錄有任一特徵的列比例。等維不等於等密度、尺度、相關性或相同資訊容量。"
        "三個 C 都保留，未挑選最佳值宣稱獨立泛化。\n",encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",nargs="?",choices=("ablation","capacity","all"),default="all")
    mode=parser.parse_args().stage
    rows=records()
    if mode in ("ablation","all") and not (ABLATION/"table_stage.json").is_file():
        start=perf_counter()
        _,val,_=data()
        summarize_ablation([r for r in rows if r["experiment"].startswith("C-")],val)
        write_json(ABLATION/"table_stage.json",{"seconds":perf_counter()-start,"peak_rss_mib":peak_mib()})
        print("C tables, affected subsets and figures complete.",flush=True)
    if mode in ("capacity","all") and not (CAPACITY/"table_stage.json").is_file():
        start=perf_counter()
        summarize_capacity([r for r in rows if r["experiment"].startswith("D-")])
        write_json(CAPACITY/"table_stage.json",{"seconds":perf_counter()-start,"peak_rss_mib":peak_mib()})
        print("D tables and figures complete.",flush=True)
    if mode=="all":
        stages=[read_json(folder/"table_stage.json") for folder in (ABLATION,CAPACITY)]
        write_json(OUT/"table_stage.json",{"seconds":sum(row["seconds"] for row in stages),
                   "peak_rss_mib":max(row["peak_rss_mib"] for row in stages)})


if __name__=="__main__":
    main()
