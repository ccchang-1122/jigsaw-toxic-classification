"""Paired 1,000-resample intervals and replay of Phase 1 overlap sensitivity."""
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.phase2.bootstrap import BootstrapScores
from src.phase2.common import BASE, OUT as P2, target_matrix, validate_predictions
from src.phase25a.common import OUT, STATES, data, historical, read_run, separate_scope
from src.phase25a.features import char_source
from src.preprocessing import TOKEN_PATTERN
from src.utils import LABELS, write_json

DEST = OUT / "robustness"
REFERENCE = "C-ORIGINAL"
BOOT_METRICS = ("macro_roc_auc", "macro_ap", "cross_fitted_macro_f1", *[f"AP_{label}" for label in LABELS])


def bundle(name, val, folds):
    if name == "word_lr":
        p = validate_predictions(BASE[name][0] / "validation_predictions.csv", val)
        oof = pd.read_csv(P2/"threshold/oof/word_lr.csv",dtype={"id":str}).set_index("id")
        if not oof.index.is_unique or set(oof.index) != set(val.id):
            raise ValueError("Expected aligned historical OOF validation IDs")
        oof = oof.loc[val.id]
        np.testing.assert_array_equal(oof.fold, folds)
        np.testing.assert_allclose(oof[[f"p_{label}" for label in LABELS]],p,rtol=0,atol=1e-12)
        return p,oof[[f"per_label_{label}" for label in LABELS]].to_numpy(dtype=bool)
    with np.load(STATES/name/"validation.npz") as run:
        np.testing.assert_array_equal(run["ids"],val.id.to_numpy(dtype=str))
        np.testing.assert_array_equal(run["folds"],folds)
        return run["probabilities"],run["oof"]


def paired(y,a,b,repetitions=1000):
    rng=np.random.default_rng(42)
    ranks_a=BootstrapScores(y,*a)
    ranks_b=BootstrapScores(y,*b)
    n=len(y)
    labels=list(range(y.shape[1]))
    measures=[]
    for i in range(repetitions+1):
        w=np.ones(n,dtype=np.int64) if i==0 else np.bincount(rng.integers(0,n,n),minlength=n)
        support=w @ y
        n_samples=w.sum()
        def score(rank):
            values=np.array([rr.scores(w) for rr in rank.ranks])
            values[support==n_samples,1]=1.0
            return np.r_[values.mean(axis=0),rank.value("macro_f1",w,labels),values[:,1]]
        measures.append(score(ranks_a)-score(ranks_b))
    matrix=np.array(measures)
    intervals=[]
    for i,key in enumerate(BOOT_METRICS):
        valid=matrix[1:,i][np.isfinite(matrix[1:,i])]
        lo,hi=np.quantile(valid,[.025,.975]) if len(valid) else (np.nan,np.nan)
        intervals.append({"metric":key,"point_delta":matrix[0,i],"ci95_low":lo,"ci95_high":hi,
                          "repetitions_requested":repetitions,"repetitions_valid":len(valid),"validation_rows":n,
                          "bootstrap_seed":42})
    return intervals


def local_oov_alignment(val):
    """Check which displayed character features actually occur inside an OOV token."""
    folder=OUT/"error_complementarity"
    vocabulary=historical("word_lr",val)[0].vocabulary_
    cases=pd.read_csv(folder/"representative_cases.csv",keep_default_na=False).set_index("case")
    features=pd.read_csv(folder/"local_feature_contributions.csv",keep_default_na=False)
    details=[]
    chars=features[(features.model=="char_lr") & (features.protocol=="cross_fitted")]
    by_case=dict(tuple(chars.groupby("case")))
    for case,row in cases[cases.protocol=="cross_fitted"].iterrows():
        matrix=by_case.get(case,chars.iloc[:0])
        text=char_source(row.comment_text)
        oov=[m.group() for m in TOKEN_PATTERN.finditer(text) if m.group() not in vocabulary]
        desired="positive" if int(row.actual) else "negative"
        entries=matrix[matrix.sign==desired]
        details.append({"case":case,"label":row.label,"actual":int(row.actual),"group":row.group,
                        "directional_features":len(entries),
                        "directional_features_inside_oov":sum(any(s in token for token in oov) for s in entries.feature)})
    local=pd.DataFrame(details)
    local.to_csv(folder/"local_oov_feature_alignment.csv",index=False)
    local["any_inside_oov"]=local.directional_features_inside_oov.gt(0)
    groups=local.groupby(["group","label","actual"]).agg(
        local_cases=("case","size"), cases_with_directional_feature_inside_oov=("any_inside_oov","sum"),
        directional_features=("directional_features","sum"), directional_features_inside_oov=("directional_features_inside_oov","sum")
    ).reset_index()
    groups.to_csv(folder/"local_oov_feature_overlap.csv",index=False)


def main():
    start=perf_counter()
    DEST.mkdir(parents=True,exist_ok=True)
    _,val,folds=data()
    y=target_matrix(val)
    if not (OUT/"error_complementarity/local_oov_feature_overlap.csv").is_file():
        local_oov_alignment(val)
    ids=pd.read_csv(P2/"robustness/validation_overlap_ids.csv",dtype={"id":str}).set_index("id")
    if not ids.index.is_unique or set(ids.index)!=set(val.id):
        raise ValueError("Historical overlap IDs not aligned")
    near=ids.loc[val.id,"detected_near_overlap"].to_numpy(dtype=bool)
    union=ids.loc[val.id,"phase1_union"].to_numpy(dtype=bool)
    if (near.sum(),union.sum()) != (1430,1491):
        raise ValueError("Historical overlap counts differ")
    masks={"full":np.ones(len(val),bool),"exclude_detected_near":~near,"exclude_phase1_union":~union}
    sensitivity=[]
    all_experiments=["word_lr",*[p.parent.name for p in sorted(STATES.glob("*/result.json"))]]
    for name in all_experiments:
        p,binary=bundle(name,val,folds)
        metrics,labels=separate_scope(y,p,binary,masks)
        for record in metrics:
            sensitivity.append({"experiment":name,**record})
    frame=pd.DataFrame(sensitivity)
    for value in ("macro_ap","macro_roc_auc","cross_fitted_macro_f1"):
        full=frame[frame.scope=="full"].set_index("experiment")[value]
        frame[f"change_from_full_{value}"]=frame[value]-frame.experiment.map(full)
    frame.to_csv(DEST/"duplicate_sensitivity.csv",index=False,na_rep="N/A")
    a=pd.read_csv(OUT/"feature_ablation/input_ablation_comparison.csv")
    input_pick=a[~a.experiment.isin([REFERENCE,"C-CASE-SENSITIVE","C-NORMALIZE-SPACE"])].sort_values(
        ["delta_macro_ap","experiment"]).experiment.iloc[0]
    b=pd.read_csv(OUT/"feature_ablation/feature_retraining_comparison.csv")
    refit_pick=b.sort_values(["delta_macro_ap","experiment"]).experiment.iloc[0]
    names=list(dict.fromkeys([(REFERENCE,"word_lr"),(REFERENCE,input_pick),(REFERENCE,refit_pick),("C-LOWERCASE",REFERENCE)]))
    names.extend((f"D-controlled-char-{n}-C1",f"D-controlled-word-{n}-C1") for n in (20000,100000))
    for n in (20000,100000):
        wb=f"D-analyzer-char_wb-{n}-C1"
        actual=read_run(wb)["train_features"]
        names.append((f"D-analyzer-char-{n}-C1",wb) if actual==n else
                     (f"D-analyzer_matched-char-{actual}-C1",f"D-analyzer_matched-char_wb-{actual}-C1"))
    out=[]
    with threadpool_limits(limits=2):
        for left,right in names:
            for record in paired(y,bundle(left,val,folds),bundle(right,val,folds)):
                out.append({"left":left,"right":right,**record})
            print(f"Paired intervals: {left} minus {right}",flush=True)
    pd.DataFrame(out).to_csv(DEST/"paired_bootstrap.csv",index=False,na_rep="N/A")
    write_json(DEST/"analysis.json",{"seconds":perf_counter()-start,"validation_rows":len(val),"n_excluded_near":int(near.sum()),
               "n_excluded_union":int(union.sum()),"interval_method":"Paired percentile CI for fixed trained scores and fixed OOF thresholds.",
               "resampling_limitations":"Approximate duplication violates row independence; repeated validation selection, multiple comparisons and threshold uncertainty are not represented."})


if __name__=="__main__":
    main()
