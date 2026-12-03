"""Sequential sparse LR experiments, with isolated per-run processes."""
import argparse
import subprocess
import sys
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
import psutil
from scipy.special import expit
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from threadpoolctl import threadpool_limits

from src.phase25a.common import (BUDGET_SECONDS, CACHE, OUT, STATES, coef, csr_details, data,
                                 evaluate_run, historical, load_sparse, peak_mib, read_run, save_sparse)
from src.phase25a.features import GROUPS, INPUTS, char_source, groups, transform
from src.phase2.common import target_matrix
from src.utils import LABELS, ROOT, read_json, write_json

MODELS = OUT / "models"
BUDGETS = (5000, 10000, 20000, 50000, 100000)
REMOVE_SEEDS = (42, 123, 2026)
PROFILE_PARAMS = ("analyzer", "ngram_range", "lowercase", "token_pattern", "min_df", "max_df", "max_features",
                  "sublinear_tf", "norm", "smooth_idf", "use_idf")


def vector_config(vec):
    params = vec.get_params()
    return {key: params[key] for key in PROFILE_PARAMS} | {
        "tokenizer": getattr(params["tokenizer"], "__name__", None)
    }


def model_config(model):
    p = model.estimator.get_params()
    return {"C": p["C"], "solver": p["solver"], "max_iter": p["max_iter"],
            "regularization": "L2" if p.get("l1_ratio") in (None, 0, "deprecated") else str(p["penalty"]),
            "random_state": p["random_state"]}


def evaluate_timed(model, x, end_to_end):
    t = perf_counter()
    p = model.predict_proba(x)
    model_only = perf_counter() - t
    t = perf_counter()
    p_replay = model.predict_proba(end_to_end())
    seconds = perf_counter() - t
    np.testing.assert_allclose(p, p_replay, atol=1e-12, rtol=0)
    return p, model_only, seconds


def fitted(model, x, y):
    t = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x, y)
    critical = [str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)]
    return perf_counter() - t, critical


def capacity_coverage(matrix, analyzer, validation):
    sample = np.sort(np.random.default_rng(42).choice(len(validation), 1000, replace=False))
    active = np.diff(matrix.indptr)[sample]
    denom = np.array([len(set(analyzer(validation[i]))) for i in sample])
    return float(np.mean(active / np.maximum(1, denom)))


def finish(name, model, xtr, xva, p, train, val, folds, start, metadata, affected=None, payload=None):
    model_path = metadata.get("model_path")
    if payload is not None:
        MODELS.mkdir(parents=True, exist_ok=True)
        path = MODELS / f"{name}.joblib"
        joblib.dump(payload, path, compress=3)
        model_path = str(path.relative_to(ROOT))
    w, b = coef(model)
    evaluate_run(name, {**metadata, "lr": model_config(model), "model_path": model_path,
                 "model_bytes": (ROOT / model_path).stat().st_size if model_path else None,
                 "parameters_including_intercepts": int(w.size+b.size),
                 "iterations": [int(x.n_iter_[0]) for x in model.estimators_],
                 "converged": (not metadata.get("warnings") and all(x.n_iter_[0] < x.max_iter for x in model.estimators_))
                    if metadata.get("retrained", True) else None,
                 "peak_rss_mib": max(peak_mib(),metadata.get("shared_count_peak_rss_mib",0)), **csr_details(xtr, "train_"),
                 **csr_details(xva, "validation_"), "seconds": perf_counter() - start}, val, folds, p, affected=affected)
    print(f"{name} • {xtr.shape[1]:,} features • {xtr.nnz:,} train nnz • {perf_counter()-start:.1f}s • peak {peak_mib():.0f} MiB", flush=True)


def impact_counts(name, train, val, originals, changes, effective):
    rows = []
    for split, part, original, altered, mask in zip(("train", "validation"), (train,val), originals, changes, effective, strict=True):
        raw_changed = np.array([a != b for a,b in zip(original,altered,strict=True)])
        difference = np.fromiter((len(b)-len(a) for a,b in zip(original,altered,strict=True)), dtype=np.int64)
        for label in ("all", *LABELS):
            use = np.ones(len(part),bool) if label=="all" else part[label].to_numpy()==1
            rows.append({"experiment": name, "split": split, "label": label, "support": int(use.sum()),
                         "raw_affected": int((raw_changed & use).sum()), "effective_affected": int((mask & use).sum()),
                         "average_character_count_change": float(difference[use].mean()),
                         "average_change_affected": float(difference[mask & use].mean()) if (mask & use).any() else None})
    path = STATES / name
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path/"impact.csv",index=False,na_rep="N/A")


def text_input(name):
    start = perf_counter()
    train, val, folds = data()
    original_v, original_m, original_p = historical("char_lr", val)
    original = (train.comment_text.tolist(), val.comment_text.tolist())
    changed = tuple([transform(name, text) for text in source] for source in original)
    if name == "C-LOWERCASE":
        # The vectorizer owns lowercasing; arrays below are for impact accounting only.
        described = tuple([text.lower() for text in source] for source in original)
    else:
        described = changed
    effective = tuple(np.fromiter((char_source(a)!=char_source(b) for a,b in zip(x,z,strict=True)), bool, count=len(x))
                      for x,z in zip(original,described,strict=True))
    impact_counts(name, train, val, original, described, effective)
    if name in ("C-CASE-SENSITIVE", "C-NORMALIZE-SPACE"):
        if original_v.lowercase or any(mask.any() for mask in effective):
            raise ValueError("Requested alias is not analyzer-equivalent")
        for array in changed:
            assert all(original_v._white_spaces.sub(" ", s) == char_source(s) for s in array)
        original_state = read_run("C-ORIGINAL")
        metadata = {**original_state,"alias_of":"C-ORIGINAL","status":"equivalent_reused","preprocessing":name,
                    "seconds":perf_counter()-start,"output":str((STATES/name).relative_to(ROOT)),
                    "notes":"No effective input change. Raw whitespace may change but historical analyzer already applies the identical regex."
                            if name=="C-NORMALIZE-SPACE" else "Historical char vectorizer already uses lowercase=False."}
        metadata.pop("experiment")
        baseline = np.load(STATES / "C-ORIGINAL/validation.npz")
        evaluate_run(name, metadata, val, folds, baseline["probabilities"], effective[1])
        print(f"{name} analyzer-equivalent; reused original scores.", flush=True)
        return
    hist = read_json(OUT / "feature_importance/audit.json")["rows"][1]
    if name == "C-ORIGINAL":
        v, m = original_v, original_m
        xtr,xva = [load_sparse(CACHE/"char_lr"/split) for split in ("train","validation")]
        fit_seconds, train_seconds = hist["historical_fit_seconds"], hist["historical_lr_seconds"]
        warn = []
    else:
        v,m = clone(original_v),clone(original_m)
        if name=="C-LOWERCASE":
            v.set_params(lowercase=True)
        t=perf_counter()
        xtr=v.fit_transform(changed[0])
        fit_seconds=perf_counter()-t
        train_seconds,warn=fitted(m,xtr,target_matrix(train))
        xva=v.transform(changed[1])
    p,t_model,t_total=evaluate_timed(m,xva,lambda: v.transform([transform(name, item) for item in original[1]]))
    if name=="C-ORIGINAL":
        np.testing.assert_allclose(p,original_p,atol=1e-12,rtol=0)
    finish(name,m,xtr,xva,p,train,val,folds,start,{"family":"input","preprocessing":name,"configuration":vector_config(v),
          "tfidf_fit_seconds":fit_seconds,"lr_fit_seconds":train_seconds,"inference_model_seconds":t_model,
          "inference_end_to_end_seconds":t_total,"warnings":warn,
          "cost_scope":"Phase 1 fit; inference replay" if name=="C-ORIGINAL" else "Phase 2.5A fit",
          "model_path":"checkpoints/B2_char_lr.joblib" if name=="C-ORIGINAL" else None},
          effective[1], payload={"vectorizer":v,"model":m,"preprocessing": name} if name!="C-ORIGINAL" else None)


def direct(group, removal_seed):
    start=perf_counter()
    train,val,folds=data()
    vectorizer,original,p_orig=historical("char_lr",val)
    xtr,xva=[load_sparse(CACHE/"char_lr"/split) for split in ("train","validation")]
    feat=vectorizer.get_feature_names_out()
    remove=np.array([groups(term)[group] for term in feat],dtype=bool)
    if removal_seed is not None:
        indexes=np.random.default_rng(removal_seed).choice(len(feat),int(remove.sum()),replace=False)
        remove[:]=False
        remove[indexes]=True
    keep=~remove
    name=f"C-{group.upper()}" + (f"-RANDOM-{removal_seed}" if removal_seed is not None else "")
    reduced_val=xva[:,keep]
    affected=np.diff(xva[:,remove].indptr)>0
    coefficients,intercept=coef(original)
    t=perf_counter()
    p=expit(reduced_val @ coefficients[:,keep].T + intercept)
    t_model=perf_counter()-t
    np.testing.assert_allclose(p[~affected],p_orig[~affected],rtol=0,atol=1e-12)
    train_affected = np.diff(xtr[:,remove].indptr)>0
    reduced_train=xtr[:,keep]
    original_nnz = xtr.nnz
    del xtr,xva
    shared={"preprocessing":"original normalized values; columns removed without row normalization",
            "configuration":vector_config(vectorizer),"group":group,"removal_seed":removal_seed,"removed_columns":int(remove.sum()),
            "removed_training_entries":int(original_nnz-reduced_train.nnz),"training_affected_rows":int(train_affected.sum()),
            "validation_affected_rows":int(affected.sum()),"removal_control":"uniform without replacement; matched columns" if removal_seed is not None else "targeted"}
    for suffix,mask in (("TRAIN",train_affected),("VAL",affected)):
        shared[f"{suffix.lower()}_affected_positive_counts"]={label:int((target_matrix(train if suffix=="TRAIN" else val)[:,i][mask]).sum()) for i,label in enumerate(LABELS)}
    finish(name+"-MASK",original,reduced_train,reduced_val,p,train,val,folds,start,
           {**shared,"family":"masking","tfidf_fit_seconds":None,"lr_fit_seconds":None,"inference_model_seconds":t_model,
            "inference_end_to_end_seconds":None,"retrained":False,"model_path":"checkpoints/B2_char_lr.joblib",
            "effective_parameters_including_intercepts":int(6*(keep.sum()+1))},affected)
    m=clone(original)
    seconds,warn=fitted(m,reduced_train,target_matrix(train))
    if removal_seed is None:
        p,t_model,t_total=evaluate_timed(m,reduced_val,lambda: vectorizer.transform(val.comment_text)[:,keep])
    else:
        t=perf_counter()
        p=m.predict_proba(reduced_val)
        t_model,t_total=perf_counter()-t,None
    finish(name+"-REFIT",m,reduced_train,reduced_val,p,train,val,folds,start,{**shared,"family":"feature_retraining",
           "tfidf_fit_seconds":None,"lr_fit_seconds":seconds,"inference_model_seconds":t_model,
           "inference_end_to_end_seconds":t_total,"warnings":warn},affected,
           payload={"vectorizer":vectorizer,"retained":keep,"model":m,"group":group,"remove_seed":removal_seed})


def counter_from(original, **overrides):
    allowed=CountVectorizer().get_params()
    params={k:v for k,v in original.get_params().items() if k in allowed}
    return CountVectorizer(**(params|overrides))


def selected_indices(matrix, min_df, limit):
    df = np.bincount(matrix.indices, minlength=matrix.shape[1])
    totals = np.bincount(matrix.indices, weights=matrix.data, minlength=matrix.shape[1])
    eligible = np.flatnonzero(df >= min_df)
    return np.sort(eligible[(-totals[eligible]).argsort()[:limit]])


def build_counts(analyzer):
    start=perf_counter()
    train,val,_=data()
    source="word_lr" if analyzer=="word" else "char_lr"
    v,m,_=historical(source,val)
    cv=counter_from(v,analyzer=analyzer,max_features=None)
    t=perf_counter()
    x=cv.fit_transform(train.comment_text)
    count_time=perf_counter()-t
    if analyzer != "char_wb":
        recomputed = cv.get_feature_names_out()[selected_indices(x, v.min_df, 100000)]
        np.testing.assert_array_equal(recomputed, v.get_feature_names_out())
    folder=CACHE/f"counts-{analyzer}"
    save_sparse(folder,x)
    joblib.dump(cv,folder/"counter.joblib",compress=1)
    write_json(folder/"stats.json",{"count_train_fit_seconds":count_time,"seconds":perf_counter()-start,
                                    "peak_rss_mib":peak_mib(),"reproduced_historical_100k_columns":analyzer != "char_wb",**csr_details(x)})
    print(f"Shared {analyzer} count fit {x.shape}, nnz {x.nnz:,} • {count_time:.1f}s",flush=True)


def capacity(protocol, analyzer, limit, c):
    start=perf_counter()
    name=f"D-{protocol}-{analyzer}-{limit}-C{c:g}"
    train,val,folds=data()
    old_key="word_lr" if analyzer=="word" else "char_lr"
    old_v,old_m,old_p=historical(old_key,val)
    effective_min=3 if protocol in ("controlled","regular") else old_v.min_df
    metadata={"family":"capacity","protocol":protocol,"analyzer":analyzer,"budget":limit,"min_df":effective_min,"C":c,
              "configuration": {**vector_config(old_v),"analyzer":analyzer,"min_df":effective_min,"max_features":limit}}
    folder=CACHE/f"counts-{analyzer}"
    all_x=load_sparse(folder)
    cv=joblib.load(folder/"counter.joblib")
    held_stats=read_json(folder/"stats.json")
    active=selected_indices(all_x,effective_min,limit)
    strings=cv.get_feature_names_out()[active]
    settings={key:getattr(old_v,key) for key in ("norm","use_idf","smooth_idf","sublinear_tf")}
    tf=TfidfTransformer(**settings)
    t=perf_counter()
    xtr=tf.fit_transform(all_x[:,active])
    tf_time=perf_counter()-t
    del all_x, cv
    specific=counter_from(old_v,max_features=None,analyzer=analyzer,vocabulary={str(s):i for i,s in enumerate(strings)})
    inference=lambda:tf.transform(specific.transform(val.comment_text))
    model=clone(old_m).set_params(estimator__C=c)
    fit_seconds,warn=fitted(model,xtr,target_matrix(train))
    t=perf_counter()
    xva=inference()
    p=model.predict_proba(xva)
    t_total=perf_counter()-t
    t=perf_counter()
    replay=model.predict_proba(xva)
    t_model=perf_counter()-t
    np.testing.assert_allclose(p,replay,rtol=0,atol=1e-12)
    if protocol=="historical" and limit==100000:
        metadata["historical_prediction_max_abs_delta"]=float(np.abs(p-old_p).max())
        sampled=load_sparse(CACHE/old_key/"train")[::257]
        refit_rows=xtr[::257]
        delta=(sampled-refit_rows).data
        if len(delta) and np.abs(delta).max()>1e-12:
            raise ValueError("Shared count reconstruction does not reproduce original TF-IDF values")
        metadata["historical_tfidf_sampled_rows_verified"]=sampled.shape[0]
    finish(name,model,xtr,xva,p,train,val,folds,start,{**metadata,
           "tfidf_fit_seconds":held_stats["count_train_fit_seconds"]+tf_time,"shared_count_fit_seconds":held_stats["count_train_fit_seconds"],
           "model_specific_tfidf_seconds":tf_time,"shared_count_peak_rss_mib":held_stats["peak_rss_mib"],"lr_fit_seconds":fit_seconds,"inference_model_seconds":t_model,
           "inference_end_to_end_seconds":t_total,"warnings":warn,"cost_scope":"Shared count fit + model-specific TF-IDF (standalone equivalent, includes shared time once per reported model)",
           "feature_coverage_sampled":capacity_coverage(xva,specific.build_analyzer(),val.comment_text.tolist())},
           payload={"counter":specific,"tfidf":tf,"model":model})


def alias_capacity(target, source, protocol):
    row=read_run(source)
    for field in ("validation.npz","thresholds.csv","per_label.csv","subset_metrics.csv"):
        from shutil import copyfile
        (STATES/target).mkdir(parents=True,exist_ok=True)
        copyfile(STATES/source/field,STATES/target/field)
    reported_budget=int(target.split("-")[-2])
    write_json(STATES/target/"result.json",{**row,"experiment":target,"protocol":protocol,"budget":reported_budget,
               "status":"equivalent_reused",
               "alias_of":source,"seconds":0.0,"output":str((STATES/target).relative_to(ROOT))})


def operational_budget():
    # The sequential runner records all child wall times, including failures and cached computations.
    entries=list((OUT/"compute_ledger").glob("*.json"))
    earlier = [OUT / "feature_importance/audit.json", OUT / "feature_importance/analysis.json",
               OUT / "error_complementarity/analysis.json"]
    return sum(read_json(file)["seconds"] for file in [*entries, *earlier] if file.is_file())


def child(tag, arguments, markers):
    if all(path.is_file() for path in markers):
        return
    logs=OUT/"logs"
    ledger=OUT/"compute_ledger"
    logs.mkdir(parents=True,exist_ok=True)
    left=BUDGET_SECONDS-operational_budget()
    if left<30:
        write_json(ledger/f"{tag}.json",{"experiment":tag,"status":"skipped_budget","seconds":0.0,"reason":"CPU run allowance exhausted"})
        return
    start=perf_counter()
    swap=psutil.swap_memory().used
    path=logs/f"{tag}.log"
    code=None
    try:
        with path.open("a") as f:
            cmd=[sys.executable,"-u","-m","scripts.phase25a_fit",*arguments]
            code=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,timeout=min(900,left),check=False).returncode
    except subprocess.TimeoutExpired:
        code="timeout"
    duration=perf_counter()-start
    success=code==0 and all(p.is_file() for p in markers)
    write_json(ledger/f"{tag}.json",{"experiment":tag,"status":"completed" if success else "failed","seconds":duration,
               "host_swap_delta_mib":(psutil.swap_memory().used-swap)/2**20,"log":str(path.relative_to(ROOT)),
               "exit":code,"reason":None if success else f"Child ended with {code}; see log"})
    if not success:
        raise RuntimeError(f"{tag} failed with exit {code}; see {path}")
    print(tag, path.read_text().splitlines()[-1], flush=True)


def run_plan(stage):
    exists=lambda name: STATES/name/"result.json"
    if stage=="ablation":
        for name in INPUTS:
            child(name,["input",name],[exists(name)])
        # Establish every targeted group before its density/size control.
        for seed in (None,*REMOVE_SEEDS):
            for group in ("punctuation","repeated","whitespace","digit"):
                key=f"C-{group.upper()}"+(f"-RANDOM-{seed}" if seed is not None else "")
                args=["remove",group]+([] if seed is None else ["--removal-seed",str(seed)])
                child(key,args,[exists(key+"-MASK"),exists(key+"-REFIT")])
        return
    for analyzer in ("word","char"):
        child("counts-"+analyzer,["counts",analyzer],[CACHE/f"counts-{analyzer}"/"stats.json"])
    def compute(protocol,analyzer,budget,c=1):
        key=f"D-{protocol}-{analyzer}-{budget}-C{c:g}"
        child(key,["capacity",protocol,analyzer,"--budget",str(budget),"--C",str(c)],[exists(key)])
        return key
    for budget in BUDGETS:
        for analyzer in ("word","char"):
            compute("historical",analyzer,budget)
    def controlled(budget):
        word=compute("controlled","word",budget)
        char=f"D-controlled-char-{budget}-C1"
        alias_capacity(char,f"D-historical-char-{budget}-C1","controlled")
        return word,char
    disagreement=False
    for budget in (20000,100000):
        w,ch=controlled(budget)
        for metric in ("macro_roc_auc","macro_ap"):
            history=read_run(f"D-historical-char-{budget}-C1")[metric]-read_run(f"D-historical-word-{budget}-C1")[metric]
            now=read_run(ch)[metric]-read_run(w)[metric]
            disagreement |= np.sign(history)!=np.sign(now)
    if disagreement:
        for budget in (5000,10000,50000):
            controlled(budget)
    else:
        write_json(OUT/"compute_ledger/d-controlled-extra.json",{"status":"not_triggered","seconds":0.0,
                  "experiment":"D-controlled-extra","reason":"Matched historical and controlled ranking direction at 20k/100k"})
    child("counts-char_wb",["counts","char_wb"],[CACHE/"counts-char_wb/stats.json"])
    for budget in (20000,100000):
        wb=compute("analyzer","char_wb",budget)
        alias_capacity(f"D-analyzer-char-{budget}-C1",f"D-controlled-char-{budget}-C1","analyzer")
        actual=read_run(wb)["train_features"]
        if actual != budget:
            compute("analyzer_matched","char",actual)
            alias_capacity(f"D-analyzer_matched-char_wb-{actual}-C1",wb,"analyzer_matched")
    for analyzer in ("word","char"):
        for c in (0.1,1.,10.):
            if c==1:
                alias_capacity(f"D-regular-{analyzer}-20000-C1", f"D-controlled-{analyzer}-20000-C1","regular")
            else:
                compute("regular",analyzer,20000,c)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("plan","input","remove","counts","capacity"))
    p.add_argument("key")
    p.add_argument("analyzer",nargs="?")
    p.add_argument("--removal-seed",type=int)
    p.add_argument("--budget",type=int)
    p.add_argument("--C",type=float,default=1)
    a=p.parse_args()
    if a.mode=="plan":
        if a.key not in ("ablation","capacity"):
            p.error("Invalid plan")
        run_plan(a.key)
        return
    if psutil.virtual_memory().available < 2 * 2**30:
        raise MemoryError("Less than 2 GiB of RAM available; sparse fit held")
    with threadpool_limits(limits=2):
        if a.mode=="input": text_input(a.key)
        elif a.mode=="remove": direct(a.key,a.removal_seed)
        elif a.mode=="counts": build_counts(a.key)
        else: capacity(a.key,a.analyzer,a.budget,a.C)


if __name__=="__main__":
    main()
