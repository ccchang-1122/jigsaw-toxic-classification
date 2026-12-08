"""Fixed-budget three-factor lexical Char LR study, isolated from earlier experiments."""
import argparse
import hashlib
import subprocess
import sys
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfTransformer
from threadpoolctl import threadpool_limits

from scripts.phase25a_occurrence_audit import LEXICAL, positions
from src.phase2.common import target_matrix
from src.phase2.thresholds import evaluate_cross_fitted
from src.phase25a.common import (OUT as P25, coef, csr_details, data, historical,
                                 load_sparse, peak_mib, save_sparse, separate_scope)
from src.phase25a.features import char_source
from src.utils import LABELS, RAW, ROOT, SPLITS, read_json, sha256_file, write_json

OUT = P25 / "three_factor_ablation"
CACHE = OUT / "cache"
BUDGET = 18_000
MIN_DF = 3
SEED = 42
FACTORS = ("within_word", "word_boundary", "cross_word")
ARMS = {
    "A0": (), "A1": (0,), "A2": (1,), "A3": (2,),
    "A4": (0, 1), "A5": (0, 2), "A6": (1, 2), "A7": (0, 1, 2),
}


def vocabulary_fingerprint(terms):
    return hashlib.sha256("\0".join(map(str,terms)).encode()).hexdigest()


def document_counts(text, vocabulary, verify=False):
    _, found = positions(char_source(text), vocabulary, verify=verify)
    keys = [term[role<3] + role[role<3]*len(vocabulary) for term,role,*_ in found]
    if not keys:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    ids, counts = np.unique(np.concatenate(keys), return_counts=True)
    return ids.astype(np.int32, copy=False), counts.astype(np.int32, copy=False)


def count_matrix(texts, vocabulary):
    indptr = [0]
    indexes, amounts, rows, values = [], [], [], []
    for i, doc in enumerate(texts):
        idx, count = document_counts(doc, vocabulary, verify=(i % 4093 == 0))
        indptr.append(indptr[-1] + len(idx))
        rows.append(idx)
        values.append(count)
        if (i+1) % 512 == 0:
            indexes.append(np.concatenate(rows))
            amounts.append(np.concatenate(values))
            rows.clear()
            values.clear()
        if (i+1) % 25000 == 0:
            print(f"Counted {i+1:,} documents", flush=True)
    if rows:
        indexes.append(np.concatenate(rows))
        amounts.append(np.concatenate(values))
    return sparse.csr_matrix((np.concatenate(amounts), np.concatenate(indexes), np.asarray(indptr, dtype=np.int32)),
                             shape=(len(texts),len(vocabulary)*len(FACTORS)))


def model_inputs():
    train, val, folds = data()
    vectorizer, model, reference = historical("char_lr", val)
    if tuple(LEXICAL[:3]) != FACTORS or (vectorizer.analyzer, vectorizer.lowercase, vectorizer.ngram_range) != ("char", False, (3,5)):
        raise ValueError("Historical character and position settings differ")
    return train,val,folds,vectorizer,model,reference


def data_key(vectorizer):
    terms = vectorizer.get_feature_names_out()
    return {"split_sha256": sha256_file(SPLITS / "assignments.csv"),
            "vocabulary_sha256": vocabulary_fingerprint(terms),
            "dataset_train_sha256": sha256_file(RAW / "train.csv.gz")}


def build():
    started = perf_counter()
    train,val,_,vectorizer,_,_ = model_inputs()
    key = data_key(vectorizer)
    previous = CACHE / "training_metadata.json"
    if previous.is_file():
        if read_json(previous)["data_key"] != key:
            raise ValueError("Saved count cache uses different data")
        return
    details = {}
    for split, df in (("train",train), ("validation",val)):
        t = perf_counter()
        matrix = count_matrix(df.comment_text, vectorizer.vocabulary_)
        print(f"{split} position-tagged CSR {matrix.shape}; {matrix.nnz:,} nonzeros", flush=True)
        save_sparse(CACHE / split, matrix)
        details[split] = {**csr_details(matrix), "seconds": perf_counter()-t}
        if split == "train":
            width = len(vectorizer.vocabulary_)
            doc_frequency = np.bincount(matrix.indices, minlength=matrix.shape[1])
            term_frequency = np.bincount(matrix.indices, weights=matrix.data, minlength=matrix.shape[1])
            orders = []
            dimensions = {}
            for i, factor in enumerate(FACTORS):
                candidates = np.arange(i*width,(i+1)*width)
                eligible = candidates[doc_frequency[candidates]>=MIN_DF]
                ids = eligible[np.lexsort((eligible, -term_frequency[eligible]))]
                dimensions[factor] = len(ids)
                if len(ids) < BUDGET:
                    raise ValueError(f"{factor} has only {len(ids)} eligible features, insufficient for {BUDGET}")
                orders.append(ids[:BUDGET])
            np.savez_compressed(CACHE / "train_rankings.npz", category_rankings=np.stack(orders),
                                term_frequency=term_frequency, doc_frequency=doc_frequency)
            details["eligible_by_category"] = dimensions
        del matrix
    write_json(previous, {"data_key": key, **details, "seconds": perf_counter()-started, "peak_rss_mib": peak_mib()})


def fit_arm(name):
    started = perf_counter()
    destination = OUT / "runs" / name
    if (destination / "result.json").is_file():
        return
    destination.mkdir(parents=True, exist_ok=True)
    train,val,folds,vectorizer,original,_ = model_inputs()
    key = data_key(vectorizer)
    if read_json(CACHE / "training_metadata.json")["data_key"] != key:
        raise ValueError("Count cache mismatch")
    enabled = ARMS[name]
    t = perf_counter()
    metadata = {}
    terms = vectorizer.get_feature_names_out()
    columns = np.empty(0,dtype=np.int32)
    tfidf = None
    selected = []
    if enabled:
        n, remainder = divmod(BUDGET, len(enabled))
        if remainder:
            raise ValueError("Unbalanced quota")
        with np.load(CACHE / "train_rankings.npz") as ranked:
            orders = ranked["category_rankings"]
            frequency = ranked["term_frequency"]
            document_frequency = ranked["doc_frequency"]
            columns = np.sort(np.concatenate([orders[i,:n] for i in enabled]))
            for i in enabled:
                selected.extend({"factor":FACTORS[i],"rank_in_factor":j,"feature":terms[f%len(terms)],
                    "tagged_source_column":int(f),"train_tf":int(frequency[f]),
                    "train_df":int(document_frequency[f])} for j,f in enumerate(orders[i,:n],1))
        tfidf = TfidfTransformer(norm=vectorizer.norm, use_idf=vectorizer.use_idf,
                                  smooth_idf=vectorizer.smooth_idf, sublinear_tf=vectorizer.sublinear_tf)
        xtr = tfidf.fit_transform(load_sparse(CACHE / "train")[:,columns])
        xva = tfidf.transform(load_sparse(CACHE / "validation")[:,columns])
        metadata["features_per_enabled_factor"] = n
    else:
        xtr = sparse.csr_matrix((len(train),BUDGET),dtype=np.float64)
        xva = sparse.csr_matrix((len(val),BUDGET),dtype=np.float64)
        metadata["features_per_enabled_factor"] = 0
    if xtr.shape[1] != BUDGET or not sparse.isspmatrix_csr(xtr) or not sparse.isspmatrix_csr(xva):
        raise ValueError("Invalid feature budget or sparse representation")
    transform_time = perf_counter()-t
    classifier = clone(original)
    start_fit = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        classifier.fit(xtr,target_matrix(train))
    fit_time = perf_counter()-start_fit
    warns = [str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)]
    weights,intercept = coef(classifier)
    if not enabled and np.any(weights):
        raise ValueError("A0 is not intercept-only")
    t = perf_counter()
    p = classifier.predict_proba(xva)
    inference = perf_counter()-t
    y=target_matrix(val)
    _,_,thresholds,_,_,pred = evaluate_cross_fitted(y,p,folds)
    aggregate,labels = separate_scope(y,p,pred["per_label"],{"full":np.ones(len(val),dtype=bool)})
    if selected:
        pd.DataFrame(selected).to_csv(destination / "selected_features_local.csv",index=False)
    pd.DataFrame(labels).to_csv(destination / "per_label.csv",index=False)
    pd.DataFrame(thresholds).to_csv(destination / "thresholds.csv",index=False)
    np.savez_compressed(destination / "validation_local.npz",ids=val.id.to_numpy(dtype=str),
                        probabilities=p,oof=pred["per_label"],folds=folds,targets=y)
    joblib.dump({"model":classifier,"tfidf":tfidf,"tagged_source_columns":columns,
                 "factors":FACTORS,"enabled":enabled,"data_key":key},destination / "model.joblib",compress=3)
    ep=classifier.estimator.get_params()
    write_json(destination / "result.json",{"experiment":name, "width":BUDGET,"effective_fitted_columns":len(columns),
               "enabled_factors":[FACTORS[i] for i in enabled],"seed":SEED,"data_key":key,**metadata,
               "lr_settings":{k:ep[k] for k in ("C","solver","l1_ratio","max_iter","fit_intercept","intercept_scaling","random_state")},
               "parameters_including_intercepts":int(weights.size+intercept.size),
               "max_iterations_observed":max(int(item.n_iter_[0]) for item in classifier.estimators_),
               "convergence_warnings":warns, "tfidf_and_validation_transform_seconds":transform_time,
               "lr_fit_seconds":fit_time,"inference_model_only_seconds":inference, "peak_rss_mib":peak_mib(),
               **csr_details(xtr,"train_"),**csr_details(xva,"validation_"),**aggregate[0]})
    print(f"{name}: {len(columns):,} active columns; AP={aggregate[0]['macro_ap']:.6f}; "
          f"OOF F1={aggregate[0]['cross_fitted_macro_f1']:.6f}; {perf_counter()-started:.1f}s",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("build","fit","plan"))
    parser.add_argument("arm",nargs="?",choices=tuple(ARMS))
    args=parser.parse_args()
    if args.action=="plan":
        for name in ARMS:
            subprocess.run([sys.executable,"-u","-m","scripts.phase25a_factorial","fit",name],
                           cwd=ROOT,check=True,timeout=900)
        return
    with threadpool_limits(limits=2):
        if args.action=="build":
            build()
        elif args.arm:
            fit_arm(args.arm)
        else:
            parser.error("fit requires A0–A7")


if __name__=="__main__":
    main()
