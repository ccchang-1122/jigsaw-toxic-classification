"""Audit historical inference and build read-only reusable sparse matrices."""
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.phase25a.common import CACHE, OUT, coef, csr_details, data, historical, peak_mib, prior_fingerprints, save_sparse
from src.utils import LABELS, OUTPUTS, read_json, write_json

DEST = OUT / "feature_importance"


def main():
    start = perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)
    file = OUT / "historical_fingerprints.json"
    if file.is_file():
        from src.phase25a.common import unchanged
        unchanged()
    else:
        write_json(file, prior_fingerprints())
    train, val, _ = data()
    records, replays = [], []
    with threadpool_limits(limits=2):
        for model in ("word_lr", "char_lr"):
            t = perf_counter()
            vectorizer, classifier, original = historical(model, val)
            xva = vectorizer.transform(val.comment_text)
            p = classifier.predict_proba(xva)
            np.testing.assert_allclose(p, original, atol=1e-12, rtol=0)
            save_sparse(CACHE / model / "validation", xva)
            xtr = vectorizer.transform(train.comment_text)
            save_sparse(CACHE / model / "train", xtr)
            costs = read_json(OUTPUTS / "baselines" / ("B1_word_lr" if model == "word_lr" else "B2_char_lr") / "cost.json")
            assert xtr.nnz == costs["training_nonzero"]
            coeff, intercept = coef(classifier)
            for i, (label, estimator) in enumerate(zip(LABELS, classifier.estimators_, strict=True)):
                params = vectorizer.get_params()
                records.append({"model": model, "label": label, **{key: params[key] for key in
                    ("analyzer", "lowercase", "ngram_range", "token_pattern", "min_df", "max_df", "max_features",
                     "sublinear_tf", "norm")}, "tokenizer": getattr(params["tokenizer"], "__name__", None),
                    "actual_feature_dimension": coeff.shape[1], "C": estimator.C, "estimator_penalty_parameter": estimator.penalty,
                    "regularization": "L2" if estimator.l1_ratio == 0 and estimator.penalty == "deprecated" else estimator.penalty,
                    "resolved_l1_ratio": estimator.l1_ratio, "solver": estimator.solver, "max_iter": estimator.max_iter,
                    "iterations": int(estimator.n_iter_[0]), "converged": int(estimator.n_iter_[0]) < estimator.max_iter and not costs["warnings"],
                    "historical_convergence_warning": "; ".join(costs["warnings"]),
                    "intercept": float(intercept[i]), "total_coefficients_excluding_intercepts": coeff.size,
                    "total_parameters_including_intercepts": coeff.size + intercept.size,
                    **csr_details(xtr, "train_"), **csr_details(xva, "validation_")})
            probe = vectorizer.build_analyzer()("AbC I'M co-op. a_b!")
            replays.append({"model": model, "max_abs_delta": float(np.abs(p - original).max()), "rows": len(val),
                            "probe": probe, "seconds": perf_counter() - t,
                            "historical_fit_seconds": costs["feature_fit_seconds"], "historical_lr_seconds": costs["classifier_fit_seconds"]})
            print(model, "replayed", len(val), "predictions; fitted train nnz", xtr.nnz, flush=True)
            del xtr, xva, vectorizer, classifier
    pd.DataFrame(records).to_csv(DEST / "model_settings.csv", index=False, na_rep="N/A")
    write_json(DEST / "audit.json", {"rows": replays, "seconds": perf_counter() - start, "peak_rss_mib": peak_mib()})
    print("Historical audit passed.", flush=True)


if __name__ == "__main__":
    main()
