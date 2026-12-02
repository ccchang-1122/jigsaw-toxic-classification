"""Fit four baselines on the exact same development split."""
from time import perf_counter
import warnings

import joblib
import numpy as np
import scipy.sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from threadpoolctl import threadpool_limits

from scripts.evaluate import predictions_table, write_evaluation
from src.dataset import development_splits
from src.preprocessing import tokenize
from src.utils import CHECKPOINTS, LABELS, OUTPUTS, ROOT, SPLITS, read_config, seed_everything, sha256_file, write_json


def save_result(name, val, targets, probabilities, costs, threshold):
    out = OUTPUTS / "baselines" / name
    predictions = predictions_table(val.id, targets, probabilities)
    overall = write_evaluation(predictions, out, threshold)
    predictions.to_csv(out / "validation_predictions.csv", index=False)
    write_json(out / "cost.json", {**costs, "split_sha256": sha256_file(SPLITS / "assignments.csv")})
    print(f"{name}: Macro AUC {overall['macro_roc_auc']:.6f}; Macro AP {overall['macro_ap']:.6f}", flush=True)


def features(config, train, val, analyzer):
    params = config[analyzer].copy()
    params["ngram_range"] = tuple(params["ngram_range"])
    if analyzer == "word":
        params.update(tokenizer=tokenize, token_pattern=None)
    vectorizer = TfidfVectorizer(**params, dtype=np.float64)
    t = perf_counter()
    train_x = vectorizer.fit_transform(train.comment_text)
    train_seconds = perf_counter() - t
    t = perf_counter()
    val_x = vectorizer.transform(val.comment_text)
    val_seconds = perf_counter() - t
    if not scipy.sparse.isspmatrix_csr(train_x) or not scipy.sparse.isspmatrix_csr(val_x):
        raise ValueError("Expected sparse CSR TF-IDF")
    print(f"{analyzer}: sparse training TF-IDF {train_x.shape}, nnz={train_x.nnz:,}, fit/transform={train_seconds:.2f}s", flush=True)
    return vectorizer, train_x, val_x, train_seconds, val_seconds


def fit_classifier(name, estimator, bundle, train_y, val_y, val, threshold):
    vectorizer, train_x, val_x, fit_features, infer_features = bundle
    model = OneVsRestClassifier(estimator, n_jobs=1)
    t = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(train_x, train_y)
    fit_seconds = perf_counter() - t
    warning_messages = [str(warning.message) for warning in caught if issubclass(warning.category, ConvergenceWarning)]
    t = perf_counter()
    probabilities = model.predict_proba(val_x)
    inference_seconds = perf_counter() - t
    joblib.dump({"vectorizer": vectorizer, "model": model, "labels": LABELS, "threshold": threshold},
                CHECKPOINTS / f"{name}.joblib", compress=3)
    parameter_arrays = ("coef_", "intercept_") if isinstance(estimator, LogisticRegression) else ("feature_log_prob_", "class_log_prior_")
    n_params = sum(getattr(binary, attr).size for binary in model.estimators_ for attr in parameter_arrays)
    save_result(name, val, val_y, probabilities, {"training_seconds": fit_features + fit_seconds,
                "inference_seconds": infer_features + inference_seconds, "feature_fit_seconds": fit_features,
                "classifier_fit_seconds": fit_seconds, "validation_transform_seconds": infer_features,
                "predict_proba_seconds": inference_seconds, "peak_vram_mib": None,
                "total_parameters": int(n_params), "trainable_parameters": int(n_params),
                "parameter_definition": "Classifier score coefficients or fitted log-probabilities; excludes TF-IDF.",
                "tfidf_features": train_x.shape[1], "training_nonzero": int(train_x.nnz), "warnings": warning_messages}, threshold)


def main():
    config = read_config(ROOT / "configs/baseline.yaml")
    seed_everything(config["seed"])
    train, validation = development_splits()
    train_y = train[list(LABELS)].to_numpy(dtype=np.int8)
    val_y = validation[list(LABELS)].to_numpy(dtype=np.int8)
    threshold = config["threshold"]
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    t = perf_counter()
    probabilities = np.zeros(val_y.shape, dtype=np.float64)
    elapsed = perf_counter() - t
    save_result("B0_all_negative", validation, val_y, probabilities,
                {"training_seconds": None, "inference_seconds": elapsed,
                 "peak_vram_mib": None, "total_parameters": 0, "trainable_parameters": 0}, threshold)
    logistic = lambda: LogisticRegression(**config["logistic_regression"], random_state=config["seed"])
    with threadpool_limits(limits=config["cpu_threads"]):
        word = features(config, train, validation, "word")
        fit_classifier("B1_word_lr", logistic(), word, train_y, val_y, validation, threshold)
        # B3 reuses the identical word representation; its standalone cost includes TF-IDF work.
        fit_classifier("B3_word_nb", MultinomialNB(**config["naive_bayes"]), word, train_y, val_y, validation, threshold)
        del word
        char = features(config, train, validation, "char")
        fit_classifier("B2_char_lr", logistic(), char, train_y, val_y, validation, threshold)


if __name__ == "__main__":
    main()
