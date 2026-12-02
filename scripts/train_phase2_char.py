"""Run matched character TF-IDF controls sequentially in isolated processes."""
import argparse
from copy import deepcopy
import resource
from statistics import median
import subprocess
import sys
from time import perf_counter
import warnings

import joblib
import numpy as np
import psutil
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from threadpoolctl import threadpool_limits
import yaml

from src.dataset import development_splits
from src.phase2.common import BASE, CHAR_SEQUENCE, OUT, checkpoint_path, relative, run_dir, save_result, target_matrix, validate_predictions
from src.phase2.input import head_text
from src.preprocessing import tokenize
from src.utils import LABELS, ROOT, read_config, read_json


def transform_text(texts, cap):
    return [head_text(text, cap) for text in texts] if cap is not None else texts


def compute(run):
    out = run_dir(run)
    if (out / "result.json").is_file():
        print(f"Existing completed run: {run}", flush=True)
        return
    begin = perf_counter()
    config = deepcopy(read_config(ROOT / "configs/baseline.yaml"))
    cap = None if run.endswith("FULL") else int(run.rsplit("-", 1)[-1])
    train, val = development_splits()
    train_text = train.comment_text.tolist()
    val_text = val.comment_text.tolist()
    y_train = target_matrix(train)
    out.mkdir(parents=True, exist_ok=True)
    swap_start = psutil.swap_memory().used
    if psutil.virtual_memory().available < 2 * 2**30:
        raise MemoryError("Less than 2 GiB RAM available at sparse fit preflight")
    with threadpool_limits(limits=config["cpu_threads"]):
        if cap is None:
            source, cp = BASE["char_lr"]
            payload = joblib.load(cp)
            if tuple(payload["labels"]) != LABELS or payload["threshold"] != config["threshold"]:
                raise ValueError("Phase 1 label order or threshold mismatch")
            vectorizer, model = payload["vectorizer"], payload["model"]
            costs = read_json(source / "cost.json")
            training_seconds = costs["training_seconds"]
            nonzero = costs["training_nonzero"]
            prep = 0.0
            train_warnings = costs["warnings"]
        else:
            t = perf_counter()
            trimmed = transform_text(train_text, cap)
            prep = perf_counter() - t
            params = {**config["char"], "ngram_range": tuple(config["char"]["ngram_range"])}
            vectorizer = TfidfVectorizer(**params, dtype=np.float64)
            model = OneVsRestClassifier(LogisticRegression(**config["logistic_regression"],
                                       random_state=config["seed"]), n_jobs=1)
            t = perf_counter()
            train_x = vectorizer.fit_transform(trimmed)
            if not sparse.isspmatrix_csr(train_x):
                raise ValueError("Sparse CSR feature representation required")
            nonzero = train_x.nnz
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(train_x, y_train)
            train_warnings = [str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)]
            training_seconds = perf_counter() - t + prep
            del train_x, trimmed
            cp = checkpoint_path(run, suffix=".joblib")
            cp.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({"vectorizer": vectorizer, "model": model, "labels": LABELS, "threshold": config["threshold"],
                         "max_seq_len": cap, "strategy": "head", "seed": config["seed"]}, cp, compress=3)

        truncated_val = transform_text(val_text, cap)
        if cap is not None:
            for original, trimmed in zip(val_text, truncated_val, strict=True):
                if not original.startswith(trimmed) or tokenize(trimmed) != tokenize(original)[:cap]:
                    raise ValueError("Character prefix differs from the original TextCNN token range")
        matrix = vectorizer.transform(truncated_val)
        if not sparse.isspmatrix_csr(matrix):
            raise ValueError("Expected sparse validation matrix")
        p = model.predict_proba(matrix)
        if cap is None:
            cached = validate_predictions(source / "validation_predictions.csv", val)
            np.testing.assert_allclose(p, cached, atol=1e-12, rtol=0)
        model_only, e2e = [], []
        for _ in range(3):
            t = perf_counter()
            model.predict_proba(matrix)
            model_only.append(perf_counter() - t)
            t = perf_counter()
            model.predict_proba(vectorizer.transform(transform_text(val_text, cap)))
            e2e.append(perf_counter() - t)
    count = sum(binary.coef_.size + binary.intercept_.size for binary in model.estimators_)
    config["phase2"] = {"experiment": run, "max_seq_len": cap, "strategy": "head" if cap is not None else "full",
                        "cutoff": "Original text prefix through final retained tokenizer match end; unchanged when untruncated."}
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    save_result(out, val, p, {"experiment": run, "kind": "char_lr", "seed": 42, "max_seq_len": cap,
                "strategy": config["phase2"]["strategy"], "checkpoint": relative(cp), "epochs": None, "best_epoch": None,
                "training_seconds": training_seconds, "text_substring_preparation_seconds": prep,
                "inference_model_only_seconds": median(model_only), "inference_end_to_end_seconds": median(e2e),
                "inference_repeats": 3, "inference_scope": "Warm classifier, all validation rows. Model-only uses CSR; end-to-end includes original-text offset cutoff, TF-IDF and classifier probabilities.",
                "peak_allocated_mib": None, "peak_reserved_mib": None, "parameters": count, "training_nonzero": nonzero,
                "training_rows": len(train), "validation_rows": len(val), "warnings": train_warnings,
                "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                "delta_host_swap_mib": (psutil.swap_memory().used - swap_start) / 2**20,
                "source": "Phase 1 fit; timing replay" if cap is None else "Phase 2 fit", "run_seconds": perf_counter() - begin})
    print(f"{run}: nnz={nonzero:,}, training {training_seconds:.2f}s, peak RSS "
          f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MiB", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", choices=CHAR_SEQUENCE)
    args = parser.parse_args()
    if not (run_dir("A-CNN-512") / "result.json").is_file():
        raise RuntimeError("Run the sequence length TextCNN controls first")
    if args.run:
        compute(args.run)
        return
    for name in CHAR_SEQUENCE:
        logfile = OUT / "logs" / f"{name}.log"
        logfile.parent.mkdir(parents=True, exist_ok=True)
        with logfile.open("a") as output:
            command = [sys.executable, "-u", "-m", "scripts.train_phase2_char", "--run", name]
            proc = subprocess.run(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, timeout=900)
        if proc.returncode:
            raise RuntimeError(f"{name} failed with exit {proc.returncode}; see {logfile}")
        print(f"{name} completed; {logfile.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
