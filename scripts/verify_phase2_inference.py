"""Compare independent checkpoint CLI output to each run's saved validation logits."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from scripts.evaluate import P_COLS
from scripts.train_phase2_cnn import encoded
from src.dataset import development_splits
from src.phase2.common import CNN_SEQUENCE, LOSSES, OUT, TRUNCATION, results, run_dir, validate_predictions
from src.preprocessing import TOKENIZER
from src.utils import LABELS, OUTPUTS, PROCESSED, ROOT, read_json, sha256_file, write_json

DEST = OUT / "inference"


def check(name, seed, val, positions, source, folder, historical, vocabulary):
    out = run_dir(name, seed)
    result = results(name, seed)
    cp = ROOT / result["meta"]["checkpoint"]
    payload = torch.load(cp, map_location="cpu", weights_only=True)
    config = payload["config"]
    raw = out / "validation_logits.npy"
    reference_prob = validate_predictions(out / "validation_predictions.csv", val)[positions].astype(np.float32)
    chosen = val.iloc[positions]
    sample_ids = chosen.id.to_numpy(dtype=str)
    if raw.exists():
        reference_logits = np.load(raw)[positions]
        token_ids, lengths = encoded(chosen.comment_text.tolist(), vocabulary, config)
        expected_tokens, expected_lengths = token_ids.numpy(), lengths.numpy()
    else:
        if not np.array_equal(historical["ids"], sample_ids):
            raise ValueError("Reference IDs differ from historical inference audit")
        reference_logits = historical["logits"]
        expected_tokens, expected_lengths = historical["token_ids"], historical["lengths"]
    pred_path = folder / "predictions.csv"
    trace_path = folder / "trace.npz"
    subprocess.run([sys.executable, "-m", "scripts.infer_phase2", str(source), "--checkpoint", str(cp),
                    "--output", str(pred_path), "--trace", str(trace_path)], cwd=ROOT, check=True, timeout=60)
    meta = read_json(trace_path.with_suffix(".json"))
    emitted = pd.read_csv(pred_path, dtype={"id": str})
    probability_csv = emitted[P_COLS].to_numpy(dtype=np.float32)
    decision_csv = emitted[[f"pred_{label}" for label in LABELS]].to_numpy(dtype=bool)
    with np.load(trace_path) as trace:
        logit_error = np.abs(reference_logits - trace["logits"])
        prob_error = np.abs(reference_prob - probability_csv)
        expected_pred = reference_prob >= config["threshold"]
        checks = {
            "id_order": np.array_equal(trace["ids"], sample_ids) and np.array_equal(emitted.id, sample_ids),
            "token_ids": np.array_equal(trace["token_ids"], expected_tokens),
            "lengths": np.array_equal(trace["lengths"], expected_lengths),
            "labels": meta["labels"] == list(LABELS) == payload["labels"],
            "weights_fingerprint": meta["file_sha256"] == sha256_file(cp) and meta["weights_sha256"] == payload["weights_sha256"],
            "architecture_and_strategy": meta["config"] == config and meta["strategy"] == result["meta"]["strategy"],
            "precision_and_eval_mode": meta["precision"] == result["meta"]["precision"] and meta["eval_mode"] and meta["inference_mode"],
            "tokenizer_and_vocabulary": meta["tokenizer"] == TOKENIZER and payload["vocabulary"] == vocabulary,
            "csv_probs_match_trace": np.array_equal(probability_csv, trace["probabilities"]),
            "logits_numerically_equal": np.allclose(reference_logits, trace["logits"], atol=.008, rtol=.008),
            "probs_numerically_equal": np.allclose(reference_prob, probability_csv, atol=.002, rtol=.002),
            "predictions_equal": np.array_equal(decision_csv, expected_pred),
        }
    checks = {key: bool(value) for key, value in checks.items()}
    return {"experiment": name, "seed": seed, "checkpoint": str(cp.relative_to(ROOT)), "samples": len(chosen),
            "max_abs_logit_delta": float(logit_error.max()), "max_abs_probability_delta": float(prob_error.max()),
            "prediction_mismatches": int((decision_csv != expected_pred).sum()),
            "near_threshold_decisions": int((np.abs(reference_prob-.5) <= .002).sum()),
            "status": "PASS" if all(checks.values()) else "FAIL", **checks}


def main():
    start = perf_counter()
    DEST.mkdir(parents=True, exist_ok=True)
    _, val = development_splits()
    tokens = read_json(PROCESSED / "vocabulary.json")["tokens"]
    positions = np.sort(np.random.default_rng(42).choice(len(val), 40, replace=False))
    reps = read_json(OUT / "repeated_seeds/selection.json")
    pairs = [(name, 42) for name in (*CNN_SEQUENCE, *TRUNCATION, *LOSSES)]
    for name in (reps["original"], reps["selected_length"], reps["selected_loss"]):
        pairs.extend((name, seed) for seed in (123, 2026))
    rows = []
    with np.load(OUTPUTS / "textcnn/validation_consistency_reference.npz") as historical:
        with TemporaryDirectory(prefix="jigsaw-phase2-infer-") as tmp:
            folder = Path(tmp)
            source = folder / "input.csv"
            val.iloc[positions][["id", "comment_text"]].to_csv(source, index=False)
            for name, seed in pairs:
                row = check(name, seed, val, positions, source, folder, historical, tokens)
                rows.append(row)
                pd.DataFrame(rows).to_csv(DEST / "consistency.csv", index=False)
                print(f"{name} seed {seed}: {row['status']}; logits max delta {row['max_abs_logit_delta']:.6g}", flush=True)
    errors = [f"{row['experiment']}/seed-{row['seed']}" for row in rows if row["status"] != "PASS"]
    write_json(DEST / "verification.json", {"status": "FAIL" if errors else "PASS", "rows": len(rows), "seconds": perf_counter() - start,
               "samples_per_run": len(positions), "mismatched_runs": errors,
               "raw_logit_tolerance": {"rtol": .008, "atol": .008},
               "probability_tolerance": {"rtol": .002, "atol": .002}})
    if errors:
        raise RuntimeError(f"Inference mismatches: {errors}")


if __name__ == "__main__":
    main()
