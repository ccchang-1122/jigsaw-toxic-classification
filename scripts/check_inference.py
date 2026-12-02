"""Compare 40 fixed validation rows against the standalone inference CLI."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from scripts.evaluate import P_COLS

from src.dataset import development_splits
from src.preprocessing import TOKENIZER
from src.utils import LABELS, OUTPUTS, PROCESSED, ROOT, read_config, read_json, write_json

OUT = OUTPUTS / "textcnn"


def main():
    reference = np.load(OUT / "validation_consistency_reference.npz")
    reference_meta = read_json(OUT / "validation_consistency_metadata.json")
    _, val = development_splits()
    selected = val.set_index("id").loc[reference["ids"]].reset_index()
    with TemporaryDirectory(prefix="jigsaw-inference-") as folder:
        source = Path(folder) / "samples.csv"
        trace = Path(folder) / "independent.npz"
        selected[["id", "comment_text"]].to_csv(source, index=False)
        predictions = Path(folder) / "predictions.csv"
        subprocess.run([sys.executable, "-m", "scripts.inference", str(source), "--trace", str(trace),
                        "--output", str(predictions)], check=True, cwd=ROOT)
        emitted = pd.read_csv(predictions, dtype={"id": str})
        independent = np.load(trace)
        meta = read_json(trace.with_suffix(".json"))
        vocab = read_json(PROCESSED / "vocabulary.json")
        config = read_config(OUT / "training_config.yaml")
        same = {key: bool(np.array_equal(reference[key], independent[key]))
                for key in ("ids", "token_ids", "lengths")}
        same.update({"labels": reference_meta["labels"] == meta["labels"] == list(LABELS),
                     "ground_truth_ordering": bool(np.array_equal(reference["targets"], selected[list(LABELS)].to_numpy())),
                     "vocabulary": meta["vocabulary"] == vocab["tokens"],
                     "preprocessing": meta["preprocessing"] == config["preprocessing"] and meta["tokenizer"] == TOKENIZER,
                     "architecture": meta["model"] == config["model"],
                     "weights": meta["weights_sha256"] == reference_meta["weights_sha256"],
                     "precision": meta["precision"] == read_json(OUT / "cost.json")["precision"],
                     "eval_mode": meta["eval_mode"] and reference_meta["eval_mode"],
                     "inference_mode": meta["evaluation_api"] == reference_meta["evaluation_api"] == "torch.inference_mode"})
        a, b = reference["probabilities"], independent["probabilities"]
        threshold = config["threshold"]
        emitted_probabilities = emitted[P_COLS].to_numpy(dtype=np.float32)
        emitted_predictions = emitted[[f"pred_{label}" for label in LABELS]].to_numpy()
        same.update({"cli_csv_ids": bool(np.array_equal(emitted.id.to_numpy(dtype=str), reference["ids"])),
                     "cli_csv_probabilities_match_trace": bool(np.array_equal(emitted_probabilities, b)),
                     "cli_csv_threshold": meta["threshold"] == threshold})
        disagreement = (a >= threshold) != emitted_predictions
        logit_diff = np.abs(reference["logits"] - independent["logits"])
        prob_diff = np.abs(a - b)
        logit_close = bool(np.allclose(reference["logits"], independent["logits"], atol=0.008, rtol=0.008))
        prob_close = bool(np.allclose(a, b, atol=0.002, rtol=0.002))
        passed = all(same.values()) and logit_close and prob_close and not disagreement.any()
        result = {"status": "PASS" if passed else "FAIL", "samples": len(selected), "checks": same,
                  "max_abs_logit_delta": float(logit_diff.max()), "max_abs_probability_delta": float(prob_diff.max()),
                  "logit_tolerance": {"atol": 0.008, "rtol": 0.008}, "probability_tolerance": {"atol": 0.002, "rtol": 0.002},
                  "logits_close": logit_close, "probabilities_close": prob_close, "threshold": threshold,
                  "prediction_disagreements": int(disagreement.sum()),
                  "probabilities_within_0.002_of_threshold": int((np.abs(a - threshold) <= 0.002).sum()),
                  "threshold_disagreement_details": [
                      {"id": str(reference["ids"][i]), "label": LABELS[j], "dataloader": float(a[i, j]), "cli": float(b[i, j])}
                      for i, j in zip(*np.where(disagreement), strict=True)]}
    write_json(OUT / "inference_consistency.json", result)
    print(result, flush=True)
    if not passed:
        raise SystemExit("Inference consistency check failed; investigate before advancing")


if __name__ == "__main__":
    main()
