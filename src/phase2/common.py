"""Phase 2 artifact locations and shared validation guards."""
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.evaluate import P_COLS, predictions_table
from src.metrics import classification_metrics
from src.utils import CHECKPOINTS, LABELS, OUTPUTS, ROOT, SPLITS, read_json, sha256_file, write_json

OUT = OUTPUTS / "phase2"
WEIGHTS = CHECKPOINTS / "phase2"
BASE = {
    "word_lr": (OUTPUTS / "baselines/B1_word_lr", CHECKPOINTS / "B1_word_lr.joblib"),
    "char_lr": (OUTPUTS / "baselines/B2_char_lr", CHECKPOINTS / "B2_char_lr.joblib"),
    "textcnn": (OUTPUTS / "textcnn", CHECKPOINTS / "best_model.pt"),
}
CNN_SEQUENCE = ("A-CNN-064", "A-CNN-128", "A-CNN-256", "A-CNN-512")
CHAR_SEQUENCE = ("A-CHAR-064", "A-CHAR-128", "A-CHAR-256", "A-CHAR-512", "A-CHAR-FULL")
TRUNCATION = ("A-HEAD", "A-TAIL", "A-HEADTAIL")
LOSSES = ("C-BCE", "C-WBCE-SQRT", "C-WBCE-CLIP", "C-WBCE-FULL", "C-FOCAL-1", "C-FOCAL-2")
RARE = ("severe_toxic", "threat", "identity_hate")


def run_dir(name, seed=42):
    return OUT / "runs" / name / f"seed-{seed}"


def checkpoint_path(name, seed=42, suffix=".pt"):
    return WEIGHTS / name / f"seed-{seed}" / f"best{suffix}"


def target_matrix(frame):
    return frame[list(LABELS)].to_numpy(dtype=np.int8)


def validate_predictions(path, validation):
    frame = pd.read_csv(path, dtype={"id": str})
    if list(frame.columns) != ["id", *LABELS, *P_COLS] or not frame.id.is_unique or set(frame.id) != set(validation.id):
        raise ValueError(f"Unexpected prediction schema or IDs: {path}")
    frame = frame.set_index("id").loc[validation.id]
    probabilities = frame[P_COLS].to_numpy(dtype=np.float64)
    if not np.array_equal(frame[list(LABELS)].to_numpy(), target_matrix(validation)):
        raise ValueError(f"Validation label mismatch: {path}")
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError(f"Invalid probabilities: {path}")
    return probabilities


def metrics(y, p, threshold=0.5):
    overall, per = classification_metrics(y, p, threshold)
    for row in per:
        denom = row["negative_support"]
        row["fpr"] = row["fp"] / denom if denom else None
    return overall, per


def save_result(out, validation, probabilities, meta):
    out.mkdir(parents=True, exist_ok=True)
    y = target_matrix(validation)
    overall, per = metrics(y, probabilities)
    predictions_table(validation.id, y, probabilities).to_csv(out / "validation_predictions.csv", index=False)
    pd.DataFrame(per).to_csv(out / "per_label.csv", index=False)
    write_json(out / "result.json", {"meta": {**meta, "split_sha256": sha256_file(SPLITS / "assignments.csv")},
                                     "overall": overall, "per_label": per})


def results(name, seed=42):
    return read_json(run_dir(name, seed) / "result.json")


def relative(path: Path):
    return str(path.relative_to(ROOT))
