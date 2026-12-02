"""Shared paths, configuration, and stable output formats."""
from pathlib import Path
import hashlib
import json
import random

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"
SPLITS = ROOT / "data/splits"
OUTPUTS = ROOT / "outputs"
CHECKPOINTS = ROOT / "checkpoints"
LABELS = ("toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate")
SEED = 42
DATASET = "peu123/Jigsaw-Toxic-Comments"
REVISION = "1660822c99da5227885af8ba3c72b3e7ca592359"
RAW_FILES = ("train.csv.gz", "test.csv.gz", "test_labels.csv.gz")


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_config(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def sha256_file(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
