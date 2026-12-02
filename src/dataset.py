"""Read official training rows and enforce the shared development split."""
import pandas as pd

from src.utils import LABELS, RAW, SPLITS


def official_train():
    frame = pd.read_csv(RAW / "train.csv.gz", dtype={"id": str, "comment_text": str}, keep_default_na=False)
    if not frame.id.is_unique or not frame[list(LABELS)].isin((0, 1)).all().all():
        raise ValueError("Official training rows have duplicate IDs or non-binary labels")
    return frame


def development_splits():
    frame = official_train()
    assignment = pd.read_csv(SPLITS / "assignments.csv", dtype={"id": str, "group_id": str})
    if not assignment.id.is_unique or set(frame.id) != set(assignment.id):
        raise ValueError("Split assignments must cover each official training ID exactly once")
    if set(assignment.split) != {"train", "validation"} or assignment.groupby("group_id").split.nunique().max() != 1:
        raise ValueError("Unexpected split or cross-split exact duplicate group")
    frame = frame.merge(assignment, on="id", how="left", validate="one_to_one", sort=False)
    return tuple(frame[frame.split.eq(split)].reset_index(drop=True) for split in ("train", "validation"))
