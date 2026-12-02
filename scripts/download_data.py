"""Download the pinned source files verbatim and audit them without fitting anything."""
import argparse
import os
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_url

from src.utils import DATASET, LABELS, OUTPUTS, RAW, RAW_FILES, REVISION, read_json, sha256_file, write_json


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if (manifest["repo"], manifest["revision"]) != (DATASET, REVISION):
            raise ValueError("Existing raw manifest is for a different source revision")
        for name in RAW_FILES:
            if sha256_file(RAW / name) != manifest["sha256"][name]:
                raise ValueError(f"Raw file checksum changed: {name}")
        return manifest

    info = HfApi().dataset_info(DATASET, revision=REVISION, files_metadata=True)
    files = {item.rfilename: item for item in info.siblings}
    hashes = {}
    for name in RAW_FILES:
        target = RAW / name
        if target.exists():
            if not files[name].lfs or sha256_file(target) != files[name].lfs.sha256:
                raise FileExistsError(f"Unverified existing file; preserved: {target}")
        else:
            tmp = RAW / (name + ".part")
            try:
                with urlopen(hf_hub_url(DATASET, name, repo_type="dataset", revision=REVISION), timeout=90) as remote:
                    with tmp.open("wb") as dst:
                        while chunk := remote.read(1 << 20):
                            dst.write(chunk)
                if tmp.stat().st_size != files[name].size:
                    raise ValueError(f"Incorrect download size: {name}")
                if files[name].lfs and sha256_file(tmp) != files[name].lfs.sha256:
                    raise ValueError(f"Incorrect source hash: {name}")
                os.link(tmp, target)
            finally:
                tmp.unlink(missing_ok=True)
        hashes[name] = sha256_file(target)
        print(f"Verified source bytes: {name}", flush=True)
    manifest = {"repo": DATASET, "revision": REVISION, "sha256": hashes}
    write_json(manifest_path, manifest)
    return manifest


def read_raw(name):
    # Keep text such as the literal string "NA"; only an actually empty field is missing text.
    return pd.read_csv(RAW / name, dtype={"id": "string", "comment_text": "string"}, keep_default_na=False)


def verify(manifest):
    frames = {file: read_raw(file) for file in RAW_FILES}
    train, test, labels = (frames[name] for name in RAW_FILES)
    expected = ({"id", "comment_text", *LABELS}, {"id", "comment_text"}, {"id", *LABELS})
    details = {}
    problems = []
    for (name, frame), columns in zip(frames.items(), expected, strict=True):
        record = {"rows": len(frame), "schema": {col: str(dtype) for col, dtype in frame.dtypes.items()}}
        details[name] = record
        if set(frame.columns) != columns:
            problems.append(f"{name}: unexpected columns")
            continue
        record["duplicate_ids"] = int(frame.id.duplicated().sum())
        record["missing_ids"] = int(frame.id.str.strip().eq("").sum() + frame.id.isna().sum())
        if record["duplicate_ids"] or record["missing_ids"]:
            problems.append(f"{name}: IDs are not unique and populated")
        if "comment_text" in frame:
            text = frame.comment_text.fillna("")
            record["missing_or_empty_fields"] = int(text.eq("").sum())
            record["blank_including_whitespace"] = int(text.str.strip().eq("").sum())
            record["text_with_replacement_character"] = int(text.str.contains("\uFFFD", regex=False).sum())
            record["text_with_control_character"] = int(text.str.contains(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", regex=True).sum())
        if column_labels := [label for label in LABELS if label in frame]:
            values = frame[column_labels].apply(pd.to_numeric, errors="coerce")
            record["labels"] = {
                label: {"zero": int(values[label].eq(0).sum()), "one": int(values[label].eq(1).sum()),
                        "minus_one": int(values[label].eq(-1).sum()), "missing_or_non_numeric": int(values[label].isna().sum()),
                        "other_invalid": int((values[label].notna() & ~values[label].isin([0, 1, -1])).sum())}
                for label in column_labels
            }
            binary = values.isin((0, 1)).all(axis=1)
            sentinel = values.eq(-1).all(axis=1)
            record["binary_label_rows"] = int(binary.sum())
            record["all_minus_one_rows"] = int(sentinel.sum())
            record["other_invalid_label_rows"] = int((~binary & ~sentinel).sum())
            if (name == RAW_FILES[0] and not binary.all()) or record["other_invalid_label_rows"]:
                problems.append(f"{name}: unexpected invalid labels")
    report = {**manifest, "files": details, "problems": problems}
    if not problems:
        test_ids, label_ids = set(test.id), set(labels.id)
        report["test_label_id_match"] = test_ids == label_ids
        report["train_test_id_overlap"] = len(set(train.id) & test_ids)
        if not report["test_label_id_match"] or report["train_test_id_overlap"]:
            problems.append("Unexpected test label alignment or train/test ID overlap")
        overlap = set(train.comment_text) & set(test.comment_text)
        test_match = test.comment_text.isin(overlap)
        annotated_ids = set(labels.loc[labels[list(LABELS)].isin([0, 1]).all(axis=1), "id"])
        report["cross_official_exact"] = {
            "distinct_texts": len(overlap), "train_rows": int(train.comment_text.isin(overlap).sum()),
            "test_rows": int(test_match.sum()), "labelled_test_rows": int((test_match & test.id.isin(annotated_ids)).sum()),
        }
        report["dataset_identity"] = (
            "Pinned Jigsaw Toxic Comment Classification mirror; train contains all six expected labels "
            "and the test set has a separate ID-aligned label file."
        )
    write_json(OUTPUTS / "eda/dataset_verification.json", report)
    if problems:
        raise ValueError(f"Dataset discrepancies: {problems}")
    print({name: {"rows": item["rows"], "binary_label_rows": item.get("binary_label_rows"),
                  "all_minus_one_rows": item.get("all_minus_one_rows"),
                  "blank": item.get("blank_including_whitespace")} for name, item in details.items()})
    print("Cross-official exact overlap:", report["cross_official_exact"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    verify(read_json(RAW / "manifest.json") if args.verify_only else download())


if __name__ == "__main__":
    main()
