"""Independent TextCNN checkpoint inference for original, tail and head-tail inputs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.evaluate import P_COLS
from src.phase2.input import encode_arrays
from src.textcnn_pipeline import autocast, load_checkpoint, token_mapping
from src.utils import LABELS, sha256_file, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    frame = pd.read_csv(args.input_csv, dtype={"id": str, "comment_text": str}, keep_default_na=False)
    if not {"id", "comment_text"}.issubset(frame) or not frame.id.is_unique or frame.empty:
        parser.error("Expected nonempty unique id and comment_text")
    device = torch.device("cuda:0")
    model, payload = load_checkpoint(args.checkpoint, device)
    config = payload["config"]
    strategy = config["preprocessing"].get("strategy", "head")
    ids, lengths = encode_arrays(frame.comment_text.tolist(), token_mapping(payload["vocabulary"]),
                                 config["model"]["max_seq_len"], strategy, config["preprocessing"]["lowercase"])
    batch_size = config.get("phase2", {}).get("microbatch_size", config["training"]["batch_size"])
    raw = []
    with torch.inference_mode():
        for begin in range(0, len(frame), batch_size):
            stop = begin + batch_size
            x = torch.from_numpy(ids[begin:stop]).to(device)
            n = torch.from_numpy(lengths[begin:stop]).to(device)
            with autocast(payload["precision"]):
                raw.append(model(x, n).float().cpu())
    logits = torch.cat(raw)
    probs = logits.sigmoid().numpy()
    output = pd.DataFrame({"id": frame.id})
    output[P_COLS] = probs
    pred_cols = [f"pred_{label}" for label in LABELS]
    output[pred_cols] = (probs >= config["threshold"]).astype(np.int8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    if args.trace:
        np.savez_compressed(args.trace, ids=frame.id.to_numpy(dtype=str), token_ids=ids, lengths=lengths,
                            logits=logits.numpy(), probabilities=probs)
        write_json(args.trace.with_suffix(".json"), {"labels": payload["labels"], "config": config,
                   "file_sha256": sha256_file(args.checkpoint), "weights_sha256": payload["weights_sha256"],
                   "strategy": strategy, "tokenizer": payload["tokenizer"], "precision": payload["precision"],
                   "eval_mode": not model.training, "inference_mode": True})


if __name__ == "__main__":
    main()
