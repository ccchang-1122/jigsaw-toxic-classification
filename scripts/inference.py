"""Run standalone TextCNN inference from a local checkpoint and CSV."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.evaluate import P_COLS
from src.textcnn_pipeline import autocast, encode_texts, load_checkpoint
from src.utils import CHECKPOINTS, LABELS, write_json


def infer(frame, checkpoint, device):
    model, payload = load_checkpoint(checkpoint, device)
    config = payload["config"]
    token_ids, lengths = encode_texts(frame.comment_text.tolist(), payload["vocabulary"], config)
    size = config["training"]["batch_size"]
    logits = []
    with torch.inference_mode():
        for start in range(0, len(frame), size):
            with autocast(payload["precision"]):
                raw = model(token_ids[start:start + size].to(device), lengths[start:start + size].to(device))
            logits.append(raw.float().cpu())
    raw = torch.cat(logits)
    probs = raw.sigmoid().numpy()
    result = pd.DataFrame({"id": frame.id})
    result[P_COLS] = probs
    result[[f"pred_{label}" for label in LABELS]] = (probs >= config["threshold"]).astype(np.int8)
    arrays = {"ids": frame.id.to_numpy(dtype=str), "token_ids": token_ids.numpy(), "lengths": lengths.numpy(),
              "logits": raw.numpy(), "probabilities": probs}
    meta = {"weights_sha256": payload["weights_sha256"], "labels": payload["labels"], "eval_mode": not model.training,
            "evaluation_api": "torch.inference_mode", "precision": payload["precision"], "tokenizer": payload["tokenizer"],
            "vocabulary": payload["vocabulary"], "model": config["model"], "preprocessing": config["preprocessing"],
            "threshold": config["threshold"]}
    return result, arrays, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Local CSV with id and comment_text")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINTS / "best_model.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path, help="Optional local NPZ for inference consistency diagnostics")
    args = parser.parse_args()
    frame = pd.read_csv(args.input, dtype={"id": str, "comment_text": str}, keep_default_na=False)
    if not {"id", "comment_text"} <= set(frame.columns) or not frame.id.is_unique or frame.empty:
        parser.error("Input must contain unique id and comment_text columns and at least one row")
    device = torch.device("cuda:0")
    result, arrays, meta = infer(frame, args.checkpoint, device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    if args.trace:
        np.savez_compressed(args.trace, **arrays)
        write_json(args.trace.with_suffix(".json"), meta)


if __name__ == "__main__":
    main()
