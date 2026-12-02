"""Train V1 on the full shared train split and select by validation macro ROC-AUC."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml

from scripts.evaluate import predictions_table, write_evaluation
from src.metrics import classification_metrics
from src.models.textcnn import build_model
from src.textcnn_pipeline import (evaluate, load_data, loader, make_optimizer, precision_for,
                                  save_checkpoint, setup_torch, train_step)
from src.utils import CHECKPOINTS, LABELS, OUTPUTS, ROOT, read_config, read_json, write_json

OUT = OUTPUTS / "textcnn"


def train_epoch(model, dataloader, optimizer, criterion, device, precision):
    model.train()
    weighted_loss = torch.zeros((), device=device)
    for batch in dataloader:
        loss = train_step(model, batch, optimizer, criterion, device, precision)
        weighted_loss += loss * len(batch[0])
    value = weighted_loss.item() / len(dataloader.dataset)
    if not np.isfinite(value):
        raise RuntimeError("Non-finite training loss")
    return value


def record_inference_reference(model, config, val, dataset, logits, probabilities, weight_hash):
    rng = np.random.default_rng(config["seed"])
    positions = np.sort(rng.choice(len(val), 40, replace=False))
    token_ids, lengths, targets = dataset.tensors
    np.savez_compressed(OUT / "validation_consistency_reference.npz",
                        ids=val.id.iloc[positions].to_numpy(dtype=str),
                        token_ids=token_ids[positions].numpy(), lengths=lengths[positions].numpy(),
                        targets=targets[positions].numpy(), logits=logits[positions], probabilities=probabilities[positions])
    write_json(OUT / "validation_consistency_metadata.json",
               {"weights_sha256": weight_hash, "labels": list(LABELS), "eval_mode": not model.training,
                "evaluation_api": "torch.inference_mode", "sample_seed": config["seed"], "samples": len(positions)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/textcnn.yaml")
    args = parser.parse_args()
    config = read_config(args.config)
    training = config["training"]
    required = {model: OUTPUTS / "baselines" / model / "metrics.json"
                for model in ("B0_all_negative", "B1_word_lr", "B2_char_lr", "B3_word_nb")}
    if not all(path.is_file() for path in required.values()):
        raise RuntimeError("Complete all four baselines before formal TextCNN training")
    for check in ("smoke_test.json", "tiny_overfit.json"):
        if read_json(OUT / check)["status"] != "PASS":
            raise RuntimeError(f"Prerequisite did not pass: {check}")
    selection = read_json(OUT / "benchmark_selection.json")
    if selection["selected_batch_size"] != training["batch_size"]:
        raise ValueError("Training batch size has not passed the benchmark")

    OUT.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    (OUT / "training_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    device = setup_torch(config)
    precision = precision_for(config, device)
    preparation_started = perf_counter()
    _, val, dataset, valset, tokens, split_hash = load_data(config)
    if selection["split_sha256"] != split_hash:
        raise ValueError("Training and benchmark split hashes differ")
    for model_name, metrics_path in required.items():
        if read_json(metrics_path.parent / "cost.json")["split_sha256"] != split_hash:
            raise ValueError(f"Baseline used a different split: {model_name}")
    train_loader = loader(dataset, training["batch_size"], config, shuffle=True)
    val_loader = loader(valset, training["batch_size"], config)
    prep_seconds = perf_counter() - preparation_started
    model = build_model(config, len(tokens)).to(device)
    optimizer = make_optimizer(model, config)
    criterion = torch.nn.BCEWithLogitsLoss()
    best_auc, best_epoch, no_improvement = -np.inf, 0, 0
    history, label_history = [], []
    start_training = perf_counter()
    for epoch in range(1, training["max_epochs"] + 1):
        torch.cuda.reset_peak_memory_stats(device)
        begin = perf_counter()
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, precision)
        train_time = perf_counter() - begin
        begin_val = perf_counter()
        val_loss, logits, probabilities, targets = evaluate(model, val_loader, criterion, device, precision)
        torch.cuda.synchronize()
        val_time = perf_counter() - begin_val
        metrics, per_label = classification_metrics(targets, probabilities, config["threshold"])
        auc = metrics["macro_roc_auc"]
        if auc is None:
            raise ValueError("Validation macro ROC-AUC is undefined; check the fixed split")
        row = {"epoch": epoch, "training_loss": train_loss, "validation_loss": val_loss,
               **{f"validation_{key}": value for key, value in metrics.items() if key not in ("rows", "threshold")},
               "learning_rate": optimizer.param_groups[0]["lr"], "training_seconds": train_time,
               "validation_seconds": val_time, "training_samples_per_s": len(dataset) / train_time,
               "epoch_seconds": perf_counter() - begin,
               "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
               "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20}
        history.append(row)
        label_history.extend({"epoch": epoch, **item} for item in per_label)
        if auc > best_auc:
            best_auc, best_epoch, no_improvement = auc, epoch, 0
            weight_hash = save_checkpoint(CHECKPOINTS / "best_model.pt", model, optimizer, epoch,
                                          config, tokens, precision, split_hash, auc)
            predictions = predictions_table(val.id, targets, probabilities)
            predictions.to_csv(OUT / "validation_predictions.csv", index=False)
            record_inference_reference(model, config, val, valset, logits, probabilities, weight_hash)
        else:
            no_improvement += 1
        save_checkpoint(CHECKPOINTS / "last_model.pt", model, optimizer, epoch, config, tokens, precision, split_hash, auc)
        pd.DataFrame(history).to_csv(OUT / "training_history.csv", index=False)
        pd.DataFrame(label_history).to_csv(OUT / "per_epoch_per_label.csv", index=False)
        print(f"Epoch {epoch:02d}: loss {train_loss:.5f}/{val_loss:.5f}; AUC {auc:.6f}; "
              f"AP {metrics['macro_ap']:.6f}; F1 {metrics['macro_f1']:.6f}; {row['epoch_seconds']:.1f}s; "
              f"{row['peak_allocated_mib']:.0f} MiB allocated; best {best_epoch}; no improvement {no_improvement}", flush=True)
        if no_improvement >= training["early_stopping_patience"]:
            break

    elapsed = perf_counter() - start_training
    predictions = pd.read_csv(OUT / "validation_predictions.csv", dtype={"id": str})
    write_evaluation(predictions, OUT, config["threshold"])
    picked = history[best_epoch - 1]
    write_json(OUT / "cost.json", {"training_seconds": elapsed, "data_preparation_seconds": prep_seconds,
               "inference_seconds": picked["validation_seconds"], "epochs": len(history), "best_epoch": best_epoch,
               "stopped_early": len(history) < training["max_epochs"], "batch_size": training["batch_size"],
               "peak_vram_mib": max(row["peak_allocated_mib"] for row in history),
               "peak_reserved_mib": max(row["peak_reserved_mib"] for row in history),
               "total_parameters": sum(p.numel() for p in model.parameters()),
               "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
               "train_rows": len(dataset), "validation_rows": len(val), "selected_validation_roc_auc": best_auc,
               "precision": precision, "split_sha256": split_hash,
               "timing_definition": "Epoch loop includes validation, metrics and checkpoint writes. "
               "Best-epoch inference time includes validation loading, model forward and BCE on pre-encoded tokens."})


if __name__ == "__main__":
    main()
