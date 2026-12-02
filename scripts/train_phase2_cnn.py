"""Train controlled TextCNN runs and time model-only and complete inference independently."""
import argparse
from itertools import islice
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from scripts.train_textcnn import train_epoch
from src.dataset import development_splits
from src.models.textcnn import build_model
from src.phase2.common import (BASE, CNN_SEQUENCE, LOSSES, OUT, TRUNCATION, checkpoint_path, metrics, relative,
                               run_dir, save_result, target_matrix, validate_predictions)
from src.phase2.input import encode_arrays
from src.phase2.losses import objective
from src.preprocessing import TOKENIZER
from src.textcnn_pipeline import (autocast, encode_texts, evaluate, load_checkpoint, loader, make_optimizer,
                                  precision_for, save_checkpoint, setup_torch, to_device, token_mapping)
from src.utils import LABELS, PROCESSED, ROOT, SPLITS, read_config, read_json, sha256_file, write_json


def encoded(texts, vocab, config):
    strategy = config["preprocessing"].get("strategy", "head")
    if strategy == "head":
        return encode_texts(texts, vocab, config)
    args = (config["model"]["max_seq_len"], strategy, config["preprocessing"]["lowercase"])
    ids, lengths = encode_arrays(texts, token_mapping(vocab), *args)
    return torch.from_numpy(ids), torch.from_numpy(lengths)


def preflight():
    config = read_config(ROOT / "configs/textcnn.yaml")
    setup_torch(config)
    model = build_model(config, config["model"]["vocab_size"]).eval()
    labels = torch.tensor([6, 2, 0], dtype=torch.int32)
    x = torch.tensor([[2, 4, 5, 6, 7, 8], [2, 3, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]], dtype=torch.int32)
    with torch.inference_mode():
        expected = model(x, labels)
        for cap in (64, 128, 256, 512):
            torch.testing.assert_close(model(F.pad(x, (0, cap - x.shape[1])), labels), expected, atol=3e-7, rtol=1e-6)
    write_json(OUT / "audit/padding.json", {"status": "PASS", "caps": [64, 128, 256, 512],
               "cases": ["regular input", "input shorter than every kernel", "all padding"]})


def settings(run, seed):
    config = read_config(ROOT / "configs/textcnn.yaml")
    config["seed"] = seed
    if run in CNN_SEQUENCE:
        config["model"]["max_seq_len"] = int(run.rsplit("-", 1)[-1])
    if run in TRUNCATION:
        config["preprocessing"]["strategy"] = run.removeprefix("A-").lower()
    return config


def run_forward(model, ids, lengths, batch_size, precision, device, host_output):
    results = []
    with torch.inference_mode():
        for offset in range(0, len(ids), batch_size):
            with autocast(precision):
                p = model(ids[offset:offset+batch_size].to(device), lengths[offset:offset+batch_size].to(device)).float().sigmoid()
            results.append(p.cpu() if host_output else p)
        return torch.cat(results)


def timings(model, val, tokens, config, precision, device):
    texts = val.comment_text.tolist()
    ids, lengths = encoded(texts, tokens, config)
    gpu_ids, gpu_lengths = ids.to(device), lengths.to(device)
    size = config.get("phase2", {}).get("microbatch_size", config["training"]["batch_size"])
    run_forward(model, gpu_ids[:size], gpu_lengths[:size], size, precision, device, False)
    torch.cuda.synchronize()
    model_only, e2e = [], []
    for _ in range(3):
        t = perf_counter()
        run_forward(model, gpu_ids, gpu_lengths, size, precision, device, False)
        torch.cuda.synchronize()
        model_only.append(perf_counter() - t)
        t = perf_counter()
        host_ids, host_lengths = encoded(texts, tokens, config)
        run_forward(model, host_ids, host_lengths, size, precision, device, True)
        torch.cuda.synchronize()
        e2e.append(perf_counter() - t)
    return {"inference_model_only_seconds": median(model_only), "inference_end_to_end_seconds": median(e2e),
            "inference_repeats": 3, "inference_scope": "Warm checkpoint; all validation rows. Model-only inputs and scores on GPU; end-to-end includes tokenization, transfer, forward, sigmoid, host output."}


def accumulate_epoch(model, dataloader, opt, criterion, device, precision, microbatch):
    model.train()
    total = torch.zeros((), device=device)
    for batch in dataloader:
        opt.zero_grad(set_to_none=True)
        for begin in range(0, len(batch[0]), microbatch):
            ids, lengths, y = to_device(tuple(part[begin:begin+microbatch] for part in batch), device)
            with autocast(precision):
                loss = criterion(model(ids, lengths), y)
            (loss * (len(ids) / len(batch[0]))).backward()
            total += loss.detach() * len(ids)
        opt.step()
    value = total.item() / len(dataloader.dataset)
    if not np.isfinite(value):
        raise RuntimeError("Nonfinite accumulated training loss")
    return value


def fit(run, seed, microbatch=64):
    started = perf_counter()
    out = run_dir(run, seed)
    cp = checkpoint_path(run, seed)
    out.mkdir(parents=True, exist_ok=True)
    cp.parent.mkdir(parents=True, exist_ok=True)
    config = settings(run, seed)
    config["phase2"] = {"experiment": run, "objective": run if run in LOSSES else "C-BCE",
                        "effective_batch_size": config["training"]["batch_size"], "microbatch_size": microbatch,
                        "headtail_convolution_seam_masked": False}
    device = setup_torch(config)
    precision = precision_for(config, device)
    train, val = development_splits()
    vocab = read_json(PROCESSED / "vocabulary.json")
    split_hash = sha256_file(SPLITS / "assignments.csv")
    if vocab["assignments_sha256"] != split_hash or vocab["tokenizer"] != TOKENIZER or vocab["lowercase"] != config["preprocessing"]["lowercase"]:
        raise ValueError("Phase 1 vocabulary or split does not match")
    tokens = vocab["tokens"]
    sets = []
    for part in (train, val):
        ids, lengths = encoded(part.comment_text.tolist(), tokens, config)
        sets.append(TensorDataset(ids, lengths, torch.from_numpy(target_matrix(part).astype(np.float32))))
    train_data, val_data = sets
    criterion, weights, gamma = objective(config["phase2"]["objective"], target_matrix(train), device)
    config["phase2"].update({"pos_weight": weights, "gamma": gamma})
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    batch_size = config["training"]["batch_size"]
    batches = loader(train_data, batch_size, config, shuffle=True)
    val_batches = loader(val_data, microbatch, config)
    setup_seconds = perf_counter() - started
    model = build_model(config, len(tokens)).to(device)
    opt = make_optimizer(model, config)
    best_auc, peak_allocated, peak_reserved, best_epoch, stalled = -1.0, 0.0, 0.0, 0, 0
    history = []
    t = perf_counter()
    for epoch in range(1, config["training"]["max_epochs"] + 1):
        torch.cuda.reset_peak_memory_stats(device)
        begin = perf_counter()
        train_loss = (train_epoch(model, batches, opt, criterion, device, precision) if microbatch == batch_size
                      else accumulate_epoch(model, batches, opt, criterion, device, precision, microbatch))
        train_seconds = perf_counter() - begin
        val_objective, logits, p, y = evaluate(model, val_batches, criterion, device, precision)
        if not np.isfinite(val_objective) or not np.isfinite(logits).all():
            raise RuntimeError("Nonfinite validation objective or logits")
        evaluation_bce = F.binary_cross_entropy_with_logits(torch.from_numpy(logits), torch.from_numpy(y)).item()
        scores, _ = metrics(y, p)
        auc = scores["macro_roc_auc"]
        if auc is None:
            raise ValueError("Validation Macro ROC-AUC is undefined")
        alloc = torch.cuda.max_memory_allocated(device) / 2**20
        reserve = torch.cuda.max_memory_reserved(device) / 2**20
        peak_allocated, peak_reserved = max(peak_allocated, alloc), max(peak_reserved, reserve)
        history.append({"epoch": epoch, "training_loss": train_loss, "validation_objective": val_objective,
                        "validation_unweighted_bce": evaluation_bce, "training_seconds": train_seconds,
                        "epoch_seconds": perf_counter() - begin, "peak_allocated_mib": alloc, "peak_reserved_mib": reserve,
                        **{f"validation_{key}": scores[key] for key in ("macro_roc_auc", "macro_ap", "macro_f1", "micro_f1")}})
        if auc > best_auc:
            best_auc, best_epoch, stalled = auc, epoch, 0
            save_checkpoint(cp, model, opt, epoch, config, tokens, precision, split_hash, auc)
            best_predictions, best_logits, best_bce = p, logits, evaluation_bce
        else:
            stalled += 1
        save_checkpoint(cp.with_name("last.pt"), model, opt, epoch, config, tokens, precision, split_hash, auc)
        pd.DataFrame(history).to_csv(out / "training_history.csv", index=False)
        print(f"{run} seed={seed} epoch={epoch} AUC={auc:.6f} AP={scores['macro_ap']:.6f} F1={scores['macro_f1']:.6f} peak={alloc:.1f} MiB", flush=True)
        if stalled >= config["training"]["early_stopping_patience"]:
            break
    elapsed = perf_counter() - t
    count = sum(p.numel() for p in model.parameters())
    del opt, model
    torch.cuda.empty_cache()
    model, _ = load_checkpoint(cp, device)
    times = timings(model, val, tokens, config, precision, device)
    np.save(out / "validation_logits.npy", best_logits)
    save_result(out, val, best_predictions, {
        "experiment": run, "kind": "textcnn", "seed": seed, "max_seq_len": config["model"]["max_seq_len"],
        "strategy": config["preprocessing"].get("strategy", "head"), "objective": config["phase2"]["objective"],
        "pos_weight": weights, "gamma": gamma, "checkpoint": relative(cp), "epochs": len(history), "best_epoch": best_epoch,
        "training_seconds": elapsed, "preparation_seconds": setup_seconds, **times, "precision": precision,
        "peak_allocated_mib": peak_allocated, "peak_reserved_mib": peak_reserved, "parameters": count,
        "unweighted_bce_from_logits": best_bce, "training_rows": len(train), "validation_rows": len(val),
        "effective_batch_size": batch_size, "microbatch_size": microbatch, "source": "Phase 2 fit",
        "run_seconds": perf_counter() - started,
    })


def reuse(run):
    out = run_dir(run)
    if (out / "result.json").is_file():
        return
    started = perf_counter()
    phase1, cp = BASE["textcnn"]
    config = read_config(ROOT / "configs/textcnn.yaml")
    device = setup_torch(config)
    _, val = development_splits()
    p = validate_predictions(phase1 / "validation_predictions.csv", val)
    cost = read_json(phase1 / "cost.json")
    model, payload = load_checkpoint(cp, device)
    if payload["config"] != config or payload["split_sha256"] != sha256_file(SPLITS / "assignments.csv"):
        raise ValueError("Phase 1 checkpoint config or split differs")
    times = timings(model, val, payload["vocabulary"], config, payload["precision"], device)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    pd.read_csv(phase1 / "training_history.csv").rename(columns={"validation_loss": "validation_unweighted_bce"}).to_csv(
        out / "training_history.csv", index=False)
    save_result(out, val, p, {"experiment": run, "kind": "textcnn", "seed": 42, "max_seq_len": 128, "strategy": "head",
                "objective": "C-BCE", "pos_weight": [1.0] * len(LABELS), "gamma": None, "checkpoint": relative(cp),
                "epochs": cost["epochs"], "best_epoch": cost["best_epoch"], "training_seconds": cost["training_seconds"],
                "preparation_seconds": cost["data_preparation_seconds"], **times, "precision": cost["precision"],
                "peak_allocated_mib": cost["peak_vram_mib"], "peak_reserved_mib": cost["peak_reserved_mib"],
                "parameters": cost["total_parameters"], "unweighted_bce_from_logits": float(pd.read_csv(phase1 / "training_history.csv")
                    .set_index("epoch").loc[cost["best_epoch"], "validation_loss"]),
                "training_rows": cost["train_rows"], "validation_rows": len(val), "effective_batch_size": cost["batch_size"],
                "microbatch_size": cost["batch_size"], "source": "Phase 1 fit; timing replay", "run_seconds": perf_counter() - started})


def train_run(run, seed):
    out = run_dir(run, seed)
    if (out / "result.json").is_file():
        print(f"Existing completed run: {run} seed={seed}", flush=True)
        return
    if seed == 42 and run in ("A-CNN-128", "C-BCE"):
        reuse(run)
        return
    for size in (64, 32, 16):
        try:
            fit(run, seed, size)
            return
        except torch.cuda.OutOfMemoryError as exc:
            write_json(out / f"oom_microbatch_{size}.json",
                       {"error": str(exc), "microbatch": size, "attempted_recovery": "Restart with smaller microbatch and maintain 64-sample optimizer steps"})
    raise RuntimeError(f"Unable to fit {run}: three CUDA OOM attempts logged")


def reproduce():
    preflight()
    train_run("A-HEAD", 42)
    _, val = development_splits()
    phase1, _ = BASE["textcnn"]
    original = validate_predictions(phase1 / "validation_predictions.csv", val)
    replay = validate_predictions(run_dir("A-HEAD") / "validation_predictions.csv", val)
    same = np.array_equal(original, replay)
    meta = read_json(run_dir("A-HEAD") / "result.json")["meta"]
    scores_a, _ = metrics(target_matrix(val), original)
    scores_b, _ = metrics(target_matrix(val), replay)
    diff = {key: scores_b[key] - scores_a[key] for key in ("macro_roc_auc", "macro_ap", "macro_f1", "micro_f1")}
    passed = all(abs(delta) < 0.001 for delta in diff.values()) and meta["best_epoch"] == 3
    write_json(OUT / "audit/cnn_reproducibility.json", {"status": "PASS" if passed else "FAIL", "rows": len(val),
               "predictions_identical": same, "max_abs_probability_delta": float(np.abs(original - replay).max()),
               "metric_deltas": diff, "tolerance": 0.001, "best_epoch": meta["best_epoch"],
               "rule": "Retrain with identical settings and split; require best epoch match and absolute metric deltas below .001."})
    print(f"Fresh Phase 1 settings: identical probabilities={same}, differences={diff}", flush=True)
    if not passed:
        raise RuntimeError("Baseline reproducibility deviated beyond the recorded tolerance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("reproduce", "length", "truncation", "loss", "single"))
    parser.add_argument("--run")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.stage == "reproduce":
        reproduce()
        return
    if read_json(OUT / "audit/cnn_reproducibility.json")["status"] != "PASS":
        raise RuntimeError("Baseline reproducibility must pass first")
    if args.stage == "single":
        if args.run not in (*CNN_SEQUENCE, *TRUNCATION, *LOSSES):
            parser.error("--run must specify a known TextCNN run")
        train_run(args.run, args.seed)
        return
    for name in {"length": CNN_SEQUENCE, "truncation": TRUNCATION, "loss": LOSSES}[args.stage]:
        train_run(name, 42)


if __name__ == "__main__":
    main()
