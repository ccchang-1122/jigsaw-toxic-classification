"""Run TextCNN smoke, tiny-set overfit and synchronized GPU benchmarks."""
from itertools import islice
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Subset

from src.models.textcnn import build_model
from src.textcnn_pipeline import (autocast, evaluate, load_data, loader, make_optimizer, precision_for,
                                  setup_torch, to_device, train_step)
from src.utils import LABELS, OUTPUTS, ROOT, read_config, write_json

OUT = OUTPUTS / "textcnn"


def mib(n):
    return n / 2**20


def smoke(config, train, dataset, model, device, precision):
    batch = next(iter(loader(dataset, config["training"]["batch_size"], config)))
    ids, lengths, targets = to_device(batch, device)
    expected = train.iloc[:len(ids)][list(LABELS)].to_numpy(dtype=np.float32)
    if (ids.shape != (len(ids), config["model"]["max_seq_len"]) or targets.shape != (len(ids), len(LABELS))
            or targets.dtype != torch.float32 or not np.array_equal(targets.cpu().numpy(), expected)
            or not bool((ids[torch.arange(ids.shape[1], device=device)[None, :] >= lengths[:, None]] == 0).all())):
        raise ValueError("DataLoader shape, padding, or label mapping mismatch")
    optimizer = make_optimizer(model, config)
    with autocast(precision):
        logits = model(ids, lengths)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
    if logits.shape != targets.shape or not bool(torch.isfinite(logits).all()) or not bool(torch.isfinite(loss)):
        raise ValueError("Invalid logits or loss")
    loss.backward()
    trainable = {name: param for name, param in model.named_parameters() if param.requires_grad}
    before = {name: param.detach().clone() for name, param in trainable.items()}
    gradients = {}
    for name, param in trainable.items():
        if param.grad is None or not bool(torch.isfinite(param.grad).all()) or not bool(param.grad.ne(0).any()):
            raise ValueError(f"Missing, nonfinite or zero gradient: {name}")
        gradients[name] = float(torch.linalg.vector_norm(param.grad).item())
    optimizer.step()
    torch.cuda.synchronize()
    updates = {name: not torch.equal(param.detach(), before[name]) for name, param in trainable.items()}
    if not all(updates.values()) or not bool(model.embedding.weight[0].eq(0).all()):
        raise ValueError("Parameter update or fixed padding embedding check failed")
    write_json(OUT / "smoke_test.json", {"status": "PASS", "logits_shape": list(logits.shape),
               "targets_shape": list(targets.shape), "target_dtype": str(targets.dtype), "labels": list(LABELS),
               "loss": float(loss.item()), "gradient_norms": gradients, "parameter_tensor_updated": updates,
               "precision": precision, "padding_embedding_remains_zero": True})
    print(f"Smoke PASS: loss={loss.item():.5f}, {len(updates)} parameter tensors updated.", flush=True)


def tiny_test(config, train, dataset, model, criterion, device, precision):
    count = config["benchmark"]["tiny_samples"]
    steps = config["benchmark"]["tiny_steps"]
    labels = train[list(LABELS)].to_numpy(dtype=bool)
    rng = np.random.default_rng(config["seed"])
    picked = set()
    # Keep a few positives for every label; this is a learning check, not a representative sample.
    for positives in labels.T:
        choices = np.flatnonzero(positives)
        picked.update(rng.choice(choices, min(8, len(choices)), replace=False).tolist())
    available = np.setdiff1d(np.arange(len(train)), list(picked))
    selected = sorted(picked | set(rng.choice(available, count - len(picked), replace=False).tolist()))
    subset = Subset(dataset, selected)
    eval_loader = loader(subset, config["training"]["batch_size"], config)
    shuffled = loader(subset, config["training"]["batch_size"], config, shuffle=True)
    optimizer = make_optimizer(model, config)
    before = evaluate(model, eval_loader, criterion, device, precision)
    model.train()
    step = 0
    while step < steps:
        for batch in islice(shuffled, steps - step):
            train_step(model, batch, optimizer, criterion, device, precision)
            step += 1
    after = evaluate(model, eval_loader, criterion, device, precision)
    bce_before, _, p_before, y = before
    bce_after, _, p_after, _ = after
    def subset_accuracy(p):
        return float(((p >= config["threshold"]) == y).all(axis=1).mean())
    passed = bce_after < 0.35 * bce_before and subset_accuracy(p_after) >= 0.9
    write_json(OUT / "tiny_overfit.json", {"status": "PASS" if passed else "FAIL", "samples": count, "steps": steps,
               "loss_before": bce_before, "loss_after": bce_after,
               "subset_accuracy_before": subset_accuracy(p_before), "subset_accuracy_after": subset_accuracy(p_after),
               "positive_support": dict(zip(LABELS, map(int, y.sum(axis=0)), strict=True)),
               "pass_criterion": "Final BCE < 35% of initial BCE and final subset accuracy >= 0.90", "precision": precision})
    pd.DataFrame({"id": train.id.iloc[selected]}).to_csv(OUT / "tiny_sample_ids.csv", index=False)
    print(f"Tiny set check {'PASS' if passed else 'FAIL'}: BCE {bce_before:.5f} -> {bce_after:.5f}; subset accuracy {subset_accuracy(p_after):.3f}", flush=True)
    if not passed:
        raise RuntimeError("Tiny-set overfit check failed; formal training must stop")


def measure_one(config, dataset, valset, tokens, device, precision, batch_size):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = build_model(config, len(tokens)).to(device).train()
    opt = make_optimizer(model, config)
    criterion = torch.nn.BCEWithLogitsLoss()
    train_iter = iter(loader(dataset, batch_size, config, shuffle=True))
    for batch in islice(train_iter, config["benchmark"]["warmup_steps"]):
        train_step(model, batch, opt, criterion, device, precision)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    count = steps = 0
    for batch in islice(train_iter, config["benchmark"]["timed_steps"]):
        train_step(model, batch, opt, criterion, device, precision)
        count += len(batch[0])
        steps += 1
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    peak_a, peak_r = torch.cuda.max_memory_allocated(device), torch.cuda.max_memory_reserved(device)
    start = perf_counter()
    evaluate(model, loader(valset, batch_size, config), criterion, device, precision)
    torch.cuda.synchronize()
    val_time = perf_counter() - start
    return {"batch_size": batch_size, "status": "PASS", "measured_steps": steps, "measured_samples": count,
            "train_samples_per_s": count / elapsed, "avg_step_seconds": elapsed / steps,
            "peak_allocated_mib": mib(peak_a), "peak_reserved_mib": mib(peak_r),
            "estimated_train_epoch_seconds": elapsed * len(dataset) / count,
            "measured_full_validation_seconds": val_time, "precision": precision}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    config = read_config(ROOT / "configs/textcnn.yaml")
    device = setup_torch(config)
    precision = precision_for(config, device)
    train, _, dataset, valset, vocab, split_hash = load_data(config)
    smoke(config, train, dataset, build_model(config, len(vocab)).to(device), device, precision)
    tiny_test(config, train, dataset, build_model(config, len(vocab)).to(device),
              torch.nn.BCEWithLogitsLoss(), device, precision)
    rows = []
    for size in config["benchmark"]["batch_sizes"]:
        try:
            row = measure_one(config, dataset, valset, vocab, device, precision, size)
        except torch.OutOfMemoryError as exc:
            row = {"batch_size": size, "status": "OOM", "detail": str(exc)}
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "gpu_benchmark.csv", index=False)
    selected = next(row for row in rows if row["batch_size"] == config["training"]["batch_size"])
    if selected["status"] != "PASS" or selected["peak_reserved_mib"] > 0.8 * mib(torch.cuda.get_device_properties(device).total_memory):
        raise RuntimeError("Configured batch size failed or leaves insufficient headroom")
    write_json(OUT / "benchmark_selection.json", {"selected_batch_size": selected["batch_size"],
               "rationale": "Keep prescribed 64 since it passes and reserves less than 80% of VRAM.",
               "epoch_estimate": "Warm-up excluded; validation is measured on the full validation set.",
               "split_sha256": split_hash})


if __name__ == "__main__":
    main()
