"""Shared TextCNN data, execution policy and checkpoint handling."""
from contextlib import nullcontext
from pathlib import Path
import hashlib

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.dataset import development_splits
from src.models.textcnn import build_model
from src.preprocessing import PAD, TOKENIZER, UNK, encode
from src.utils import LABELS, PROCESSED, SPLITS, read_json, seed_everything, sha256_file


def setup_torch(config):
    seed = config["seed"]
    seed_everything(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(config["training"]["cpu_threads"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if not torch.cuda.is_available():
        raise RuntimeError("TextCNN requires CUDA. Run in a WSL session with GPU access.")
    return torch.device("cuda:0")


def precision_for(config, device):
    if device.type == "cuda" and config["training"]["mixed_precision"]:
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("Configured mixed precision requires native CUDA BF16")
        return "cuda_bf16"
    return "float32"


def autocast(precision):
    if precision == "cuda_bf16":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if precision == "float32":
        return nullcontext()
    raise ValueError(f"Unknown precision policy: {precision}")


def token_mapping(tokens):
    if tokens[:2] != [PAD, UNK] or len(set(tokens)) != len(tokens):
        raise ValueError("Invalid vocabulary special tokens or duplicate entries")
    return {token: i for i, token in enumerate(tokens)}


def encode_texts(texts, vocabulary, config):
    token_ids = token_mapping(vocabulary)
    max_length = config["model"]["max_seq_len"]
    lowercase = config["preprocessing"]["lowercase"]
    matrix = np.empty((len(texts), max_length), dtype=np.int32)
    lengths = np.empty(len(texts), dtype=np.int32)
    for i, text in enumerate(texts):
        matrix[i], lengths[i] = encode(text, token_ids, max_length, lowercase)
    return torch.from_numpy(matrix), torch.from_numpy(lengths)


def load_data(config):
    train, val = development_splits()
    vocab = read_json(PROCESSED / "vocabulary.json")
    expected_hash = sha256_file(SPLITS / "assignments.csv")
    if (vocab["assignments_sha256"] != expected_hash or vocab["tokenizer"] != TOKENIZER
            or vocab["lowercase"] != config["preprocessing"]["lowercase"]
            or vocab["capacity_including_specials"] != config["model"]["vocab_size"]):
        raise ValueError("Vocabulary metadata does not match the configuration and development split")
    tokens = vocab["tokens"]
    parts = []
    for part in (train, val):
        ids, lengths = encode_texts(part.comment_text.tolist(), tokens, config)
        targets = torch.from_numpy(part[list(LABELS)].to_numpy(dtype=np.float32, copy=True))
        parts.append(TensorDataset(ids, lengths, targets))
    return train, val, *parts, tokens, expected_hash


def loader(dataset, batch_size, config, shuffle=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, pin_memory=True,
                      num_workers=config["training"]["num_workers"],
                      generator=torch.Generator().manual_seed(config["seed"]) if shuffle else None)


def make_optimizer(model, config):
    training = config["training"]
    if training["optimizer"] != "adamw" or training["loss"] != "bce_with_logits":
        raise ValueError("Expected AdamW with unweighted BCEWithLogitsLoss")
    return torch.optim.AdamW(model.parameters(), lr=training["learning_rate"],
                             weight_decay=training["weight_decay"], fused=True)


def to_device(batch, device):
    return tuple(tensor.to(device, non_blocking=True) for tensor in batch)


def train_step(model, batch, optimizer, criterion, device, precision):
    ids, lengths, targets = to_device(batch, device)
    optimizer.zero_grad(set_to_none=True)
    with autocast(precision):
        logits = model(ids, lengths)
        loss = criterion(logits, targets)
    loss.backward()
    optimizer.step()
    return loss.detach()


def evaluate(model, dataloader, criterion, device, precision):
    model.eval()
    loss_sum = torch.zeros((), device=device)
    logits = []
    targets = []
    with torch.inference_mode():
        for batch in dataloader:
            ids, lengths, target = to_device(batch, device)
            with autocast(precision):
                prediction = model(ids, lengths)
                loss = criterion(prediction, target)
            loss_sum += loss * len(ids)
            logits.append(prediction.float().cpu())
            targets.append(batch[2])
    raw = torch.cat(logits)
    return loss_sum.item() / len(dataloader.dataset), raw.numpy(), raw.sigmoid().numpy(), torch.cat(targets).numpy()


def weights_sha256(state_dict):
    digest = hashlib.sha256()
    for name, tensor in state_dict.items():
        arr = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str((arr.shape, arr.dtype)).encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def save_checkpoint(path, model, optimizer, epoch, config, vocabulary, precision, split_hash, validation_auc):
    state = model.state_dict()
    payload = {"format_version": 1, "model_state_dict": state, "optimizer_state_dict": optimizer.state_dict(),
               "epoch": epoch, "config": config, "vocabulary": vocabulary, "labels": list(LABELS),
               "tokenizer": TOKENIZER, "precision": precision, "split_sha256": split_hash,
               "val_macro_roc_auc": validation_auc, "weights_sha256": weights_sha256(state)}
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return payload["weights_sha256"]


def load_checkpoint(path: Path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (payload["format_version"] != 1 or payload["labels"] != list(LABELS) or payload["tokenizer"] != TOKENIZER
            or weights_sha256(payload["model_state_dict"]) != payload["weights_sha256"]):
        raise ValueError("Invalid checkpoint format, preprocessing metadata or weight fingerprint")
    if precision_for(payload["config"], device) != payload["precision"]:
        raise ValueError("Checkpoint and runtime precision policies differ")
    model = build_model(payload["config"], len(payload["vocabulary"]))
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.to(device).eval(), payload
