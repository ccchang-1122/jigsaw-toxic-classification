"""Analyze the fixed validation predictions without refitting or touching official test."""
from itertools import combinations
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.evaluate import P_COLS
from src.dataset import development_splits
from src.metrics import classification_metrics
from src.preprocessing import normalize_duplicate_text, tokenize
from src.utils import LABELS, OUTPUTS, read_config, write_json

OUT = OUTPUTS / "error_analysis"
MODEL_PATHS = {
    "B1_word_lr": OUTPUTS / "baselines/B1_word_lr",
    "B2_char_lr": OUTPUTS / "baselines/B2_char_lr",
    "V1_textcnn": OUTPUTS / "textcnn",
}
RULES = {
    "negation": re.compile(r"\b(?:not|never|no|cannot|\w+n['’]t)\b", re.I),
    "quotation": re.compile(r'(?:"[^"\n]{2,}"|“[^”\n]{2,}”|‘[^’\n]{2,}’|(?m:^[ \t]*>))'),
    "toxic_keyword": re.compile(r"\b(?:idiot|moron|stupid|asshole|bitch|fuck(?:ing|ed|er)?|shit(?:ty)?|bastard)\b", re.I),
    "spelling_variation": re.compile(r"\b(?:f[\W_]*[u\*][\W_]*c[\W_]*k|[a@][\W_]*[s\$][\W_]*[s\$]hole|[i1!][\W_]*d[\W_]*[i1!][\W_]*[o0][\W_]*t)\b", re.I),
    "repeated_characters": re.compile(r"(\S)\1{2,}", re.I),
}
CANONICAL_VARIANTS = {"fuck", "asshole", "idiot"}


def validation_results():
    _, val = development_splits()
    y = val[list(LABELS)].to_numpy(dtype=np.int8)
    probs = {}
    for name, path in MODEL_PATHS.items():
        result = pd.read_csv(path / "validation_predictions.csv", dtype={"id": str})
        if not result.id.is_unique or set(result.id) != set(val.id):
            raise ValueError(f"Validation prediction IDs differ for {name}")
        result = result.set_index("id").loc[val.id]
        if not np.array_equal(result[list(LABELS)].to_numpy(), y):
            raise ValueError(f"Validation ground truth differs for {name}")
        probs[name] = result[P_COLS].to_numpy()
    return val, y, probs


def comparison_row(mask, y, p, lengths, max_length, threshold):
    absolute = y[mask]
    if not mask.any():
        return {"rows": 0}
    metrics, per_label = classification_metrics(absolute, p[mask], threshold)
    return {"rows": int(mask.sum()), "truncation_ratio": float((lengths[mask] > max_length).mean()),
            **{f"{label}_positive": int(absolute[:, i].sum()) for i, label in enumerate(LABELS)},
            **{f"{label}_positive_ratio": float(absolute[:, i].mean()) for i, label in enumerate(LABELS)},
            **{key: metrics[key] for key in ("macro_roc_auc", "macro_f1", "macro_ap", "micro_f1", "hamming_loss")},
            "undefined_auc_labels": ",".join(row["label"] for row in per_label if row["roc_auc"] is None)}


def subgroup_tables(val, y, probs, lengths, max_length, threshold):
    groups = [("1-32", 1, 32), ("33-64", 33, 64), ("65-128", 65, 128), ("129-256", 129, 256), ("257+", 257, np.inf)]
    if (lengths == 0).any():
        groups.insert(0, ("0", 0, 0))
    length_rows, by_label = [], []
    for name, lo, hi in groups:
        mask = (lengths >= lo) & (lengths <= hi)
        for model, p in probs.items():
            length_rows.append({"length_bin": name, "model": model,
                                **comparison_row(mask, y, p, lengths, max_length, threshold)})
            if mask.any():
                _, rows = classification_metrics(y[mask], p[mask], threshold)
                by_label.extend({"length_bin": name, "model": model, **row} for row in rows)
    pd.DataFrame(length_rows).to_csv(OUT / "length_bins.csv", index=False)
    pd.DataFrame(by_label).to_csv(OUT / "length_bins_per_label.csv", index=False)

    masks = {}
    for feature, pattern in RULES.items():
        if feature == "spelling_variation":
            masks[feature] = val.comment_text.map(lambda text: any(
                match.group(0).lower() not in CANONICAL_VARIANTS for match in pattern.finditer(text))).to_numpy()
        else:
            masks[feature] = val.comment_text.map(lambda text: pattern.search(text) is not None).to_numpy()
    language = []
    for name, feature_mask in masks.items():
        for present, mask in ((True, feature_mask), (False, ~feature_mask)):
            for model, p in probs.items():
                language.append({"rule": name, "present": present, "model": model,
                                 **comparison_row(mask, y, p, lengths, max_length, threshold)})
    pd.DataFrame(language).to_csv(OUT / "language_rule_subsets.csv", index=False)
    write_json(OUT / "language_rule_definitions.json", {
        "rules": {key: {"regex": value.pattern, "flags": value.flags} for key, value in RULES.items()},
        "canonical_exclusions_for_spelling_variation": sorted(CANONICAL_VARIANTS),
        "interpretation": "Overlapping exploratory string matches; they do not establish meaning, scope, or causal effects."
    })
    return masks


def error_details(val, y, probs, lengths, rule_masks, threshold):
    confidence, cases = [], []
    for name, p in probs.items():
        predicted = p >= threshold
        for i, label in enumerate(LABELS):
            labels = y[:, i].astype(bool)
            outcomes = {"TP": labels & predicted[:, i], "TN": ~labels & ~predicted[:, i],
                        "FP": ~labels & predicted[:, i], "FN": labels & ~predicted[:, i]}
            for outcome, mask in outcomes.items():
                idx = np.flatnonzero(mask)
                values = p[idx, i]
                counts, borders = np.histogram(values, bins=np.linspace(0, 1, 21))
                for lo, hi, count in zip(borders[:-1], borders[1:], counts, strict=True):
                    confidence.append({"model": name, "label": label, "outcome": outcome,
                                       "probability_from": lo, "probability_to": hi, "count": count})
                if outcome not in ("FP", "FN"):
                    continue
                # Largest wrong-side confidence within a label and error type; purposeful examples.
                order = np.argsort(-values if outcome == "FP" else values, kind="stable")
                for index in idx[order[:4]]:
                    cases.append(case_row(val, y, probs, lengths, rule_masks, index,
                                          model=name, label=label, outcome=outcome, reason="most_confident_error"))
    pd.DataFrame(confidence).to_csv(OUT / "confidence_distribution.csv", index=False)

    for feature, rule_mask in rule_masks.items():
        for name, p in probs.items():
            wrong = ((p >= threshold) != y)
            positions = np.flatnonzero(rule_mask & wrong.any(axis=1))
            if not len(positions):
                continue
            rng = np.random.default_rng(42)
            for index in rng.choice(positions, size=min(3, len(positions)), replace=False):
                first = int(np.flatnonzero(wrong[index])[0])
                label = LABELS[first]
                cases.append(case_row(val, y, probs, lengths, rule_masks, index, model=name, label=label,
                                      outcome="FN" if y[index, first] == 1 else "FP", reason=feature))
    pd.DataFrame(cases).to_csv(OUT / "representative_errors_local.csv", index=False)

    label_frames = []
    for name, path in MODEL_PATHS.items():
        frame = pd.read_csv(path / "per_label_metrics.csv")
        frame.insert(0, "model", name)
        label_frames.append(frame)
    per_label = pd.concat(label_frames, ignore_index=True)
    per_label.to_csv(OUT / "per_label_errors.csv", index=False)
    per_label.loc[per_label.label.isin(("threat", "severe_toxic", "identity_hate"))].to_csv(
        OUT / "minority_label_errors.csv", index=False)


def case_row(val, y, probs, lengths, rule_masks, index, *, model, label, outcome, reason):
    row = {"id": val.id.iat[index], "model": model, "label": label, "outcome": outcome, "reason": reason,
           "token_length": lengths[index], "comment_text": val.comment_text.iat[index],
           "matched_rules": ",".join(name for name, mask in rule_masks.items() if mask[index])}
    row.update({label_name: y[index, i] for i, label_name in enumerate(LABELS)})
    row.update({f"{name}_p_{label_name}": p[index, i]
                for name, p in probs.items() for i, label_name in enumerate(LABELS)})
    return row


def complementarity(y, probs, threshold):
    names = list(probs)
    correct = np.stack([(p >= threshold) == y for p in probs.values()], axis=-1)
    triple, pairs = [], []
    scopes = [("sample_exact_match", correct.all(axis=1)), ("label_decisions_micro", correct.reshape(-1, len(names)))]
    scopes.extend((label, correct[:, i, :]) for i, label in enumerate(LABELS))
    for scope, matrix in scopes:
        codes = matrix @ (1 << np.arange(len(names)))
        for code in range(1 << len(names)):
            members = [name for j, name in enumerate(names) if code & (1 << j)]
            count = int((codes == code).sum())
            triple.append({"scope": scope, "models_correct": "+".join(members) or "none",
                           "number_correct": len(members), "count": count, "rate": count / len(matrix)})
        for a, b in combinations(range(len(names)), 2):
            x, z = matrix[:, a], matrix[:, b]
            counts = {"both_correct": int((x & z).sum()), "only_a_correct": int((x & ~z).sum()),
                      "only_b_correct": int((~x & z).sum()), "both_wrong": int((~x & ~z).sum())}
            pairs.append({"scope": scope, "model_a": names[a], "model_b": names[b], "decisions": len(matrix), **counts})
    pd.DataFrame(triple).to_csv(OUT / "complementarity_three_models.csv", index=False)
    pd.DataFrame(pairs).to_csv(OUT / "complementarity_pairs.csv", index=False)


def leakage_sensitivity(val, y, probs, lengths, max_length, threshold):
    train, _ = development_splits()
    near = pd.read_csv(OUTPUTS / "eda/near_duplicate_pairs.csv", dtype={"id_a": str, "id_b": str})
    train_ids = set(train.id)
    approx_ids = set(near.loc[near.id_a.isin(train_ids), "id_b"]) | set(near.loc[near.id_b.isin(train_ids), "id_a"])
    covered_normalized = set(train.comment_text.map(normalize_duplicate_text))
    norm_mask = val.comment_text.map(normalize_duplicate_text).isin(covered_normalized).to_numpy()
    approx_mask = val.id.isin(approx_ids).to_numpy()
    subsets = {"full_validation": np.ones(len(val), dtype=bool),
               "exclude_normalized_and_detected_near": ~(norm_mask | approx_mask)}
    rows = [{"subset": key, "model": name, **comparison_row(mask, y, p, lengths, max_length, threshold)}
            for key, mask in subsets.items() for name, p in probs.items()]
    pd.DataFrame(rows).to_csv(OUT / "validation_duplicate_sensitivity.csv", index=False)
    write_json(OUT / "validation_duplicate_sensitivity.json", {
        "normalized_overlap_rows": int(norm_mask.sum()), "detected_near_overlap_rows": int(approx_mask.sum()),
        "union_excluded_rows": int((norm_mask | approx_mask).sum()),
        "policy": "Diagnostic on existing validation predictions only. The development split and checkpoint are unchanged."
    })


def overfitting():
    history = pd.read_csv(OUTPUTS / "textcnn/training_history.csv")
    per_label = pd.read_csv(OUTPUTS / "textcnn/per_epoch_per_label.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for name in ("training_loss", "validation_loss"):
        axes[0, 0].plot(history.epoch, history[name], marker="o", label=name)
    axes[0, 0].legend()
    axes[0, 0].set_title("Unweighted BCE")
    for ax, col, title in zip(axes.flat[1:], ("validation_macro_roc_auc", "validation_macro_ap", "validation_macro_f1"),
                              ("Macro ROC-AUC", "Macro average precision", "Macro F1 at 0.5"), strict=True):
        ax.plot(history.epoch, history[col], marker="o")
        if col == "validation_macro_f1":
            ax.plot(history.epoch, history.validation_micro_f1, marker=".", label="Micro F1")
            ax.legend()
        ax.set_title(title)
    for ax in axes.flat:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(OUT / "textcnn_learning_curves.png", dpi=150)
    plt.close(fig)
    ranges = (per_label.groupby("label")[["roc_auc", "average_precision", "f1", "recall"]]
              .agg(["min", "max", "std"]).reset_index())
    ranges.columns = ["label"] + ["_".join(col) for col in ranges.columns[1:]]
    ranges.to_csv(OUT / "per_label_epoch_variability.csv", index=False)
    best = history.loc[history.validation_macro_roc_auc.idxmax()]
    min_loss = history.loc[history.validation_loss.idxmin()]
    last = history.iloc[-1]
    # First epoch within 0.001 AUC of the observed best after which all later epochs stay in that band.
    auc = history.validation_macro_roc_auc.to_numpy()
    plateau = next((int(history.epoch.iloc[i]) for i in range(len(auc) - 1)
                    if np.all(best.validation_macro_roc_auc - auc[i:] <= .001)), None)
    write_json(OUT / "overfitting.json", {
        "best_auc_epoch": int(best.epoch), "best_validation_auc": float(best.validation_macro_roc_auc),
        "min_val_loss_epoch": int(min_loss.epoch), "min_val_loss": float(min_loss.validation_loss),
        "train_loss_at_min_val_loss": float(min_loss.training_loss), "last_epoch": int(last.epoch),
        "last_val_loss": float(last.validation_loss), "last_train_loss": float(last.training_loss),
        "last_val_auc": float(last.validation_macro_roc_auc), "stable_auc_plateau_epoch": plateau,
        "plateau_definition": "First epoch with at least one later epoch where all remaining AUC values are within 0.001 of best."
    })


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    val, y, probs = validation_results()
    config = read_config(OUTPUTS / "textcnn/training_config.yaml")
    max_length, threshold = config["model"]["max_seq_len"], config["threshold"]
    lengths = val.comment_text.map(lambda text: len(tokenize(text, config["preprocessing"]["lowercase"]))).to_numpy()
    rules = subgroup_tables(val, y, probs, lengths, max_length, threshold)
    error_details(val, y, probs, lengths, rules, threshold)
    complementarity(y, probs, threshold)
    leakage_sensitivity(val, y, probs, lengths, max_length, threshold)
    overfitting()
    print("Validation error and overlap sensitivity analysis completed.", flush=True)


if __name__ == "__main__":
    main()
