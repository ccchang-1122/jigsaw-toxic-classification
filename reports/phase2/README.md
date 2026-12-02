# Phase 2 reproduction

See [the experiment report](phase2_summary.md) for measured validation scores, limitations and architecture decisions. This folder contains aggregate tables and figures. Run-level predictions, fold IDs, and score traces are generated locally under `outputs/phase2/`. Checkpoints are generated under `checkpoints/phase2/`.

Use the existing WSL environment and Phase 1 files listed in the [project README](../../README.md). Run from the repository root. The commands require the Phase 1 train split, vocabulary, checkpoints and evaluation artifacts.

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python -m scripts.audit_phase2 audit
python -m scripts.audit_phase2 cpu-replay
python -m pytest -q
python -m scripts.train_phase2_cnn reproduce
python -m scripts.train_phase2_cnn length
python -m scripts.train_phase2_char
python -m scripts.train_phase2_cnn truncation
python -m scripts.analyze_phase2_sequence
python -m scripts.analyze_phase2_thresholds
python -m scripts.train_phase2_cnn loss
python -m scripts.analyze_phase2_losses
python -m scripts.repeat_phase2_seeds
python -m scripts.check_phase2_robustness
python -m scripts.verify_phase2_inference
python -m scripts.report_phase2
```

Completed runs are reused by experiment ID and seed. Each has its own configuration, results, and checkpoint path. Training configuration and cost scopes are recorded per run. Character TF-IDF fits run in separate processes to release RAM. The original Phase 1 artifacts are fingerprinted before and after the study. A-CNN-128, C-BCE (seed 42) and A-CHAR-FULL reuse Phase 1 fits. A-HEAD is a fresh independent retraining under the original configuration.

The validation split is fixed throughout. Five multilabel-stratified folds are used only for out-of-fold threshold decisions. The three-seed repeat varies training randomness and the bootstrap resamples fixed predictions, with the limitations described in the summary. The official test is reserved.

The independent inference CLI accepts a CSV with `id` and `comment_text`. It restores the checkpoint's vocabulary, input policy and BF16 setting.

```bash
python -m scripts.infer_phase2 samples.csv \
  --checkpoint checkpoints/phase2/A-HEADTAIL/seed-42/best.pt \
  --output outputs/phase2/inference/predictions.csv
```
