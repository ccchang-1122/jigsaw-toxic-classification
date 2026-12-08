# Phase 2.5A

The [summary](phase2_5a_summary.md) and selected tables and figures describe the fixed validation experiments. The report excludes row-level predictions, raw text, feature strings, detailed cases, weights and sparse matrices.

From an existing Phase 2 working directory:

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export MPLCONFIGDIR=/tmp/jigsaw-phase25a-mpl
python -m scripts.phase25a_audit
python -m scripts.phase25a_importance
python -m scripts.phase25a_complementarity
python -m pytest -q tests/test_phase25a.py
python -m scripts.phase25a_fit plan ablation
python -m scripts.phase25a_fit plan capacity
python -m scripts.phase25a_tables
python -m scripts.phase25a_robustness
python -m scripts.phase25a_report
```

Local complete artifacts are under `outputs/phase2_5a/`. The sequential fit commands skip completed experiments and preserve independent logs and result records. Local sparse caches use memory-mapped CSR data, indices and row offsets. Historical 100k feature membership is verified before using shared counts. New fits only see the Phase 1 training split. The Phase 2 validation folds are reused for thresholds. The official test remains sealed.

## Supplemental analyses

- [Character occurrence and contribution audit](feature_importance/occurrence_audit/occurrence_summary.md)
- [Within-word, boundary and cross-word factorial ablation](three_factor_ablation/factorial_summary.md)
- [Absolute coefficient vs. document frequency](feature_importance/figures/coefficient_vs_document_frequency.png)
- [Char vs. char_wb comparison](feature_capacity/figures/char_vs_char_wb.png)
