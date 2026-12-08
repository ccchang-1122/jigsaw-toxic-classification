# Jigsaw Toxic Comment Classification

目前進度為 **Phase 2.5B 已完成**。

- [Phase 1](reports/phase1/phase1_summary.md) 彙整傳統基準、TextCNN 與驗證集錯誤分析。
- [Phase 2](reports/phase2/phase2_summary.md) 比較序列長度、分類閾值、類別不平衡方法與跨 seed 穩定性。
- [Phase 2.5A](reports/phase2_5a/README.md) 分析字元表示、字元特徵貢獻與三因子消融。
- [Phase 2.5B](reports/phase2_5b/phase2_5b_summary.md) 分析標籤組合、共現關聯、資料切分與文字特徵。
- Phase 2.5C 的資料增強實驗待進行。

本專案研究英文留言的多標籤毒性分類。Phase 1 建立固定開發切分，完成四個傳統基準、自訂 TextCNN、驗證集錯誤分析及推論一致性檢查。官方 test 保留至後續獨立評估。

## Dataset source

[peu123/Jigsaw-Toxic-Comments on Hugging Face](https://huggingface.co/datasets/peu123/Jigsaw-Toxic-Comments)

原始 CSV 壓縮檔固定在 revision `1660822c99da5227885af8ba3c72b3e7ca592359`。下載程式校驗來源檔案並保留原始位元組。

## Hardware and environment

- Windows + WSL2, Ubuntu 24.04.4 LTS, x86_64.
- NVIDIA GeForce RTX 5060 Laptop GPU, 8 GB VRAM class.
- Python 3.12.3 in this project's independent `.venv`.
- PyTorch 2.8.0+cu128, CUDA 12.8 wheel from the official PyTorch index.
- Actual runtime values and forward/backward/optimizer results: [docs/environment.md](docs/environment.md).

## Use the environment

```bash
cd ~/coursework/jigsaw-toxic-classification
source .venv/bin/activate
which python
python --version
python -m pip --version
python -m pip check
python scripts/check_environment.py
```

The checker runs a tiny MLP on synthetic CUDA tensors, verifies finite outputs and loss,
checks finite nonzero CUDA gradients, and confirms every parameter tensor changes after an
optimizer step. It saves `docs/environment.md` and exits nonzero on failure. It does not
download data or save a model. GPU access is required; run from a normal WSL terminal.

## Recreate the environment

Use Python 3.12. Install PyTorch from its CUDA wheel index **before** the base requirements:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --index-url https://pypi.org/simple -r requirements.txt
python -m pip check
python scripts/check_environment.py
```

On this host, Python 3.12 lacks `ensurepip`. The following alternative was used to avoid
installing system packages. The first `python3` must already have pip with `--python` support:

```bash
python3.12 -m venv --without-pip .venv
python3 -m pip --python .venv/bin/python install --index-url https://pypi.org/simple pip
source .venv/bin/activate
```

For the exact installed versions, install the same PyTorch wheel first, then:

```bash
python -m pip install --index-url https://pypi.org/simple -r requirements-lock.txt
python -m pip check
```

`requirements-lock.txt` is the full `python -m pip freeze` snapshot; the CUDA wheel source
must still be recorded and installed explicitly as above. Do not share system site packages
or reuse another project's virtual environment.

[Official PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/)
and [CUDA 12.8 wheels](https://download.pytorch.org/whl/cu128/torch/).

## 重跑 Phase 1

從專案根目錄啟用既有的 Python 3.12 虛擬環境，在一般 WSL 終端機執行。GPU 步驟使用 CUDA BF16。

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/check_environment.py --output outputs/environment_recheck.md
python -m scripts.download_data
python -m scripts.eda
python -m scripts.prepare_data
python -m scripts.train_baselines
python -m scripts.benchmark
python -m scripts.train_textcnn
python -m scripts.error_analysis
python -m scripts.check_inference
python -m scripts.report_phase1
python -m pytest -q
```

`scripts.benchmark` 依序執行 smoke test、192 筆 memorization check 與 batch 32/64/128 測量。
模型只使用 `data/splits/assignments.csv` 的 train/validation。兩個 YAML 控制固定 Seed 42、
0.5 門檻及模型參數。測試檔只做資料驗證。分數基於 validation，Macro ROC-AUC 用六標籤等權平均，
子集缺正例或負例時記為 undefined。AP 指的是 average precision。

獨立推論讀取含 `id` 和 `comment_text` 的本機 CSV，輸出六個機率及二元預測。
Checkpoint 內含詞表、模型設定、標籤順序與 precision policy。

```bash
python -m scripts.inference samples.csv --checkpoint checkpoints/best_model.pt --output outputs/predictions.csv
```

## 目錄與交付物

| 路徑 | 內容 |
| --- | --- |
| `configs/` | 傳統基準與 TextCNN 設定 |
| `src/` | 資料切分讀取、文字與詞表、重複稽核、統一指標與模型 |
| `scripts/` | 依序執行的實驗入口 |
| `tests/` | Padding、短文字、tokenizer 與指標回歸測試 |
| `data/raw/` | 原始 gzip 檔、來源 revision 及 SHA-256 |
| `data/processed/`、`data/splits/` | Train-only vocabulary 與固定 ID 切分 |
| `outputs/eda/` | 資料驗證、EDA、切分及近似重複抽查 |
| `outputs/baselines/`、`outputs/textcnn/` | Validation 預測、指標、GPU benchmark、訓練紀錄與推論一致性 |
| `outputs/error_analysis/` | 長度、語言特徵、逐標籤錯誤及互補比較 |
| `outputs/phase1_summary.md`、`outputs/baseline_comparison.csv`、`outputs/computational_cost.csv` | 實驗摘要、模型比較與實測成本 |
| `checkpoints/` | 自訂 TextCNN best/last checkpoints 和 CPU 基準 |

資料、原始留言抽查、預測結果、虛擬環境及 checkpoints 由 Git 忽略。範例錯誤與重複抽查的
原文僅保存在本機 outputs。版本控制中的近似重複抽查備註使用配對雜湊和簡短描述。

## GitHub

The project uses a private GitHub repository and the `main` branch. [ccchang-1122/jigsaw-toxic-classification](https://github.com/ccchang-1122/jigsaw-toxic-classification).
Never force push or overwrite existing remote history.

Phase 0 also installs the official GitHub CLI in `~/.local/bin/gh` without system package
changes. If `gh` is not found on your shell's PATH, invoke `~/.local/bin/gh` directly.
Browser authorization is completed by the account owner; do not put passwords or tokens
in this repository.

Phase 1 以驗證集的基準與診斷作結。
