# Jigsaw Toxic Comment Classification

Current status: **Phase 0 — project initialization and environment setup**.

本專案為機器學習期末作業，預計研究英文留言的多標籤毒性分類。
目前僅完成專案、Git、Python 與 GPU 環境設定；資料集下載、資料處理、TextCNN、SSM 與正式訓練均尚未開始。

## Dataset source

[peu123/Jigsaw-Toxic-Comments on Hugging Face](https://huggingface.co/datasets/peu123/Jigsaw-Toxic-Comments)

此處僅記錄來源；Phase 0 不下載或讀取資料集。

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

## Structure

```text
jigsaw-toxic-classification/
├── .git/
├── .venv/                        # ignored; independent Python environment
├── configs/
│   └── .gitkeep
├── data/
│   ├── raw/.gitkeep
│   ├── processed/.gitkeep
│   └── splits/.gitkeep
├── src/
│   └── models/.gitkeep
├── scripts/
│   └── check_environment.py
├── tests/
│   └── .gitkeep
├── outputs/
│   └── .gitkeep
├── checkpoints/                  # ignored; created locally
├── docs/
│   ├── environment.md
│   └── wsl-system.txt
├── .gitignore
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

Git tracks placeholder files for otherwise empty directories. Checkpoints remain ignored.
Future reviewed experiment summaries, tables, and figures may be tracked in `reports/`.
Datasets, virtual environments, model weights, credentials, caches, and large prediction
files containing original comments must remain outside version control.

## GitHub

Target private repository: `ccchang-1122/jigsaw-toxic-classification`.
The local branch is `main`. GitHub login, remote repository creation, and push are deferred
at the user's request. Repository existence and visibility have not been confirmed.
Never force push or overwrite existing remote history.

Phase 0 also installs the official GitHub CLI in `~/.local/bin/gh` without system package
changes. If `gh` is not found on your shell's PATH, invoke `~/.local/bin/gh` directly.
Browser authorization is completed by the account owner; do not put passwords or tokens
in this repository.

Stop after Phase 0 and wait for the next experiment instructions.
