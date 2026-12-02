#!/usr/bin/env python3
"""Check the isolated WSL GPU environment using synthetic tensors only."""

from __future__ import annotations

import argparse
from datetime import datetime
import math
from pathlib import Path
import platform
import subprocess
import sys
from zoneinfo import ZoneInfo


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def check_environment() -> tuple[list[tuple[str, str]], list[str]]:
    rows: list[tuple[str, str]] = []
    errors: list[str] = []

    def record(name: str, value: object) -> None:
        rows.append((name, str(value)))

    def require(condition: bool, message: str) -> None:
        if not condition:
            raise RuntimeError(message)

    record("Checked at (Asia/Taipei)", datetime.now(ZoneInfo("Asia/Taipei")).isoformat())
    record("Project directory", PROJECT_ROOT)
    record("Python executable", sys.executable)
    record("Python version", platform.python_version())
    record("Virtual environment", sys.prefix)
    record("System Python prefix", sys.base_prefix)
    record("Operating system", platform.freedesktop_os_release().get("PRETTY_NAME", platform.system()))
    record("Kernel", platform.release())
    is_wsl2 = "microsoft" in platform.release().lower() and "wsl2" in platform.release().lower()
    record("WSL2", is_wsl2)

    for name in ("CUDA forward pass", "Finite loss", "CUDA backward pass", "Finite nonzero gradients", "Optimizer step", "Parameters updated"):
        record(name, "NOT RUN")

    def update(name: str, value: object) -> None:
        for index, (key, _) in enumerate(rows):
            if key == name:
                rows[index] = (name, str(value))
                return
        record(name, value)

    try:
        require(is_wsl2, "Run this project inside WSL2.")
        require(sys.version_info[:2] == (3, 12), "Expected the project's Python 3.12 environment.")
        require(Path(sys.prefix).resolve() == (PROJECT_ROOT / ".venv").resolve(), "Use this project's .venv/bin/python.")
        venv_config = (Path(sys.prefix) / "pyvenv.cfg").read_text()
        isolated = "include-system-site-packages = false" in venv_config.lower()
        record("System site packages disabled", isolated)
        require(isolated, "The project must not inherit system site packages.")

        import psutil
        import torch

        memory = psutil.virtual_memory()
        record("CPU RAM total (GiB)", f"{memory.total / 2**30:.2f}")
        record("CPU RAM available (GiB)", f"{memory.available / 2**30:.2f}")
        record("PyTorch version", torch.__version__)
        record("PyTorch CUDA version", torch.version.cuda)
        record("PyTorch supported CUDA architectures", ", ".join(torch.cuda.get_arch_list()))
        record("CUDA available", torch.cuda.is_available())
        record("Visible GPU count", torch.cuda.device_count())
        require(torch.__version__ == "2.8.0+cu128", "Expected PyTorch 2.8.0+cu128.")
        require(torch.version.cuda == "12.8", "Expected the CUDA 12.8 PyTorch wheel.")
        require(torch.cuda.is_available(), "CUDA unavailable; check WSL GPU access before changing packages or drivers.")

        device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(device)
        record("GPU name", props.name)
        record("GPU compute capability", ".".join(map(str, torch.cuda.get_device_capability(device))))
        record("Total VRAM (GiB)", f"{props.total_memory / 2**30:.3f}")
        record("Total VRAM (MiB)", f"{props.total_memory / 2**20:.0f}")
        record("BF16 support", torch.cuda.is_bf16_supported())
        try:
            driver = subprocess.run(
                ["/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, check=True, timeout=15,
            )
            record("NVIDIA driver version", driver.stdout.strip())
        except (OSError, subprocess.SubprocessError) as exc:
            record("NVIDIA driver query", f"Unavailable: {exc}")

        # This tiny MLP exists only for the environment check. No dataset is loaded.
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        model = torch.nn.Sequential(torch.nn.Linear(16, 32), torch.nn.ReLU(), torch.nn.Linear(32, 6)).to(device)
        inputs = torch.randn(8, 16, device=device)
        targets = torch.randint(0, 2, (8, 6), device=device).float()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        optimizer.zero_grad(set_to_none=True)
        before = [parameter.detach().clone() for parameter in model.parameters()]

        predictions = model(inputs)
        torch.cuda.synchronize(device)
        require(predictions.is_cuda and bool(torch.isfinite(predictions).all()), "Forward output must be finite and on CUDA.")
        update("CUDA forward pass", "PASS")
        loss = torch.nn.functional.binary_cross_entropy_with_logits(predictions, targets)
        require(math.isfinite(loss.item()), "Loss must be finite.")
        update("Finite loss", f"PASS ({loss.item():.8f})")

        loss.backward()
        torch.cuda.synchronize(device)
        update("CUDA backward pass", "PASS")
        for parameter in model.parameters():
            require(parameter.grad is not None and parameter.grad.is_cuda, "Every parameter needs a CUDA gradient.")
            require(bool(torch.isfinite(parameter.grad).all()), "Gradients must be finite.")
            require(bool(torch.count_nonzero(parameter.grad) > 0), "Each parameter tensor must have a nonzero gradient.")
        update("Finite nonzero gradients", "PASS")

        optimizer.step()
        torch.cuda.synchronize(device)
        update("Optimizer step", "PASS")
        for old, parameter in zip(before, model.parameters()):
            require(bool(torch.isfinite(parameter).all()), "Updated parameters must be finite.")
            require(not torch.equal(old, parameter.detach()), "Each parameter tensor must change after the optimizer step.")
        update("Parameters updated", "PASS")
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")

    return rows, errors


def render_report(rows: list[tuple[str, str]], errors: list[str]) -> str:
    def escape(value: str) -> str:
        return value.replace("|", "\\|").replace("\n", "<br>")

    lines = [
        "# Phase 0 environment verification", "",
        f"Overall result: **{'FAIL' if errors else 'PASS'}**", "",
        "Generated by `scripts/check_environment.py` using synthetic tensors only.", "",
        "| Check | Result |", "| --- | --- |",
        *(f"| {escape(key)} | {escape(value)} |" for key, value in rows),
        "", "## Errors", "",
        *([f"- {escape(error)}" for error in errors] if errors else ["None."]),
        "", "## Installation and compatibility notes", "",
        "- Python 3.12.3 is provided by `/usr/bin/python3.12`.",
        "- Python 3.12 lacks `ensurepip` on this host. The isolated environment was created with "
        "`python3.12 -m venv --without-pip .venv`, then pip was installed only into that environment "
        "using `python3 -m pip --python .venv/bin/python install --index-url https://pypi.org/simple pip`.",
        "- No system Python packages, CUDA Toolkit, NVIDIA drivers, or other project environments were modified.",
        "- PyTorch installation: `python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128`.",
        "- The existing ML_classification environment was inspected read-only; its current torch distribution "
        "version was 2.10.0. This project uses the requested 2.8.0+cu128 independently.",
        "- The restricted execution sandbox blocks NVML/GPU access. The recorded GPU check was executed "
        "with normal WSL host access; a sandbox access error alone is not evidence of driver incompatibility.",
        "- `nvidia-smi` reports the driver's CUDA compatibility level (13.1 here); "
        "PyTorch uses its own CUDA 12.8 wheel runtime. No Toolkit reinstallation was needed.",
        "- [Official PyTorch previous-version installation instructions](https://pytorch.org/get-started/previous-versions/)",
        "- [Official CUDA 12.8 wheel index, including Python 3.12 Linux x86_64](https://download.pytorch.org/whl/cu128/torch/)",
        "", "Phase 0 scope: environment setup and a GPU sanity check only. No Jigsaw data was downloaded, "
        "and no TextCNN, SSM, or task-model training was implemented.", "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "docs" / "environment.md")
    args = parser.parse_args()
    rows, errors = check_environment()
    report = render_report(rows, errors)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report)
    print(f"Report saved to {args.output.resolve()}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
