"""Linux cloud entry point; keep the platform PyTorch and install extras separately."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv-cloud"
PYTHON = ENV / "bin/python"


def check_gpu():
    import torch

    available = torch.cuda.is_available()
    info = {
        "torch": str(torch.__version__),
        "rocm": torch.version.hip,
        "cuda_build": torch.version.cuda,
        "gpu_available": available,
    }
    if available:
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
        )
        values = torch.randn(16, 16, device="cuda")
        result = (values @ values).mean()
        info["gpu_calculation_finite"] = bool(torch.isfinite(result).item())
    print(json.dumps(info, indent=2), flush=True)
    if not available or not info["gpu_calculation_finite"]:
        raise RuntimeError("A working GPU is required; no CPU training was started.")
    return str(torch.__version__)


def setup():
    if sys.platform != "linux":
        raise RuntimeError("Run cloud.py setup inside the Linux cloud instance.")
    version = check_gpu()
    if not PYTHON.exists():
        subprocess.run(
            [sys.executable, "-m", "venv", "--system-site-packages", str(ENV)],
            check=True,
        )
    # A constraint stops dependency resolution from selecting another torch build.
    constraint = ENV / "platform-torch-constraint.txt"
    constraint.write_text(f"torch=={version}\n", encoding="utf-8")
    subprocess.run(
        [
            str(PYTHON),
            "-m",
            "pip",
            "install",
            "-r",
            str(ROOT / "requirements-cloud.txt"),
            "-c",
            str(constraint),
        ],
        check=True,
    )
    subprocess.run([str(PYTHON), str(ROOT / "cloud.py"), "check"], check=True)
    print("Setup complete. Run: python cloud.py smoke", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "setup", "smoke", "train"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.action == "check":
        check_gpu()
    elif args.action == "setup":
        setup()
    else:
        if not PYTHON.exists():
            parser.error(
                "Run python cloud.py setup first; platform packages stay intact."
            )
        subprocess.run([str(PYTHON), str(ROOT / "cloud.py"), "check"], check=True)
        command = [
            str(PYTHON),
            str(ROOT / "scripts/native_ddpm.py"),
            "train",
            "--device",
            "cuda",
            "--steps",
            "8" if args.action == "smoke" else str(args.steps),
        ]
        if args.resume:
            command += ["--resume", str(args.resume.resolve())]
        if args.output:
            command += ["--output", str(args.output.resolve())]
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
