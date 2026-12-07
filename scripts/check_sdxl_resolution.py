"""Check the installed Kohya SDXL U-Net shapes without weights or GPU allocation."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
SD_SCRIPTS = PROJECT / "tools/kohya_ss/sd-scripts"


def check_resolutions():
    sys.path.insert(0, str(SD_SCRIPTS))
    from library.sdxl_original_unet import (
        ADM_IN_CHANNELS,
        CONTEXT_DIM,
        SdxlUNet2DConditionModel,
    )

    results = []
    with torch.device("meta"), torch.no_grad():
        model = SdxlUNet2DConditionModel().eval()
        for size in (16, 32, 64):
            latent_size = size // 8
            row = {"canvas_size": size, "latent_size": latent_size}
            try:
                output = model(
                    torch.empty(1, 4, latent_size, latent_size),
                    torch.empty(1),
                    torch.empty(1, 77, CONTEXT_DIM),
                    torch.empty(1, ADM_IN_CHANNELS),
                )
                row.update(status="shape_pass", output_shape=list(output.shape))
            except RuntimeError as exc:
                row.update(
                    status="shape_fail",
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
            results.append(row)
    return {
        "test": "actual installed SDXL U-Net forward with meta tensors",
        "limitations": "shape only; no VAE, weights, GPU, optimizer, or quality test",
        "torch_version": torch.__version__,
        "sd_scripts_commit": subprocess.check_output(
            ["git", "-C", str(SD_SCRIPTS), "rev-parse", "HEAD"], text=True
        ).strip(),
        "vae_spatial_factor": 8,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(check_resolutions(), indent=2) + "\n"
    if args.output:
        if args.output.exists():
            raise FileExistsError(f"Refusing to overwrite report: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
