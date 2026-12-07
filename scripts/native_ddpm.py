"""Train and sample a small, unconditional pixel-space DDPM without resizing."""

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import diffusers
from diffusers import DDPMPipeline, DDPMScheduler, UNet2DModel
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT / "configs/native-ddpm-16.json"


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


def validate_settings(settings):
    for key in (
        "resolution",
        "max_train_steps",
        "batch_size",
        "layers_per_block",
        "num_train_timesteps",
        "save_every",
        "log_every",
        "sample_count",
        "num_inference_steps",
        "num_threads",
    ):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if settings["resolution"] not in (16, 32, 64):
        raise ValueError("Native resolutions supported here are 16, 32, and 64")
    channels = settings["block_out_channels"]
    if len(channels) != 3 or any(c < 8 or c % 8 for c in channels):
        raise ValueError("Use three channel widths, each divisible by 8")
    if not math.isfinite(settings["learning_rate"]) or settings["learning_rate"] <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if settings["num_inference_steps"] > settings["num_train_timesteps"]:
        raise ValueError("Inference steps cannot exceed diffusion training timesteps")


def load_images(directory, resolution):
    paths = sorted(directory.glob("*.png"))
    if not paths:
        raise ValueError(f"No PNG training images found: {directory}")
    manifest_path = directory.parent / "manifest.json"
    manifest = None
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = {item["file"]: item["rgb_sha256"] for item in manifest["samples"]}
        if manifest["native_resolution"] != [resolution, resolution]:
            raise ValueError("Dataset manifest does not match the native resolution")
        if set(expected) != {path.name for path in paths}:
            raise ValueError("Dataset image list does not match its manifest")

    tensors, fingerprint = [], hashlib.sha256()
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if manifest is not None and expected[path.name] != digest:
            raise ValueError(f"Dataset image hash mismatch: {path.name}")
        with Image.open(path) as image:
            if image.size != (resolution, resolution):
                raise ValueError(
                    f"{path.name}: expected native {resolution}x{resolution}, "
                    f"found {image.size}; resizing is intentionally disabled"
                )
            if image.mode != "RGB":
                raise ValueError(
                    f"{path.name}: expected explicit RGB, found {image.mode}"
                )
            pixels = torch.from_numpy(np.array(image, dtype=np.float32, copy=True))
        tensors.append(pixels.permute(2, 0, 1) / 127.5 - 1.0)
        fingerprint.update(path.name.encode("utf-8") + b"\0" + digest.encode("ascii"))
    return torch.stack(tensors), fingerprint.hexdigest()


def build_model(settings):
    return UNet2DModel(
        sample_size=settings["resolution"],
        in_channels=3,
        out_channels=3,
        layers_per_block=settings["layers_per_block"],
        block_out_channels=tuple(settings["block_out_channels"]),
        down_block_types=("DownBlock2D", "AttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "AttnUpBlock2D", "UpBlock2D"),
        norm_num_groups=8,
    )


def select_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu for a small smoke test")
    return torch.device(name)


def sample_images(model, scheduler, count, steps, seed, device):
    was_training = model.training
    model.eval()
    # Inference changes scheduler.timesteps; do not mutate the training scheduler.
    pipeline = DDPMPipeline(
        unet=model, scheduler=DDPMScheduler.from_config(scheduler.config)
    )
    pipeline.set_progress_bar_config(disable=True)
    generator = torch.Generator(device=device).manual_seed(seed)
    try:
        return pipeline(
            batch_size=count, num_inference_steps=steps, generator=generator
        ).images
    finally:
        model.train(was_training)


def save_samples(images, destination, metadata):
    destination.mkdir(parents=True, exist_ok=False)
    resolution = metadata["resolution"]
    columns = min(4, len(images))
    rows = math.ceil(len(images) / columns)
    tile = resolution * max(1, 128 // resolution)
    preview = Image.new("RGB", (columns * tile, rows * tile), "white")
    for index, image in enumerate(images):
        if image.size != (resolution, resolution) or image.mode != "RGB":
            raise ValueError("Sampler returned an unexpected size or channel mode")
        image.save(destination / f"item-{index:03d}.png")
        preview.paste(
            image.resize((tile, tile), Image.Resampling.NEAREST),
            ((index % columns) * tile, (index // columns) * tile),
        )
    preview.save(destination / "preview-nearest.png")
    write_json(destination / "generation.json", metadata)


def save_checkpoint(model, scheduler, optimizer, step, settings, fingerprint, output):
    checkpoint = output / "checkpoints" / f"step-{step:08d}"
    checkpoint.mkdir(parents=True, exist_ok=False)
    DDPMPipeline(unet=model, scheduler=scheduler).save_pretrained(
        checkpoint, safe_serialization=True
    )
    state = {
        "step": step,
        "optimizer": optimizer.state_dict(),
        "cpu_rng": torch.get_rng_state(),
        "cuda_rng": (
            torch.cuda.get_rng_state_all() if model.device.type == "cuda" else []
        ),
    }
    torch.save(state, checkpoint / "training_state.pt")
    write_json(
        checkpoint / "training.json",
        {
            "complete": True,
            "global_step": step,
            "dataset_fingerprint": fingerprint,
            "settings": settings,
        },
    )
    return checkpoint


def restore_checkpoint(path, settings, fingerprint, device):
    metadata = json.loads((path / "training.json").read_text(encoding="utf-8"))
    if not metadata.get("complete"):
        raise ValueError("Checkpoint was not completely saved")
    if metadata["dataset_fingerprint"] != fingerprint:
        raise ValueError("Cannot resume against different dataset pixels or filenames")
    # Changing these values would silently change the resumed optimization problem.
    for key in (
        "resolution",
        "batch_size",
        "learning_rate",
        "block_out_channels",
        "layers_per_block",
        "num_train_timesteps",
    ):
        if metadata["settings"][key] != settings[key]:
            raise ValueError(f"Resume configuration changed: {key}")
    model = UNet2DModel.from_pretrained(
        path / "unet", local_files_only=True, use_safetensors=True
    ).to(device)
    scheduler = DDPMScheduler.from_pretrained(path / "scheduler", local_files_only=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
    state = torch.load(
        path / "training_state.pt", map_location="cpu", weights_only=True
    )
    optimizer.load_state_dict(state["optimizer"])
    if state["step"] != metadata["global_step"]:
        raise ValueError("Checkpoint step metadata is inconsistent")
    torch.set_rng_state(state["cpu_rng"])
    if device.type == "cuda" and state["cuda_rng"]:
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return model, scheduler, optimizer, state["step"]


def copy_provenance(source_root, output):
    for name in ("ATTRIBUTION.md", "LICENSE-ASSETS.txt", "manifest.json"):
        source = source_root / name
        if source.is_file():
            shutil.copy2(source, output / name)


def train(settings, output, device, resume=None):
    validate_settings(settings)
    torch.set_num_threads(settings["num_threads"])
    torch.manual_seed(settings["seed"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    dataset_dir = project_path(settings["dataset_dir"]).resolve()
    images, fingerprint = load_images(dataset_dir, settings["resolution"])
    if resume:
        model, scheduler, optimizer, step = restore_checkpoint(
            resume, settings, fingerprint, device
        )
    else:
        model = build_model(settings).to(device)
        scheduler = DDPMScheduler(
            num_train_timesteps=settings["num_train_timesteps"],
            beta_schedule="squaredcos_cap_v2",
            prediction_type="epsilon",
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
        step = 0
    if step >= settings["max_train_steps"]:
        raise ValueError(
            "--steps is the total target step and must exceed resumed step"
        )
    output.mkdir(parents=True, exist_ok=False)
    copy_provenance(dataset_dir.parent, output)
    write_json(output / "config.json", settings)
    info = {
        "status": "training",
        "architecture": "unconditional pixel-space DDPM; random weights, no SDXL or VAE",
        "resolution": settings["resolution"],
        "channels": "RGB on white; no alpha or text conditioning",
        "training_images": len(images),
        "dataset_dir": str(dataset_dir),
        "dataset_fingerprint": fingerprint,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "device": str(device),
        "torch_version": str(torch.__version__),
        "diffusers_version": diffusers.__version__,
        "resumed_from": str(resume) if resume else None,
        "start_step": step,
        "global_step": step,
        "started_at": datetime.now().astimezone().isoformat(),
        "quality": "initial experiment; not a validated or general text-to-image model",
    }
    write_json(output / "run.json", info)
    print(json.dumps(info), flush=True)
    images = images.to(device)
    model.train()
    started = time.monotonic()
    checkpoint = None
    try:
        with (output / "metrics.jsonl").open(
            "x", encoding="utf-8", buffering=1
        ) as metrics:
            while step < settings["max_train_steps"]:
                indices = torch.randint(len(images), (settings["batch_size"],))
                clean = images[indices.to(device)]
                noise = torch.randn_like(clean)
                timesteps = torch.randint(
                    settings["num_train_timesteps"],
                    (len(clean),),
                    device=device,
                    dtype=torch.long,
                )
                noisy = scheduler.add_noise(clean, noise, timesteps)
                optimizer.zero_grad(set_to_none=True)
                prediction = model(noisy, timesteps).sample
                loss = F.mse_loss(prediction.float(), noise.float())
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "Non-finite loss; stopped before updating weights"
                    )
                loss.backward()
                gradient_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                step += 1
                row = {
                    "step": step,
                    "loss": loss.item(),
                    "gradient_norm": gradient_norm.item(),
                    "elapsed_seconds": round(time.monotonic() - started, 3),
                }
                metrics.write(json.dumps(row) + "\n")
                if step == 1 or step % settings["log_every"] == 0:
                    print(json.dumps(row), flush=True)
                if (
                    step % settings["save_every"] == 0
                    or step == settings["max_train_steps"]
                ):
                    checkpoint = save_checkpoint(
                        model, scheduler, optimizer, step, settings, fingerprint, output
                    )
                    samples = sample_images(
                        model,
                        scheduler,
                        settings["sample_count"],
                        settings["num_inference_steps"],
                        settings["seed"],
                        device,
                    )
                    save_samples(
                        samples,
                        output / "samples" / checkpoint.name,
                        {
                            "resolution": settings["resolution"],
                            "global_step": step,
                            "seed": settings["seed"],
                            "num_inference_steps": settings["num_inference_steps"],
                            "mode": "unconditional RGB; no text prompt or alpha output",
                            "checkpoint": str(checkpoint),
                        },
                    )
                    print(
                        f"Checkpoint and native PNG samples saved: {checkpoint}",
                        flush=True,
                    )
        info["status"] = "completed"
    except KeyboardInterrupt:
        if step > 0 and (checkpoint is None or checkpoint.name != f"step-{step:08d}"):
            checkpoint = save_checkpoint(
                model, scheduler, optimizer, step, settings, fingerprint, output
            )
        info["status"] = "interrupted"
        raise
    except Exception as exc:
        info.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        info.update(
            global_step=step,
            latest_checkpoint=str(checkpoint) if checkpoint else None,
            elapsed_seconds=round(time.monotonic() - started, 3),
            peak_gpu_allocated_mb=(
                round(torch.cuda.max_memory_allocated(device) / 1024**2, 1)
                if device.type == "cuda"
                else 0
            ),
        )
        write_json(output / "run.json", info)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    training.add_argument("--resolution", type=int, choices=(16, 32, 64))
    training.add_argument("--dataset", type=Path)
    training.add_argument("--steps", type=int)
    training.add_argument("--output", type=Path)
    training.add_argument("--resume", type=Path)
    training.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    sampling = commands.add_parser("sample")
    sampling.add_argument("--checkpoint", type=Path, required=True)
    sampling.add_argument("--output", type=Path, required=True)
    sampling.add_argument("--count", type=int, default=16)
    sampling.add_argument("--steps", type=int, default=100)
    sampling.add_argument("--seed", type=int, default=42)
    sampling.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    device = select_device(args.device)
    if args.command == "train":
        settings = json.loads(args.config.read_text(encoding="utf-8"))
        for argument, key in (
            ("resolution", "resolution"),
            ("dataset", "dataset_dir"),
            ("steps", "max_train_steps"),
        ):
            value = getattr(args, argument)
            if value is not None:
                settings[key] = str(value) if isinstance(value, Path) else value
        output = args.output or (
            PROJECT
            / "output"
            / f"native-ddpm-{settings['resolution']}"
            / datetime.now().strftime("%Y%m%d-%H%M%S")
        )
        report = train(
            settings,
            output.resolve(),
            device,
            args.resume.resolve() if args.resume else None,
        )
        print(json.dumps(report, indent=2), flush=True)
    else:
        if args.count < 1 or args.steps < 1:
            parser.error("Sample count and steps must be positive")
        torch.set_num_threads(4)
        pipeline = DDPMPipeline.from_pretrained(
            args.checkpoint, local_files_only=True, use_safetensors=True
        ).to(device)
        if args.steps > pipeline.scheduler.config.num_train_timesteps:
            parser.error("Inference steps exceed diffusion training timesteps")
        images = sample_images(
            pipeline.unet, pipeline.scheduler, args.count, args.steps, args.seed, device
        )
        save_samples(
            images,
            args.output.resolve(),
            {
                "resolution": pipeline.unet.config.sample_size,
                "seed": args.seed,
                "num_inference_steps": args.steps,
                "checkpoint": str(args.checkpoint.resolve()),
                "mode": "unconditional RGB; no text prompt or alpha output",
            },
        )
        copy_provenance(args.checkpoint.resolve().parent.parent, args.output.resolve())
        print(f"Native PNGs saved: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
