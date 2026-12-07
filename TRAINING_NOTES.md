# Minecraft Native Pixel DDPM

## Active Training Route

Switched with user approval on 2026-10-31 to a small, unconditional
pixel-space DDPM, trained from random weights. This is not SDXL, a LoRA, or
a pretrained text-to-image base model. It uses Diffusers' `UNet2DModel`,
`DDPMScheduler`, and `DDPMPipeline`.

- Native input and output: 16x16 RGB on white.
- No VAE, enlargement, cropping, or downscaling in training or PNG export.
- Random same-domain generation only; no prompt/name control or alpha output.
- Network widths: 64/128/128, two layers per block, FP32, batch 16, AdamW.
- Initial run: 1,000 optimizer steps, checkpoints every 500 steps.
- Existing environment: `tools/kohya_ss/.venv/Scripts/python.exe`,
  PyTorch 2.7.0+cu128, Diffusers 0.32.2. No new packages are required.
- Hardware: RTX 5060 Laptop GPU, 8 GB VRAM.

The prior SDXL checkpoint and Kohya tools remain untouched. Their old GUI
launcher is now `start-sdxl-gui.ps1`. The installed SDXL implementation cannot
use a 16x16 canvas; its shape report is retained at
`dataset/reports/sdxl-native-resolution-check.json`.

## Train

From `D:\AI\EMCGOP\mc-item-lora`:

```powershell
.\start-training.ps1
```

Equivalent explicit invocation:

```powershell
.\start-training.ps1 -Resolution 16 -Steps 1000 -Device cuda
```

Settings are in `configs/native-ddpm-16.json`. Each invocation makes a new
timestamped run under `output/native-ddpm-16/`; existing output folders are
never overwritten. The command runs training in the current terminal, not
the old Kohya GUI. Ctrl+C attempts to save a resumable checkpoint.

The model also supports native 32x32/64x64 shapes. These require explicitly
supplying matching RGB source PNGs with `-Dataset`; the 16x16 Cookery set is
not enlarged to stand in for higher-resolution artwork.

## Files And Resume

Each run contains:

- `run.json`: status, dataset hash, step count, versions, elapsed time, GPU use.
- `metrics.jsonl`: per-step training MSE and gradient norm.
- `checkpoints/step-XXXXXXXX/`: Diffusers pipeline with safetensors weights,
  scheduler, optimizer/RNG state, and completion metadata.
- `samples/step-XXXXXXXX/item-*.png`: actual native 16x16 RGB samples.
- `samples/step-XXXXXXXX/preview-nearest.png`: enlarged contact sheet only.
- Source manifest, attribution, and asset license notice.

To continue a completed 1,000-step run to a total of 3,000 steps, replace
`RUN` with the run directory name:

```powershell
.\start-training.ps1 -Steps 3000 -Resume ".\output\native-ddpm-16\RUN\checkpoints\step-00001000"
```

Resume writes a new run directory. It restores optimizer and RNG state and
rejects changed dataset pixels, filenames, or incompatible training settings.
`-Steps` is a total target, not an additional step count.

## Generate

Use a completed checkpoint directory:

```powershell
.\generate-items.ps1 -Checkpoint ".\output\native-ddpm-16\RUN\checkpoints\step-00001000" -Count 16 -Seed 123
```

Each call writes a new `output/generated-TIMESTAMP/` directory. Generation is
local-only, with random noise controlled by the seed, not a text prompt.
Native PNGs stay 16x16; only the contact-sheet preview is enlarged.

## Dataset And Scope

The trainer reads `dataset/prepared/cookery-16x16/rgb/` directly and verifies
PNG hashes against its manifest. All 171 unique static images are used in
this initial pipeline experiment. No held-out validation score is claimed.
Related variants should be grouped before a future train/validation split.
Training loss is not an image-quality or generalization metric.

Unmodified transparent PNGs remain in `rgba/`. RGB copies are explicitly
composited on white. Captions remain available for future conditional work
but are not used by this unconditional model; `kc_item16` is not an active
prompt trigger. A 171-image cooking-item set is small and specialized:
memorization, poor novelty, and incoherent initial generations are real risks.
Neither a short smoke test nor 1,000 steps establishes production quality.

The dataset preparation manifest/audit describe their historical staging
state. The run's `run.json` records whether training actually completed.
Source commit: `2f4e386ce23f49a385ddf003c67fc6415c55417a`.
The original repository is never modified by training.

Assets: Copyright (c) 2025, Kaleidoscope Official Production Team;
CC BY-NC-SA 4.0, not the mod code's BSD license. Keep this experiment local
and noncommercial, retain attribution and applicable license obligations.
No conclusion about model/output licensing follows from these scripts.

## Tests

```powershell
.\tools\kohya_ss\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
```

Tests cover exact native pixels, alpha/size rejection, manifest integrity,
16/32/64 U-Net shapes, checkpoint reload, deterministic CPU resume equivalence,
and native RGB sample export. These are engineering tests, not quality evals.
