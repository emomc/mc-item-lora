# Native 16x16 Cookery DDPM On ModelScope

This is a local noncommercial experiment using 171 CC BY-NC-SA 4.0 icons.
Keep the source attribution and asset license. This is not an SDXL model,
not a LoRA, and not a text-conditioned image generator. Output is native
16x16 RGB on white, not transparent PNG artwork.

## Upload And Extract

Connect the running GPU instance in ModelScope Code Editor. Upload
`cookery-native-16-cloud.zip` to `/mnt/workspace` using the file explorer.
Do not upload the complete Windows project, its virtual environment,
account files, logs, or the SDXL checkpoint.

In a cloud terminal, extract into a NEW directory, then enter it:

```bash
cd /mnt/workspace
python -m zipfile -e cookery-native-16-cloud.zip cookery-native-16
cd cookery-native-16
```

Do not extract a second copy over a directory you have already edited.
The archive contains an explicit allowlist of scripts, configuration,
native PNGs, captions, and dataset attribution. It contains no pretrained
weights, login data, or local training logs.

## Check, Install, Smoke Test

```bash
python cloud.py check
python cloud.py setup
python cloud.py smoke
```

`check` only tests the existing GPU. `setup` creates `.venv-cloud` using
`--system-site-packages`, reuses the platform PyTorch/ROCm, and installs the
small Python dependencies listed in `requirements-cloud.txt` in the venv.
A pip constraint prevents selecting a different PyTorch build. Do not
install a CUDA PyTorch wheel over the platform ROCm build.

`smoke` performs eight actual GPU training updates, saves a checkpoint,
and exports sample images. It does not start a long training job.
An import or ROCm kernel error must be resolved before further training;
matrix multiplication alone does not prove complete training compatibility.

## Train

After the smoke test succeeds:

```bash
python cloud.py train --steps 1000
```

Training reads the included original-size RGB dataset, without enlargement,
cropping, or resizing. Captions are preserved but are not used by this
unconditional model. Each invocation creates a new timestamped directory
under `output/native-ddpm-16/`, without overwriting old runs.

To resume, use an existing checkpoint and a larger TOTAL target step:

```bash
python cloud.py train --steps 3000 --resume output/native-ddpm-16/RUN/checkpoints/step-00001000
```

Replace `RUN` with your actual run directory. Optimizer and RNG state are
included. Speed comparisons should use the same batch size, step count,
sampling schedule, and FP32 precision. Compare `run.json` elapsed time;
environment startup and dependency installation are not included.
No claim is made that a cloud GPU is faster than the local RTX 5060 Laptop.

## Download Results

Download the run directory before stopping the instance. Important files:

- `run.json` and `metrics.jsonl`: completion status and training measurements.
- `checkpoints/step-XXXXXXXX/`: model, scheduler, optimizer, and RNG state.
- `samples/step-XXXXXXXX/item-*.png`: real native 16x16 samples.
- `samples/step-XXXXXXXX/preview-nearest.png`: enlarged contact sheet only.
- Copied attribution, asset license, and source manifest.

Example result archive, after replacing `RUN`:

```bash
python -m zipfile -c cookery-results.zip output/native-ddpm-16/RUN
```

The first 1,000 steps are a pipeline experiment, not a quality guarantee.
The dataset is small and cooking-focused, all images are used for this run,
and no held-out validation/generalization score is claimed.

The original staging manifest describes preparation-time status. Current
training state is in each run's `run.json`. Retain `ATTRIBUTION.md` and
`LICENSE-ASSETS.txt`; preparing this bundle does not determine model/output
licensing.
