$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$localDir = Join-Path $projectRoot "models\sdxl-base-hf"
New-Item -ItemType Directory -Force -Path $localDir | Out-Null

$modelPath = Join-Path $localDir "sd_xl_base_1.0.safetensors"
$aria2 = Get-Command aria2c -ErrorAction SilentlyContinue

if ($null -eq $aria2) {
    $wingetPackages = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages"
    $aria2 = Get-ChildItem $wingetPackages -Directory -Filter "aria2.aria2_*" -ErrorAction SilentlyContinue |
        ForEach-Object { Get-ChildItem $_.FullName -File -Filter "aria2c.exe" -Recurse -ErrorAction SilentlyContinue } |
        Select-Object -First 1
}

$modelUrl = "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/resolve/main/sd_xl_base_1.0.safetensors?download=true"
$expectedBytes = 6938078334

if ($null -ne $aria2) {
    $aria2Path = if ($aria2.Source) { $aria2.Source } else { $aria2.FullName }
    & $aria2Path `
        --no-conf=true `
        --all-proxy="http://127.0.0.1:7890" `
        --continue=true `
        --split=8 `
        --max-connection-per-server=8 `
        --min-split-size=1M `
        --file-allocation=none `
        --connect-timeout=30 `
        --timeout=120 `
        --max-tries=0 `
        --retry-wait=5 `
        --auto-file-renaming=false `
        --dir=$localDir `
        --out="sd_xl_base_1.0.safetensors" `
        $modelUrl

    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
else {
    $uv = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Links\uv.exe"
    if (-not (Test-Path $uv)) {
        $uvCommand = Get-Command uv -ErrorAction SilentlyContinue
        if ($null -eq $uvCommand) {
            throw "Install aria2 or uv, then rerun this script to resume the model download."
        }
        $uv = $uvCommand.Source
    }

    $env:HF_HUB_DISABLE_XET = "1"
    & $uv tool run --with "huggingface_hub[hf_xet]" hf download `
        stabilityai/stable-diffusion-xl-base-1.0 `
        sd_xl_base_1.0.safetensors `
        --local-dir $localDir `
        --max-workers 8

    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

$actualBytes = (Get-Item $modelPath).Length

if ($actualBytes -ne $expectedBytes) {
    throw "Downloaded model size mismatch: expected $expectedBytes bytes, found $actualBytes."
}

Write-Host "SDXL Base is ready: $modelPath"
