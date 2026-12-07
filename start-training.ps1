param(
    [ValidateSet(16, 32, 64)]
    [int]$Resolution = 16,
    [ValidateRange(1, 1000000)]
    [int]$Steps = 1000,
    [string]$Dataset = "",
    [string]$OutputDir = "",
    [string]$Resume = "",
    [ValidateSet("auto", "cuda", "cpu")]
    [string]$Device = "auto"
)

$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot "tools\kohya_ss\.venv\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "scripts\native_ddpm.py"
if (-not (Test-Path -LiteralPath $python)) {
    throw "The existing Python environment was not found: $python"
}
if ($Resolution -ne 16 -and [string]::IsNullOrWhiteSpace($Dataset)) {
    throw "The prepared Cookery set is native 16x16. For $Resolution, supply -Dataset with matching RGB PNGs; no images will be resized."
}

$arguments = @(
    "-X", "utf8", $script, "train",
    "--resolution", "$Resolution",
    "--steps", "$Steps",
    "--device", $Device
)
if ($Dataset) { $arguments += @("--dataset", $Dataset) }
if ($OutputDir) { $arguments += @("--output", $OutputDir) }
if ($Resume) { $arguments += @("--resume", $Resume) }

Write-Host "Native ${Resolution}x${Resolution} unconditional DDPM, trained from random weights."
Write-Host "RGB on white; no resize, SDXL, VAE, text conditioning, or alpha output."
& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "Native training exited with code $LASTEXITCODE" }
