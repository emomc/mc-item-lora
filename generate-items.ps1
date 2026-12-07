param(
    [Parameter(Mandatory = $true)]
    [string]$Checkpoint,
    [ValidateRange(1, 64)]
    [int]$Count = 16,
    [ValidateRange(1, 1000)]
    [int]$Steps = 100,
    [int]$Seed = 42,
    [string]$OutputDir = "",
    [ValidateSet("auto", "cuda", "cpu")]
    [string]$Device = "auto"
)

$ErrorActionPreference = "Stop"
$python = Join-Path $PSScriptRoot "tools\kohya_ss\.venv\Scripts\python.exe"
$script = Join-Path $PSScriptRoot "scripts\native_ddpm.py"
if (-not $OutputDir) {
    $OutputDir = Join-Path $PSScriptRoot ("output\generated-" + (Get-Date -Format "yyyyMMdd-HHmmss"))
}
& $python -X utf8 $script sample `
    --checkpoint $Checkpoint --output $OutputDir `
    --count $Count --steps $Steps --seed $Seed --device $Device
if ($LASTEXITCODE -ne 0) { throw "Generation exited with code $LASTEXITCODE" }
