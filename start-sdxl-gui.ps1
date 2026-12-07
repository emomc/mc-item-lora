param(
    [ValidateSet(16, 32, 64)]
    [int]$Resolution = 64
)

$ErrorActionPreference = "Stop"

if ($Resolution -eq 16) {
    throw "Native 16x16 fails the installed Kohya SDXL U-Net shape check. The 16x16 dataset is staged in dataset\prepared\cookery-16x16. Choose a compatible model or explicitly approve a larger training canvas first; no settings were changed."
}

$projectRoot = $PSScriptRoot
$kohyaDir = Join-Path $projectRoot "tools\kohya_ss"
$configPath = Join-Path $kohyaDir "config.toml"
$pythonPath = Join-Path $kohyaDir ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $configPath)) {
    throw "Kohya config was not found: $configPath"
}
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw "Kohya Python environment was not found: $pythonPath"
}

$config = [System.IO.File]::ReadAllText($configPath)
$sectionPattern = [regex]::new(
    '(?ms)^\[basic\]\r?\n.*?(?=^\[|\z)'
)
$basicMatch = $sectionPattern.Match($config)
if (-not $basicMatch.Success) {
    throw "The [basic] section was not found in $configPath"
}

$basic = $basicMatch.Value
$resolutionPattern = [regex]::new('(?m)^max_resolution\s*=\s*"[^"]+"\s*$')
$bucketPattern = [regex]::new('(?m)^enable_bucket\s*=\s*(true|false)\s*$')
if ($resolutionPattern.Matches($basic).Count -ne 1) {
    throw "Expected exactly one max_resolution setting in the [basic] section."
}
if ($bucketPattern.Matches($basic).Count -ne 1) {
    throw "Expected exactly one enable_bucket setting in the [basic] section."
}

$basic = $resolutionPattern.Replace(
    $basic,
    "max_resolution = `"$Resolution,$Resolution`"",
    1
)
$basic = $bucketPattern.Replace($basic, "enable_bucket = false", 1)
$updatedConfig = $config.Substring(0, $basicMatch.Index) +
    $basic +
    $config.Substring($basicMatch.Index + $basicMatch.Length)
[System.IO.File]::WriteAllText(
    $configPath,
    $updatedConfig,
    [System.Text.UTF8Encoding]::new($false)
)

$port = 7860
while ($port -le 7899) {
    $listener = [System.Net.Sockets.TcpListener]::new(
        [System.Net.IPAddress]::Loopback,
        $port
    )
    try {
        $listener.Start()
        $listener.Stop()
        break
    } catch {
        $listener.Stop()
        $port++
    }
}
if ($port -gt 7899) {
    throw "No free GUI port was found between 7860 and 7899."
}

$stdoutPath = Join-Path $projectRoot "logs\kohya-gui-$Resolution-$port.out.log"
$stderrPath = Join-Path $projectRoot "logs\kohya-gui-$Resolution-$port.err.log"
$quotedConfigPath = '"' + $configPath + '"'
$arguments = "kohya_gui.py --noverify --config $quotedConfigPath --listen 127.0.0.1 --server_port $port --inbrowser"
Start-Process `
    -FilePath $pythonPath `
    -ArgumentList $arguments `
    -WorkingDirectory $kohyaDir `
    -WindowStyle Hidden `
    -RedirectStandardOutput $stdoutPath `
    -RedirectStandardError $stderrPath

Write-Host "Kohya GUI starting with ${Resolution}x${Resolution} experimental SDXL canvas."
Write-Host "Opening this GUI does not start training. Tiny-resolution quality and VRAM usage are unverified."
Write-Host "Open http://127.0.0.1:$port"
