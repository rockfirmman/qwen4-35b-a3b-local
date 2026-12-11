# Download Qwen4-35B-A3B GGUF weights into .\models (ModelScope, resumable).
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)

$repo = "unsloth/Qwen4-35B-A3B-GGUF"
$dest = "models/Qwen4-35B-A3B-GGUF"

Write-Host "Downloading Qwen4-35B-A3B UD-IQ4_XS (~32 GB) from ModelScope ..." -ForegroundColor Cyan
Write-Host "Interrupted downloads resume automatically; rerun this script if needed." -ForegroundColor DarkGray

python -u scripts/download_model.py `
    --repo $repo `
    --include "UD-IQ4_XS/*" "mmproj-F16.gguf" `
    --dest $dest `
    --workers 2

if ($LASTEXITCODE -ne 0) {
    throw "download failed (exit $LASTEXITCODE). Run this script again to resume."
}

Write-Host ""
Write-Host "Done. Files:" -ForegroundColor Green
Get-ChildItem -Recurse $dest | Where-Object { -not $_.PSIsContainer } |
    Select-Object FullName, @{n = "GB"; e = { [math]::Round($_.Length / 1GB, 2) } } |
    Format-Table -AutoSize
