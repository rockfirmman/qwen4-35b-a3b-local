# Verify downloaded model files against _manifest.json (SHA-256).
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)

$root = "models/Qwen4-35B-A3B-GGUF"
$manifestPath = Join-Path $root "_manifest.json"
if (-not (Test-Path $manifestPath)) { throw "missing $manifestPath" }

$manifest = Get-Content $manifestPath -Raw | ConvertFrom-Json
foreach ($f in $manifest.files) {
    $path = Join-Path $root $f.path
    if (-not (Test-Path $path)) { Write-Host "MISSING $($f.path)" -ForegroundColor Red; continue }
    Write-Host "hashing $($f.path) ..." -ForegroundColor DarkGray
    $h = (Get-FileHash -Algorithm SHA256 $path).Hash.ToLower()
    if ($h -eq $f.sha256.ToLower()) {
        Write-Host "OK   $($f.path)" -ForegroundColor Green
    } else {
        Write-Host "FAIL $($f.path)" -ForegroundColor Red
        Write-Host "  expected $($f.sha256)"
        Write-Host "  actual   $h"
    }
}
