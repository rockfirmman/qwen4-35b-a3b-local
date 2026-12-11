# One-time import of .\models into the Docker named volume "qwen4-models".
# The canonical weights stay in the project folder; the volume is a faster
# derived copy used by start-context.ps1 -UseVolume.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)

$volume = "qwen4-models"
$image = if ($env:LLAMA_IMAGE) { $env:LLAMA_IMAGE } else { "ghcr.io/ggml-org/llama.cpp:server-cuda" }
$source = "models/Qwen4-35B-A3B-GGUF"
$marker = "/models/Qwen4-35B-A3B-GGUF/_manifest.json"

if (-not (Test-Path $source)) { throw "missing $source; run 01-download-model.ps1 first" }

docker volume create $volume | Out-Null

docker run --rm -v "${volume}:/models" --entrypoint /bin/sh $image -c "test -f $marker"
if ($LASTEXITCODE -eq 0) {
    Write-Host "Volume '$volume' already contains the model. Skipping import." -ForegroundColor Green
    exit 0
}

Write-Host "Starting import container ..." -ForegroundColor Cyan
docker rm -f qwen4-import *> $null
docker run -d --name qwen4-import --entrypoint /bin/sh -v "${volume}:/models" $image -c "sleep 3600"
if ($LASTEXITCODE -ne 0) { throw "failed to start import container" }

Write-Host "Copying 31GB (about 10-20 minutes) ..." -ForegroundColor Yellow
docker cp $source qwen4-import:/models/
$code = $LASTEXITCODE

docker rm -f qwen4-import *> $null

if ($code -ne 0) { throw "docker cp failed" }
Write-Host "Import complete." -ForegroundColor Green
Write-Host "Use: .\scripts\start-context.ps1 -Preset 128k -UseVolume"
