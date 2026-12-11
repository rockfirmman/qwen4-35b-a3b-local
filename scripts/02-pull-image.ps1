# Pull the llama.cpp CUDA server image and export it to .\images as a tar file.
# Native tools write progress/warnings to stderr; do not turn those into terminating errors.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)

$image = if ($env:LLAMA_IMAGE) { $env:LLAMA_IMAGE } else { "ghcr.io/ggml-org/llama.cpp:server-cuda" }
$imagesDir = Join-Path (Get-Location) "images"
New-Item -ItemType Directory -Force $imagesDir | Out-Null

# Make sure the Docker daemon is up (Docker Desktop on Windows).
docker info 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    $exe = "C:\Program Files\Docker\Docker\Docker Desktop.exe"
    if (-not (Test-Path $exe)) { throw "Docker Desktop not found at $exe" }
    Write-Host "Starting Docker Desktop ..." -ForegroundColor Yellow
    Start-Process $exe
    $ok = $false
    for ($i = 0; $i -lt 60; $i++) {
        Start-Sleep -Seconds 3
        docker info 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { $ok = $true; break }
    }
    if (-not $ok) { throw "Docker daemon did not start within 3 minutes" }
}

Write-Host "Pulling $image ..." -ForegroundColor Cyan
docker pull $image
if ($LASTEXITCODE -ne 0) { throw "docker pull failed" }

$inspect = docker image inspect $image | ConvertFrom-Json
$version = $inspect[0].Config.Labels.'org.opencontainers.image.version'
if (-not $version) { $version = "unknown" }
$tar = Join-Path $imagesDir "llama-cpp-server-cuda-$version.tar"

if ((Test-Path $tar) -and ((Get-Item $tar).Length -gt 1GB)) {
    Write-Host "Image tar already exists: $tar" -ForegroundColor DarkGray
} else {
    Write-Host "Exporting image to $tar ..." -ForegroundColor Cyan
    docker save $image -o $tar
}

Write-Host ""
Write-Host "Image ready." -ForegroundColor Green
$created = $inspect[0].Config.Labels.'org.opencontainers.image.created'
$bytes = $inspect[0].Size
Write-Host "tag:          $image"
Write-Host "version:      $version"
Write-Host "created:      $created"
Write-Host "uncompressed: $bytes bytes"
Write-Host "tar:          $tar"
