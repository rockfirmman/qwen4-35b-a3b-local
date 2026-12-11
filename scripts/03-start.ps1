# Start the Qwen4 server (default: 1M context) and wait until /health is ready.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)

$port = 8080
$envFile = Join-Path (Get-Location) ".env"
if (Test-Path $envFile) {
    $m = Select-String -Path $envFile -Pattern '^PORT=(\d+)' | Select-Object -First 1
    if ($m) { $port = [int]$m.Matches[0].Groups[1].Value }
}
if ($env:PORT) { $port = [int]$env:PORT }

Write-Host "docker compose up -d ..." -ForegroundColor Cyan
docker compose up -d
if ($LASTEXITCODE -ne 0) { throw "docker compose up failed" }

Write-Host "Waiting for http://127.0.0.1:$port/health (first load can take several minutes) ..." -ForegroundColor Yellow
$deadline = (Get-Date).AddMinutes(30)
$ready = $false
while ((Get-Date) -lt $deadline) {
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:$port/health" -TimeoutSec 5 -UseBasicParsing
        if ($r.StatusCode -eq 200) { $ready = $true; break }
    } catch { }
    Start-Sleep -Seconds 5
}

if (-not $ready) {
    Write-Host "Server did not become healthy. Recent logs:" -ForegroundColor Red
    docker compose logs --tail 80
    throw "startup timeout"
}

Write-Host ""
Write-Host "Qwen4-35B-A3B is up." -ForegroundColor Green
Write-Host "  OpenAI API : http://127.0.0.1:$port/v1"
Write-Host "  Web UI     : http://127.0.0.1:$port/"
Write-Host "  Model name : qwen4-35b-a3b"
docker compose logs --tail 20
