# Start the server with a context-length preset.
# Usage:
#   .\scripts\start-context.ps1 -Preset 128k
#   .\scripts\start-context.ps1 -Preset 1m -NoWait
param(
    [ValidateSet("32k", "128k", "256k", "1m")]
    [string]$Preset = "1m",
    [switch]$NoWait,
    [switch]$UseVolume
)

$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)

$presets = @{
    "32k"  = @{ CTX = "32768";   KV = "q8_0"; Cache = "14336" }
    "128k" = @{ CTX = "131072";  KV = "q8_0"; Cache = "13312" }
    "256k" = @{ CTX = "262144";  KV = "q4_0"; Cache = "12288" }
    "1m"   = @{ CTX = "1048576"; KV = "q4_0"; Cache = "9216"  }
}

$p = $presets[$Preset]
$env:CTX_SIZE = $p.CTX
$env:KV_TYPE = $p.KV
$env:MOE_CACHE_MIB = $p.Cache
$env:LAZY_MODE = "on"
$env:LOAD_MODE = "mmap"

Write-Host ("Starting preset '{0}': ctx={1}, kv={2}, moe-cache={3} MiB" -f $Preset, $p.CTX, $p.KV, $p.Cache) -ForegroundColor Cyan
if ($UseVolume) {
    docker volume inspect qwen4-models 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "volume 'qwen4-models' not found. Run scripts/02b-import-models.ps1 first."
    }
    $env:COMPOSE_FILE = "docker-compose.yml;docker-compose.volume.yml"
    Write-Host "Using Docker volume 'qwen4-models'." -ForegroundColor DarkGray
} else {
    Remove-Item Env:\COMPOSE_FILE -ErrorAction SilentlyContinue
}
docker compose up -d --force-recreate
if ($LASTEXITCODE -ne 0) { throw "docker compose up failed" }

$port = 8080
$envFile = Join-Path (Get-Location) ".env"
if (Test-Path $envFile) {
    $m = Select-String -Path $envFile -Pattern '^PORT=(\d+)' | Select-Object -First 1
    if ($m) { $port = [int]$m.Matches[0].Groups[1].Value }
}
if ($env:PORT) { $port = [int]$env:PORT }

if ($NoWait) {
    Write-Host "Started in background. API will be http://127.0.0.1:$port/v1 when loading finishes." -ForegroundColor Yellow
    exit 0
}

Write-Host "Waiting for http://127.0.0.1:$port/health (loading 20GB+ takes 10-15 min on Windows bind mounts) ..." -ForegroundColor Yellow
$deadline = (Get-Date).AddMinutes(45)
while ((Get-Date) -lt $deadline) {
    try {
        $r = Invoke-WebRequest -Uri "http://127.0.0.1:$port/health" -TimeoutSec 5 -UseBasicParsing
        if ($r.StatusCode -eq 200) {
            Write-Host "Ready: http://127.0.0.1:$port/v1 (model qwen4-35b-a3b)" -ForegroundColor Green
            exit 0
        }
    } catch { }
    Start-Sleep -Seconds 5
}

Write-Host "Startup timeout. Recent logs:" -ForegroundColor Red
docker compose logs --tail 60
exit 1
