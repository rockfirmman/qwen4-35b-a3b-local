# One-shot benchmark against the running server; saves a JSON result.
# Usage:
#   .\scripts\bench-one.ps1 -PromptTokens 131072 -MaxTokens 32 -Tag "1m-preset-128k"
param(
    [Parameter(Mandatory = $true)][int]$PromptTokens,
    [int]$MaxTokens = 32,
    [string]$Tag = "run",
    [switch]$ReasoningOff
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

$port = 8080
if (Test-Path ".env") {
    $m = Select-String -Path ".env" -Pattern '^PORT=(\d+)' | Select-Object -First 1
    if ($m) { $port = [int]$m.Matches[0].Groups[1].Value }
}
$url = "http://127.0.0.1:$port/v1/chat/completions"

$filler = "The quick brown fox jumps over the lazy dog while the old engine keeps running. "
$repeat = [math]::Max(1, [int]([math]::Ceiling(($PromptTokens * 4.0) / $filler.Length)))
$sb = New-Object System.Text.StringBuilder
for ($i = 0; $i -lt $repeat; $i++) { [void]$sb.Append($filler) }
$nonce = [guid]::NewGuid().ToString("N")
$prompt = "Session $nonce. " + $sb.ToString() + "`n`nSummarize the text above in one short paragraph."

$body = @{
    model       = "qwen4-35b-a3b"
    messages    = @(@{ role = "user"; content = $prompt })
    max_tokens  = $MaxTokens
    temperature = 0.7
    stream      = $false
}
if ($ReasoningOff) { $body["chat_template_kwargs"] = @{ enable_thinking = $false } }

Write-Host ("[{0}] sending ~{1} prompt tokens, max {2} output ..." -f $Tag, $PromptTokens, $MaxTokens) -ForegroundColor Cyan
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$resp = Invoke-RestMethod -Uri $url -Method Post -ContentType "application/json" `
    -Body ($body | ConvertTo-Json -Depth 6 -Compress) -TimeoutSec 14400
$sw.Stop()

$t = $resp.timings
$row = [pscustomobject]@{
    tag             = $Tag
    requested       = $PromptTokens
    prompt_n        = $t.prompt_n
    prompt_ms       = [math]::Round($t.prompt_ms, 1)
    prompt_tps      = [math]::Round($t.prompt_per_second, 1)
    predicted_n     = $t.predicted_n
    predicted_ms    = [math]::Round($t.predicted_ms, 1)
    predicted_tps   = [math]::Round($t.predicted_per_second, 1)
    wall_seconds    = [math]::Round($sw.Elapsed.TotalSeconds, 1)
}

New-Item -ItemType Directory -Force bench-results | Out-Null
$file = "bench-results/$Tag.json"
$json = $row | ConvertTo-Json
[System.IO.File]::WriteAllText((Join-Path (Get-Location) $file), $json, (New-Object System.Text.UTF8Encoding($false)))
Write-Host ""
$row | Format-List
Write-Host "saved: $file" -ForegroundColor Green
