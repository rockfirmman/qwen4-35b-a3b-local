# Benchmark the running server through the OpenAI-compatible API.
# Usage:
#   .\scripts\04-benchmark.ps1                      # ~512-token prompt
#   .\scripts\04-benchmark.ps1 -PromptTokens 32768
#   .\scripts\04-benchmark.ps1 -PromptTokens 131072 -MaxTokens 128
param(
    [int]$PromptTokens = 512,
    [int]$MaxTokens = 256,
    [switch]$ReasoningOff
)

$ErrorActionPreference = "Stop"
$port = 8080
$envFile = Join-Path (Split-Path $PSScriptRoot -Parent) ".env"
if (Test-Path $envFile) {
    $m = Select-String -Path $envFile -Pattern '^PORT=(\d+)' | Select-Object -First 1
    if ($m) { $port = [int]$m.Matches[0].Groups[1].Value }
}
if ($env:PORT) { $port = [int]$env:PORT }
$url = "http://127.0.0.1:$port/v1/chat/completions"

# ~4 characters per token for English filler text.
$filler = "The quick brown fox jumps over the lazy dog while the old engine keeps running. "
$repeat = [math]::Max(1, [int]([math]::Ceiling(($PromptTokens * 4.0) / $filler.Length)))
$sb = New-Object System.Text.StringBuilder
for ($i = 0; $i -lt $repeat; $i++) { [void]$sb.Append($filler) }
# A unique nonce at the very start defeats llama.cpp prefix caching, so each run
# measures a full prefill at the requested length instead of reusing KV.
$nonce = [guid]::NewGuid().ToString("N")
$prompt = "Session $nonce. " + $sb.ToString() + "`n`nWrite a detailed 300-word technical explanation of mixture-of-experts language models. Do not stop early."

$kwargs = @{}
if ($ReasoningOff) { $kwargs["enable_thinking"] = $false }

$body = @{
    model       = "qwen4-35b-a3b"
    messages    = @(@{ role = "user"; content = $prompt })
    max_tokens  = $MaxTokens
    temperature = 0.7
    stream      = $false
}
if ($kwargs.Count -gt 0) { $body["chat_template_kwargs"] = $kwargs }

Write-Host ("Sending ~{0} prompt tokens, generating up to {1} tokens ..." -f $PromptTokens, $MaxTokens) -ForegroundColor Cyan
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$resp = Invoke-RestMethod -Uri $url -Method Post -ContentType "application/json" `
    -Body ($body | ConvertTo-Json -Depth 6 -Compress) -TimeoutSec 7200
$sw.Stop()

Write-Host ""
Write-Host "Wall time: $([math]::Round($sw.Elapsed.TotalSeconds, 2)) s" -ForegroundColor Green
if ($resp.timings) {
    $t = $resp.timings
    Write-Host ("Prompt : {0} tokens, {1:N1} tok/s" -f $t.prompt_n, $t.prompt_per_second)
    Write-Host ("Decode : {0} tokens, {1:N1} tok/s" -f $t.predicted_n, $t.predicted_per_second)
} else {
    Write-Host "Server did not return timings; response:"
}
Write-Host ""
Write-Host "Answer preview:"
$content = $resp.choices[0].message.content
if ($content) { Write-Host ($content.Substring(0, [math]::Min(400, $content.Length))) }
