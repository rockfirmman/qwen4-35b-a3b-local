# Summarize all bench-results/*.json into a table.
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)

$rows = Get-ChildItem bench-results/*.json -ErrorAction SilentlyContinue |
    ForEach-Object { Get-Content $_.FullName -Raw | ConvertFrom-Json } |
    Sort-Object prompt_n

$rows | Select-Object tag, requested, prompt_n, prompt_tps, predicted_n, predicted_tps, wall_seconds |
    Format-Table -AutoSize
