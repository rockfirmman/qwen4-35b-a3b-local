# 32K-context speed preset (kept for convenience; same as start-context.ps1 -Preset 32k).
$ErrorActionPreference = "Continue"
& (Join-Path $PSScriptRoot "start-context.ps1") -Preset 32k
