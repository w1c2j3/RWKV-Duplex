param(
    [string]$Config = "configs/default.yaml",
    [string]$Model = "",
    [string]$BindHost = "",
    [int]$Port = 0,
    [switch]$Mock
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    $Python = "python"
}

$ArgsList = @("-m", "rwkv_duplex.server.app", "--config", $Config)
if ($Model -ne "") { $ArgsList += @("--model", $Model) }
if ($BindHost -ne "") { $ArgsList += @("--host", $BindHost) }
if ($Port -gt 0) { $ArgsList += @("--port", "$Port") }
if ($Mock) { $ArgsList += "--mock" }

Write-Host "Starting RWKV-Full-Duplex WebRTC server..." -ForegroundColor Cyan
& $Python @ArgsList
