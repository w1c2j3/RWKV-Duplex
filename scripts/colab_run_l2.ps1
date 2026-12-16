param(
    [ValidateSet("smoke", "prepare", "train", "all")]
    [string]$Mode = "smoke",
    [ValidateSet("T4", "L4", "A100")]
    [string]$Gpu = "L4",
    [string]$ModelFile = "rwkv7-g1n-2.9b-20261212-ctx65536.pth",
    [int]$MaxClips = 150,
    [ValidateSet("2.1", "2.2", "2.3", "all")]
    [string]$Stage = "all",
    [int]$Steps21 = 400,
    [int]$Steps22 = 800,
    [int]$Steps23 = 400,
    [string]$SessionName = "rwkv-l2-train",
    [string]$Proxy = "",
    [string]$ColabExe = "",
    [switch]$KeepSession
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
if ($ColabExe -eq "") {
    if ($env:COLAB_EXE -and (Test-Path $env:COLAB_EXE)) {
        $ColabExe = $env:COLAB_EXE
    } else {
        $cmd = Get-Command colab -ErrorAction SilentlyContinue
        if ($cmd) { $ColabExe = $cmd.Source }
    }
}
if ($ColabExe -eq "" -or -not (Test-Path $ColabExe)) {
    throw "colab CLI not found on PATH. Pass -ColabExe or set COLAB_EXE."
}
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { $Python = "python" }
$TempDir = $env:TEMP

if ($Proxy -ne "") {
    $env:HTTP_PROXY = $Proxy
    $env:HTTPS_PROXY = $Proxy
}

$SrcTar = Join-Path $TempDir "rwkv_duplex_src.tar.gz"
$OutLocalDir = Join-Path $RepoRoot "checkpoints\$Mode"
New-Item -ItemType Directory -Force -Path $OutLocalDir | Out-Null

Write-Host "1. Packing src/rwkv_duplex -> $SrcTar" -ForegroundColor Cyan
& $Python -c "
import tarfile, pathlib
root = pathlib.Path(r'$RepoRoot') / 'src'
with tarfile.open(r'$SrcTar', 'w:gz') as tf:
    tf.add(root / 'rwkv_duplex', arcname='rwkv_duplex')
"

Write-Host "2. Provisioning Colab $Gpu session '$SessionName'..." -ForegroundColor Cyan
& $ColabExe new -s $SessionName --gpu $Gpu
if ($LASTEXITCODE -ne 0) { throw "Failed to provision Colab GPU session" }

try {
    Write-Host "3. Uploading source package..." -ForegroundColor Cyan
    & $ColabExe upload -s $SessionName $SrcTar "/content/rwkv_duplex_src.tar.gz"

    Write-Host "4. Running L2 job (mode=$Mode, model=$ModelFile, clips=$MaxClips, stage=$Stage)..." -ForegroundColor Cyan
    & $ColabExe exec -s $SessionName --timeout 0 `
        --env "L2_MODE=$Mode" `
        --env "L2_MODEL_FILE=$ModelFile" `
        --env "L2_MAX_CLIPS=$MaxClips" `
        --env "L2_STAGE=$Stage" `
        --env "L2_STEPS_2_1=$Steps21" `
        --env "L2_STEPS_2_2=$Steps22" `
        --env "L2_STEPS_2_3=$Steps23" `
        -f (Join-Path $RepoRoot "scripts\colab_l2_job.py")
    if ($LASTEXITCODE -ne 0) { throw "Colab L2 training job exited with code $LASTEXITCODE" }

    $RemoteFinal = if ($Mode -eq "smoke") { "/content/rwkv_l2_work/outputs/smoke/final" } else { "/content/rwkv_l2_work/outputs/run_l2/final" }
    Write-Host "5. Downloading trained artifacts from $RemoteFinal -> $OutLocalDir ..." -ForegroundColor Cyan
    foreach ($fname in @("summary.json", "audio_projector.pt", "rwkv7_l2_duplex_merged.pth")) {
        Write-Host "   Downloading $fname ..."
        & $ColabExe download -s $SessionName "$RemoteFinal/$fname" (Join-Path $OutLocalDir $fname)
    }
    Write-Host "Done! Artifacts saved to $OutLocalDir" -ForegroundColor Green
}
finally {
    if (-not $KeepSession) {
        Write-Host "6. Stopping Colab session '$SessionName' to protect your Compute Units..." -ForegroundColor Yellow
        & $ColabExe stop -s $SessionName
    } else {
        Write-Host "Session '$SessionName' kept alive (-KeepSession). Stop manually when done: colab stop -s $SessionName" -ForegroundColor Yellow
    }
    & $ColabExe usage
}
