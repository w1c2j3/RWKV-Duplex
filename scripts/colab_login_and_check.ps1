param(
    [string]$Proxy = "",
    [string]$ColabExe = ""
)

$ErrorActionPreference = "Stop"
if ($ColabExe -eq "") {
    if ($env:COLAB_EXE -and (Test-Path $env:COLAB_EXE)) {
        $ColabExe = $env:COLAB_EXE
    } else {
        $cmd = Get-Command colab -ErrorAction SilentlyContinue
        if ($cmd) { $ColabExe = $cmd.Source }
    }
}
if ($ColabExe -eq "" -or -not (Test-Path $ColabExe)) {
    throw "colab CLI not found on PATH. Install google-colab-cli or pass -ColabExe / set COLAB_EXE."
}

if ($Proxy -ne "") {
    $env:HTTP_PROXY = $Proxy
    $env:HTTPS_PROXY = $Proxy
}

Write-Host "Opening Google OAuth2 login / checking Colab Compute Units..." -ForegroundColor Cyan
& $ColabExe usage
Write-Host ""
& $ColabExe sessions
