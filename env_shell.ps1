# Project-local environment isolation script (no C: drive caches or global installs)
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

$CacheRoot = Join-Path $ProjectRoot ".cache"
$env:UV_CACHE_DIR = Join-Path $CacheRoot "uv"
$env:UV_PYTHON_INSTALL_DIR = Join-Path $CacheRoot "uv-python"
$env:UV_TOOL_DIR = Join-Path $CacheRoot "uv-tools"
$env:PIP_CACHE_DIR = Join-Path $CacheRoot "pip"
$env:HF_HOME = Join-Path $CacheRoot "huggingface"
$env:TORCH_HOME = Join-Path $CacheRoot "torch"
$env:YOLO_CONFIG_DIR = Join-Path $CacheRoot "ultralytics"
$env:OPENVINO_CACHE_DIR = Join-Path $CacheRoot "openvino"
$env:ANDROID_USER_HOME = Join-Path $CacheRoot "android"
$env:TEMP = Join-Path $CacheRoot "temp"
$env:TMP = Join-Path $CacheRoot "temp"
$env:UV_LINK_MODE = "copy"

$PlatformTools = Join-Path $ProjectRoot "tools\platform-tools"
$VenvScripts = Join-Path $ProjectRoot ".venv\Scripts"

$PathAdditions = @()
if (Test-Path $VenvScripts) { $PathAdditions += $VenvScripts }
if (Test-Path $PlatformTools) { $PathAdditions += $PlatformTools }
if ($PathAdditions.Count -gt 0) {
    $env:PATH = ($PathAdditions -join ";") + ";" + $env:PATH
}

Write-Host "[env_shell] Project root: $ProjectRoot"
Write-Host "[env_shell] Cache root:   $CacheRoot"
if (Get-Command adb -ErrorAction SilentlyContinue) {
    Write-Host "[env_shell] adb:          $((Get-Command adb).Source)"
}
if (Get-Command python -ErrorAction SilentlyContinue) {
    Write-Host "[env_shell] python:       $((Get-Command python).Source)"
}
