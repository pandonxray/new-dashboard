$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$pythonPath = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $pythonPath)) {
  $pythonPath = "D:\codex\Excel-\trade_dashboard\.venv\Scripts\python.exe"
}

$distPath = Join-Path $ProjectRoot "dist"
$buildPath = Join-Path $ProjectRoot "build"
$iconPath = Join-Path $ProjectRoot "assets\new_trade_dashboard.ico"
$browserCache = Join-Path $ProjectRoot ".build-cache\chrome-for-testing"
$basePrefix = (& $pythonPath -c "import sys; print(sys.base_prefix)").Trim()
$condaBin = Join-Path $basePrefix "Library\bin"
$extraBinaryArgs = @()
foreach ($dllName in @("ffi.dll", "liblzma.dll")) {
  $dllPath = Join-Path $condaBin $dllName
  if (Test-Path $dllPath) {
    $extraBinaryArgs += @("--add-binary", "$dllPath;.")
  }
}

$browserPath = (& $pythonPath -c "import kaleido; print(kaleido.get_chrome_sync(path=r'$browserCache'))").Trim()
if (-not (Test-Path -LiteralPath $browserPath -PathType Leaf)) {
  throw "Chrome for Testing download failed: $browserPath"
}
$browserRoot = Split-Path -Parent $browserPath

if (Test-Path $distPath) { Remove-Item $distPath -Recurse -Force }
if (Test-Path $buildPath) { Remove-Item $buildPath -Recurse -Force }

& $pythonPath -m PyInstaller `
  --noconfirm `
  --clean `
  --onedir `
  --name NewTradeDashboard `
  --collect-all streamlit `
  --collect-all plotly `
  --collect-data kaleido `
  --collect-all pyarrow `
  --hidden-import pandas `
  --hidden-import openpyxl `
  --hidden-import yaml `
  @extraBinaryArgs `
  --icon $iconPath `
  --add-data "config;config" `
  --add-data "src;src" `
  --add-data "$browserRoot;static_browser\chrome-win64" `
  src\launcher.py

if ($LASTEXITCODE -ne 0) {
  throw "PyInstaller build failed with exit code $LASTEXITCODE"
}

Write-Host ""
Write-Host "[OK] Build complete"
Write-Host "[PATH] $ProjectRoot\dist\NewTradeDashboard\NewTradeDashboard.exe"
