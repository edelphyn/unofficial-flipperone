# Delphyn installer for Windows (x64 and ARM64): sets up everything, then lets you pick models.
#   powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/Ethereal-Delphyn-Development/unofficial-flipperone/LLM/LLM/app/install.ps1 | iex"
# Everything goes in %LOCALAPPDATA%\Delphyn (or $env:DELPHYN_HOME); nothing needs admin rights.
# Afterwards use the "Delphyn Chat" Start menu entry, or:  %LOCALAPPDATA%\Delphyn\delphyn.cmd start
$ErrorActionPreference = "Stop"
$Base = "https://raw.githubusercontent.com/Ethereal-Delphyn-Development/unofficial-flipperone/LLM/LLM/app"
$D = if ($env:DELPHYN_HOME) { $env:DELPHYN_HOME } else { Join-Path $env:LOCALAPPDATA "Delphyn" }
New-Item -ItemType Directory -Force -Path (Join-Path $D "bin") | Out-Null
$Uv = Join-Path $D "bin\uv.exe"

if (-not (Test-Path $Uv)) {
    Write-Host "Installing uv (runs Python for Delphyn, kept inside $D)..."
    $env:UV_INSTALL_DIR = Join-Path $D "bin"
    $env:UV_NO_MODIFY_PATH = "1"
    $env:INSTALLER_NO_MODIFY_PATH = "1"
    Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
}

$App = Join-Path $D "delphyn.py"
if ($env:DELPHYN_SRC) { Copy-Item $env:DELPHYN_SRC $App -Force }
else { Invoke-WebRequest -UseBasicParsing "$Base/delphyn.py" -OutFile $App }

$env:UV_PYTHON_INSTALL_DIR = Join-Path $D "python"
$env:UV_CACHE_DIR = Join-Path $D "cache\uv"
& $Uv run --quiet --python 3.13 --script $App setup @args
