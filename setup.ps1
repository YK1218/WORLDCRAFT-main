# WorldCraft Live - one-shot Windows setup.
#   .\setup.ps1              detect the GPU and install everything into .venv
#   .\setup.ps1 -Mode cuda   force NVIDIA CUDA PyTorch
#   .\setup.ps1 -Mode cpu    force CPU-only PyTorch (DA3-SMALL, slow but real)
#   .\setup.ps1 -Mode mock   web app only, simulated room, no PyTorch
param(
    [ValidateSet('auto', 'cuda', 'cpu', 'mock')]
    [string]$Mode = 'auto'
)

$ErrorActionPreference = 'Continue'
Set-Location -LiteralPath $PSScriptRoot
$Log = Join-Path $PSScriptRoot 'setup.log'
"WorldCraft setup started $(Get-Date)" | Set-Content -Path $Log -Encoding UTF8

function Log($msg) { Add-Content -Path $Log -Value $msg -Encoding UTF8 }
function Step($msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan; Log "`n==> $msg" }
function Fail($msg) { Write-Host "`nSETUP FAILED: $msg" -ForegroundColor Red; Log "SETUP FAILED: $msg"; exit 1 }
function Run {
    param([string]$Exe, [string[]]$Arguments)
    Write-Host "    $Exe $($Arguments -join ' ')" -ForegroundColor DarkGray
    Log "    $Exe $($Arguments -join ' ')"
    & $Exe @Arguments 2>&1 | ForEach-Object { $line = "$_"; Write-Host $line; Log $line }
    if ($LASTEXITCODE -ne 0) { Fail "'$Exe $($Arguments -join ' ')' exited with code $LASTEXITCODE" }
}

# ---------------------------------------------------------------- Python 3.10-3.12
function Test-Py([string]$Exe, [string[]]$Pre) {
    try {
        $out = & $Exe @Pre -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($LASTEXITCODE -eq 0 -and $out -match '^3\.(10|11|12)$') { return $true }
    } catch {}
    return $false
}

function Find-Python {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($v in '3.12', '3.11', '3.10') {
            if (Test-Py 'py' @("-$v")) { return @{ Exe = 'py'; Pre = @("-$v") } }
        }
    }
    foreach ($name in 'python', 'python3') {
        if (Get-Command $name -ErrorAction SilentlyContinue) {
            if (Test-Py $name @()) { return @{ Exe = $name; Pre = @() } }
        }
    }
    $local = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python312\python.exe'
    if ((Test-Path $local) -and (Test-Py $local @())) { return @{ Exe = $local; Pre = @() } }
    return $null
}

$venvPy = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

if ((Test-Path $venvPy) -and -not (Test-Py $venvPy @())) {
    Step "Existing .venv is not Python 3.10-3.12; recreating it"
    Remove-Item -Recurse -Force (Join-Path $PSScriptRoot '.venv')
}

if (-not (Test-Path $venvPy)) {
    Step "Looking for Python 3.10-3.12 (Depth Anything 3 needs numpy<2, which has no 3.13 wheels)"
    $py = Find-Python
    if (-not $py) {
        if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
            Fail "No Python 3.10-3.12 found and winget is unavailable. Install Python 3.12 from https://www.python.org/downloads/ and run setup again."
        }
        Step "Installing Python 3.12 for this user with winget"
        & winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
        $py = Find-Python
        if (-not $py) { Fail "Python 3.12 was installed but can't be found yet. Open a new terminal and run setup again." }
    }
    Write-Host "    using: $($py.Exe) $($py.Pre -join ' ')"
    Step "Creating virtual environment in .venv"
    Run $py.Exe ($py.Pre + @('-m', 'venv', '.venv'))
}

Run $venvPy @('-m', 'pip', 'install', '--upgrade', 'pip', 'setuptools', 'wheel', '--quiet')

# ---------------------------------------------------------------- GPU detection
if ($Mode -eq 'auto') {
    Step "Detecting GPU"
    $gpus = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | ForEach-Object { $_.Name })
    $gpus | ForEach-Object { Write-Host "    found: $_"; Log "found GPU: $_" }
    $hasNvidia = ($gpus -match 'NVIDIA').Count -gt 0
    $smiExe = (Get-Command nvidia-smi -ErrorAction SilentlyContinue).Source
    if (-not $smiExe) {
        $cand = Join-Path $env:SystemRoot 'System32\nvidia-smi.exe'
        if (Test-Path $cand) { $smiExe = $cand }
    }
    if ($hasNvidia -and $smiExe) {
        $smi = & $smiExe --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>$null
        Write-Host "    nvidia-smi: $smi"; Log "nvidia-smi: $smi"
        $Mode = 'cuda'
    } elseif ($hasNvidia) {
        Write-Host "    NVIDIA GPU listed but nvidia-smi is missing: update the NVIDIA driver for CUDA. Using CPU for now." -ForegroundColor Yellow
        $Mode = 'cpu'
    } else {
        if (($gpus -match 'Radeon RX').Count -gt 0) {
            Write-Host "    AMD Radeon found. ROCm needs a specific driver + wheel (see README 'AMD Radeon'). Using CPU for now." -ForegroundColor Yellow
        }
        $Mode = 'cpu'
    }
}
Write-Host "    install mode: $Mode" -ForegroundColor Green; Log "install mode: $Mode"

# ---------------------------------------------------------------- packages
Step "Installing web server + geometry packages (requirements.txt)"
Run $venvPy @('-m', 'pip', 'install', '-r', 'requirements.txt')

if ($Mode -ne 'mock') {
    if ($Mode -eq 'cuda') {
        Step "Installing PyTorch 2.8 with CUDA 12.8 (about 3 GB download)"
        Run $venvPy @('-m', 'pip', 'install', 'torch==2.8.0', 'torchvision==0.23.0', '--index-url', 'https://download.pytorch.org/whl/cu128')
    } else {
        Step "Installing CPU-only PyTorch 2.8"
        Run $venvPy @('-m', 'pip', 'install', 'torch==2.8.0', 'torchvision==0.23.0', '--index-url', 'https://download.pytorch.org/whl/cpu')
    }

    Step "Installing Depth Anything 3 (without letting it replace PyTorch)"
    Run $venvPy @('-m', 'pip', 'install', 'depth-anything-3', '--no-deps')
    Run $venvPy @('-m', 'pip', 'install', '-r', 'requirements-da3-cpu.txt')

    if ($Mode -eq 'cuda') {
        Step "Installing transformers (SAM object outlines + people/glass masking on the GPU)"
        Run $venvPy @('-m', 'pip', 'install', 'transformers')
    }

    $gsWheel = Get-ChildItem (Join-Path $PSScriptRoot 'wheels') -Filter 'gsplat-*.whl' -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($gsWheel) {
        Step "Installing gsplat 1.5.2 (DA3's optional Gaussian-splat renderer; its CUDA kernels compile on first use)"
        Run $venvPy @('-m', 'pip', 'install', $gsWheel.FullName)
    }

    Step "Checking the install"
    $check = @'
import warnings; warnings.filterwarnings('ignore')
import torch
from backend.engine import _install_da3_optional_export_shims
_install_da3_optional_export_shims()
from depth_anything_3.api import DepthAnything3
cuda = torch.cuda.is_available()
print('torch', torch.__version__, '| CUDA available:', cuda, '|', torch.cuda.get_device_name(0) if cuda else 'CPU')
'@
    $checkFile = Join-Path $env:TEMP 'worldcraft_check.py'
    [IO.File]::WriteAllText($checkFile, $check, (New-Object Text.UTF8Encoding $false))
    $env:PYTHONPATH = $PSScriptRoot
    Run $venvPy @($checkFile)
}

# ---------------------------------------------------------------- .env
if (-not (Test-Path '.env')) {
    Step "Creating .env from .env.example (HTTPS on so a phone can use its camera)"
    $envText = Get-Content '.env.example' -Raw
    $envText = $envText -replace '(?m)^WORLDCRAFT_HTTPS=0', 'WORLDCRAFT_HTTPS=1'
    if ($Mode -eq 'mock') { $envText = $envText -replace '(?m)^WORLDCRAFT_ENGINE=auto', 'WORLDCRAFT_ENGINE=mock' }
    [IO.File]::WriteAllText((Join-Path $PSScriptRoot '.env'), $envText, (New-Object Text.UTF8Encoding $false))
}

Log "Setup complete ($Mode)"
Write-Host "`nSetup complete ($Mode). Start the app with:  start.bat   (or .\.venv\Scripts\python.exe run.py)" -ForegroundColor Green
Write-Host "First real start downloads the Depth Anything 3 weights from Hugging Face (a few hundred MB to a few GB)."
