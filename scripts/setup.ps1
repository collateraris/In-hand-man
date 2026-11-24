[CmdletBinding()]
param(
    [string]$Python = "",
    [switch]$SkipIsaacInstall
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$IsaacLabCommit = "3c6e67bb5c7ada942a6d1884ab69338f57596f77"
$IsaacLabRoot = Join-Path $ProjectRoot "external\IsaacLab"
$VenvRoot = Join-Path $ProjectRoot ".venv-isaac"
$VenvPython = Join-Path $VenvRoot "Scripts\python.exe"
$CheckpointUrl = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac/IsaacLab/PretrainedCheckpoints/rl_games/Isaac-Repose-Cube-Allegro-Direct-v0/checkpoint.pth"
$CheckpointSha256 = "6b7bf7e66bd0099ec94f435497e86b7b521c21830c520529daf72013038e63d9"

function Invoke-Checked {
    param([string]$Executable, [string[]]$Arguments)
    Get-Command $Executable -CommandType Application -ErrorAction Stop | Out-Null
    $PreviousErrorPreference = $ErrorActionPreference
    try {
        # Windows PowerShell 5.1 turns native stderr into error records when
        # redirected. Decide success from the process exit code instead.
        $ErrorActionPreference = "Continue"
        & $Executable @Arguments
        $NativeExitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $PreviousErrorPreference
    }
    if ($NativeExitCode -ne 0) {
        throw "Command failed (exit $NativeExitCode): $Executable $($Arguments -join ' ')"
    }
}

try {
    Push-Location $ProjectRoot
    try {
        if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
            throw "Git is required. Install Git for Windows and run setup again."
        }

        if (-not (Test-Path -LiteralPath $VenvPython)) {
            if ($Python) {
                Invoke-Checked $Python @("-c", "import sys; assert sys.version_info[:2] == (3, 11), 'Python 3.11 is required'")
                Invoke-Checked $Python @("-m", "venv", $VenvRoot)
            }
            else {
                $UvCommand = Get-Command uv -ErrorAction SilentlyContinue
                $Uv = if ($UvCommand) { $UvCommand.Source } else { Join-Path $ProjectRoot ".venv\Scripts\uv.exe" }
                if (Test-Path -LiteralPath $Uv) {
                    Invoke-Checked $Uv @("python", "install", "3.11")
                    Invoke-Checked $Uv @("venv", "--python", "3.11", "--seed", $VenvRoot)
                }
                elseif (Get-Command py -ErrorAction SilentlyContinue) {
                    Invoke-Checked "py" @("-3.11", "-m", "venv", $VenvRoot)
                }
                else {
                    throw "Python 3.11 is required. Install it and pass -Python C:\path\to\python.exe, or install uv (https://docs.astral.sh/uv/)."
                }
            }
        }
        Invoke-Checked $VenvPython @("-c", "import sys; assert sys.version_info[:2] == (3, 11), 'The .venv-isaac environment must use Python 3.11'")
        Invoke-Checked $VenvPython @("-m", "ensurepip", "--upgrade")
        Invoke-Checked $VenvPython @("-m", "pip", "install", "--upgrade", "pip", "setuptools==79.0.1", "wheel==0.45.1", "packaging==23.0", "toml")

        if (-not (Test-Path -LiteralPath $IsaacLabRoot)) {
            New-Item -ItemType Directory -Path (Split-Path -Parent $IsaacLabRoot) -Force | Out-Null
            Invoke-Checked "git" @("clone", "--depth", "1", "--branch", "v2.3.0", "https://github.com/isaac-sim/IsaacLab.git", $IsaacLabRoot)
        }
        $ActualCommit = & git -C $IsaacLabRoot rev-parse HEAD
        if ($LASTEXITCODE -ne 0 -or $ActualCommit.Trim() -ne $IsaacLabCommit) {
            throw "external\IsaacLab must be pinned to v2.3.0 ($IsaacLabCommit). Existing sources were left in place; inspect them before changing the checkout."
        }

        if (-not $SkipIsaacInstall) {
            Write-Host "Installing CUDA PyTorch and Isaac Sim 5.1. This downloads several GB."
            Invoke-Checked $VenvPython @("-m", "pip", "install", "torch==2.7.0", "torchvision==0.22.0", "--index-url", "https://download.pytorch.org/whl/cu128")
            Invoke-Checked $VenvPython @("-m", "pip", "install", "isaacsim[all,extscache]==5.1.0", "--extra-index-url", "https://pypi.nvidia.com")
        }

        Invoke-Checked $VenvPython @(
            "-m", "pip", "install", "--no-build-isolation", "transformers==4.57.6", "h5py==3.15.1",
            "-e", (Join-Path $IsaacLabRoot "source\isaaclab"),
            "-e", (Join-Path $IsaacLabRoot "source\isaaclab_assets"),
            "-e", (Join-Path $IsaacLabRoot "source\isaaclab_tasks"),
            "-e", (Join-Path $IsaacLabRoot "source\isaaclab_rl")
        )

        $CheckpointDir = Join-Path $ProjectRoot "checkpoints"
        $Checkpoint = Join-Path $CheckpointDir "allegro-repose.pth"
        if (-not (Test-Path -LiteralPath $Checkpoint)) {
            New-Item -ItemType Directory -Path $CheckpointDir -Force | Out-Null
            $TemporaryCheckpoint = Join-Path $CheckpointDir "allegro-repose.download"
            Write-Host "Downloading the official pretrained Allegro Hand policy."
            Invoke-WebRequest -Uri $CheckpointUrl -OutFile $TemporaryCheckpoint -UseBasicParsing
            if ((Get-FileHash -LiteralPath $TemporaryCheckpoint -Algorithm SHA256).Hash.ToLowerInvariant() -ne $CheckpointSha256) {
                throw "Checkpoint checksum mismatch; refusing to use the downloaded policy."
            }
            Move-Item -LiteralPath $TemporaryCheckpoint -Destination $Checkpoint
        }
        if ((Get-FileHash -LiteralPath $Checkpoint -Algorithm SHA256).Hash.ToLowerInvariant() -ne $CheckpointSha256) {
            throw "checkpoints\allegro-repose.pth does not match the verified official checkpoint (SHA256: $CheckpointSha256)."
        }

        Invoke-Checked $VenvPython @("-m", "pip", "check")
        Invoke-Checked $VenvPython @("-c", "import importlib.metadata as m, torch; assert m.version('isaacsim') == '5.1.0.0'; assert m.version('isaaclab') == '0.47.2'; assert torch.cuda.is_available(), 'CUDA GPU is unavailable'; print('GPU:', torch.cuda.get_device_name(0)); print('Isaac Sim:', m.version('isaacsim')); print('Isaac Lab package:', m.version('isaaclab'))")
        Write-Host "Setup completed. Read the NVIDIA EULA before the first run: https://docs.omniverse.nvidia.com/dev-guide/latest/common/NVIDIA_Omniverse_License_Agreement.html"
        Write-Host "If you accept it, run: powershell -ExecutionPolicy Bypass -File .\scripts\run-demo.ps1 -AcceptEula"
    }
    finally {
        Pop-Location
    }
}
catch {
    Write-Error $_ -ErrorAction Continue
    exit 1
}
