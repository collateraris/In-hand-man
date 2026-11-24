[CmdletBinding()]
param(
    [switch]$AcceptEula,
    [switch]$Headless,
    [switch]$SmokeTest,
    [switch]$Video,
    [ValidateRange(0, 2147483647)]
    [int]$Steps = 0,
    [int]$Seed = 42,
    [string]$Checkpoint = "",
    [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv-isaac\Scripts\python.exe"
$Demo = Join-Path $PSScriptRoot "demo.py"

try {
    if (-not (Test-Path -LiteralPath $Python)) {
        throw "Run .\scripts\setup.ps1 first to create the Isaac Sim environment."
    }
    if (-not (Test-Path -LiteralPath $Demo)) {
        throw "The demo entry point is missing: $Demo"
    }
    if ($AcceptEula) {
        $env:OMNI_KIT_ACCEPT_EULA = "YES"
    }
    if ($env:OMNI_KIT_ACCEPT_EULA -ne "YES") {
        throw "Isaac Sim requires acceptance of the NVIDIA Omniverse EULA: https://docs.omniverse.nvidia.com/dev-guide/latest/common/NVIDIA_Omniverse_License_Agreement.html . After reading and accepting it, rerun with -AcceptEula."
    }
    if (-not $Checkpoint) {
        $Checkpoint = Join-Path $ProjectRoot "checkpoints\allegro-repose.pth"
    }
    if (-not $OutputDir) {
        $OutputDir = Join-Path $ProjectRoot "artifacts\latest"
    }
    if (-not (Test-Path -LiteralPath $Checkpoint)) {
        throw "The policy checkpoint is missing: $Checkpoint . Run .\scripts\setup.ps1."
    }
    if ($SmokeTest -and $Steps -eq 0) {
        $Steps = 1200
    }
    $DemoArguments = @("-u", $Demo, "--checkpoint", $Checkpoint, "--output-dir", $OutputDir, "--seed", "$Seed", "--steps", "$Steps")
    if ($Headless -or $SmokeTest) { $DemoArguments += "--headless" }
    if ($SmokeTest) { $DemoArguments += "--smoke-test" }
    if ($Video) { $DemoArguments += "--video" }
    Push-Location $ProjectRoot
    $PreviousErrorPreference = $ErrorActionPreference
    try {
        # Keep simulator warnings on stderr without turning them into a
        # terminating PowerShell error; propagate the Python process result.
        $ErrorActionPreference = "Continue"
        & $Python @DemoArguments
        $DemoExitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $PreviousErrorPreference
        Pop-Location
    }
    exit $DemoExitCode
}
catch {
    Write-Error $_ -ErrorAction Continue
    exit 1
}
