[CmdletBinding()]
param(
    [switch]$AcceptEula,
    [switch]$Headless,
    [switch]$SmokeTest,
    [switch]$Video,
    [ValidateRange(0, 2147483647)]
    [int]$Steps = 0,
    [ValidateRange(-45.0, 45.0)]
    [double]$TargetDegrees = 45.0,
    [ValidateSet("Demo", "Manual")]
    [string]$Mode = "Demo",
    [ValidateSet("Balanced", "Geometry")]
    [string]$Controller = "Balanced",
    [Nullable[double]]$CubeMass = $null,
    [Nullable[double]]$PalmFriction = $null,
    [Nullable[double]]$TipFriction = $null,
    [Nullable[double]]$Stiffness = $null,
    [Nullable[double]]$GripMm = $null,
    [Nullable[double]]$GripForce = $null,
    [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv-isaac\Scripts\python.exe"
$Demo = Join-Path $PSScriptRoot "learning_demo.py"

try {
    if (-not (Test-Path -LiteralPath $Python)) {
        throw "The Isaac Sim environment is missing. Run scripts\setup.ps1 first."
    }
    if (-not (Test-Path -LiteralPath $Demo)) {
        throw "The learning demo entry point is missing: $Demo"
    }

    # Согласие передаётся только текущему процессу и его дочерним процессам.
    # Этот флаг не меняет постоянные настройки Windows или окружения пользователя.
    if ($AcceptEula) {
        $env:OMNI_KIT_ACCEPT_EULA = "YES"
    }
    if ($env:OMNI_KIT_ACCEPT_EULA -ne "YES") {
        throw "Isaac Sim requires the NVIDIA Omniverse EULA: https://docs.omniverse.nvidia.com/dev-guide/latest/common/NVIDIA_Omniverse_License_Agreement.html . Use -AcceptEula after accepting the terms."
    }

    if (-not $OutputDir) {
        $OutputDir = Join-Path $ProjectRoot "artifacts\learning"
    }
    if ($SmokeTest -and $Steps -eq 0) {
        $Steps = 1800
    }
    if ($Headless -and -not $SmokeTest -and $Steps -eq 0) {
        throw "Headless mode needs a finite -Steps value, or use -SmokeTest."
    }

    # invariant culture сохраняет десятичную точку даже в русской локали Windows:
    # Python должен получить 22.5, а не строку 22,5.
    $TargetText = $TargetDegrees.ToString([System.Globalization.CultureInfo]::InvariantCulture)
    $DemoArguments = @(
        "-X", "utf8", "-u", $Demo,
        "--output-dir", $OutputDir,
        "--steps", "$Steps",
        "--target-degrees", $TargetText,
        "--mode", $Mode.ToLowerInvariant(),
        "--controller", $Controller.ToLowerInvariant()
    )
    # null означает «оставить значение из HandConfig». Нулевое трение при
    # этом остаётся осмысленным экспериментом и передаётся, а не пропускается.
    $ExperimentOptions = @(
        @{ Name = "--cube-mass"; Value = $CubeMass },
        @{ Name = "--palm-friction"; Value = $PalmFriction },
        @{ Name = "--tip-friction"; Value = $TipFriction },
        @{ Name = "--stiffness"; Value = $Stiffness },
        @{ Name = "--grip-mm"; Value = $GripMm },
        @{ Name = "--grip-force"; Value = $GripForce }
    )
    foreach ($Option in $ExperimentOptions) {
        if ($null -ne $Option.Value) {
            $ValueText = ([double]$Option.Value).ToString([System.Globalization.CultureInfo]::InvariantCulture)
            $DemoArguments += @($Option.Name, $ValueText)
        }
    }
    if ($Headless -or $SmokeTest) { $DemoArguments += "--headless" }
    if ($SmokeTest) { $DemoArguments += "--smoke-test" }
    if ($Video) { $DemoArguments += "--video" }

    Push-Location $ProjectRoot
    $PreviousErrorPreference = $ErrorActionPreference
    try {
        # В Windows PowerShell 5.1 stderr нативной программы может стать ErrorRecord.
        # Предупреждения симулятора выводим, а успех определяем по его exit code.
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
