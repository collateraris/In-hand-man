[CmdletBinding()]
param(
    [switch]$AcceptEula,
    [switch]$Headless,
    [switch]$SmokeTest,
    [switch]$Video,
    [ValidateRange(0, 2147483647)]
    [int]$Steps = 0,
    [ValidateRange(-10.0, 10.0)]
    [double]$TargetDegrees = 0.0,
    [ValidateSet("Demo", "Manual")]
    [string]$Mode = "Demo",
    [ValidateRange(0.03, 0.3)]
    [double]$GripForce = 0.10,
    [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv-isaac\Scripts\python.exe"
$Demo = Join-Path $PSScriptRoot "anthro_demo.py"

try {
    if (-not (Test-Path -LiteralPath $Python)) {
        throw "The Isaac Sim environment is missing. Run scripts\setup.ps1 first."
    }
    if (-not (Test-Path -LiteralPath $Demo)) {
        throw "The anthropomorphic demo entry point is missing: $Demo"
    }
    # Передаём уже принятое согласие процессу запуска; постоянные настройки
    # пользователя и системные переменные окружения не изменяются.
    if ($AcceptEula) { $env:OMNI_KIT_ACCEPT_EULA = "YES" }
    if ($env:OMNI_KIT_ACCEPT_EULA -ne "YES") {
        throw "Isaac Sim requires the NVIDIA Omniverse EULA. Use -AcceptEula after accepting the terms: https://docs.omniverse.nvidia.com/dev-guide/latest/common/NVIDIA_Omniverse_License_Agreement.html"
    }
    if (-not $OutputDir) { $OutputDir = Join-Path $ProjectRoot "artifacts\anthro" }
    if ($SmokeTest -and $Steps -eq 0) { $Steps = 1200 }
    if ($Headless -and -not $SmokeTest -and $Steps -eq 0) {
        throw "Headless mode requires a finite -Steps value or -SmokeTest."
    }
    $Culture = [System.Globalization.CultureInfo]::InvariantCulture
    $DemoArguments = @(
        "-X", "utf8", "-u", $Demo,
        "--steps", "$Steps",
        "--mode", $Mode.ToLowerInvariant(),
        "--output-dir", $OutputDir
    )
    # Без явного CLI-переопределения оставляем значения HandConfig.
    # Иначе правка grip_force/target_degrees в config.py незаметно стиралась бы
    # значениями по умолчанию PowerShell-параметров.
    if ($PSBoundParameters.ContainsKey("TargetDegrees")) {
        $DemoArguments += @("--target-degrees", $TargetDegrees.ToString($Culture))
    }
    if ($PSBoundParameters.ContainsKey("GripForce")) {
        $DemoArguments += @("--grip-force", $GripForce.ToString($Culture))
    }
    if ($Headless -or $SmokeTest) { $DemoArguments += "--headless" }
    if ($SmokeTest) { $DemoArguments += "--smoke-test" }
    if ($Video) { $DemoArguments += "--video" }
    Push-Location $ProjectRoot
    $PreviousErrorPreference = $ErrorActionPreference
    try {
        # stderr нативного процесса не должен превращать обычное предупреждение
        # Isaac Sim в ошибку launcher. Проверяем именно код завершения Python.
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
