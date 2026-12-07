param(
    [ValidateSet("all","prepare","check","fit","evaluate","report","verify","package")]
    [string]$Stage = "all",
    [ValidateSet("cuda","cpu")]
    [string]$Device = "cuda"
)
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$taskPython = Join-Path $repoRoot ".venv\Scripts\python.exe"
$runner = Join-Path $PSScriptRoot "offline_run.py"
$outputRoot = Join-Path $repoRoot "data\decoder"
if (-not (Test-Path -LiteralPath $taskPython -PathType Leaf)) {
    throw "Create the repository .venv before running decoder/run_all.ps1. See decoder/README.md."
}
$env:POWERSHELL_TELEMETRY_OPTOUT = "1"
$env:DOTNET_CLI_TELEMETRY_OPTOUT = "1"
function Invoke-OfflineModule {
    param([string]$Module,[string]$Log,[string[]]$ModuleArgs=@())
    $logPath = Join-Path $outputRoot (Join-Path "logs" $Log)
    & $taskPython -I -S -X utf8 $runner --log $logPath $Module @ModuleArgs
    if ($LASTEXITCODE -ne 0) { throw "$Module failed. Inspect $logPath. Exit: $LASTEXITCODE" }
}
if ($Stage -eq "all" -or $Stage -eq "prepare") {
    if (-not (Test-Path -LiteralPath (Join-Path $outputRoot "prepared\manifest.json"))) {
        Invoke-OfflineModule -Module "decoder.contvar_mf.prepare" -Log "preparation.log"
    }
}
if ($Stage -eq "all" -or $Stage -eq "check") {
    $testDirectory = Join-Path $PSScriptRoot "tests"
    $testReport = Join-Path $outputRoot "verification\tests.xml"
    Invoke-OfflineModule -Module "pytest" -Log "tests.log" -ModuleArgs @($testDirectory, "-q", "-p", "no:cacheprovider", "--junitxml=$testReport")
    Invoke-OfflineModule -Module "decoder.contvar_mf.validate_prepared" -Log "preflight.log"
}
if ($Stage -eq "all") {
    Invoke-OfflineModule -Module "decoder.contvar_mf.suite" -Log "suite.log" -ModuleArgs @("--phase", "all", "--device", $Device, "--resume")
} elseif ($Stage -eq "fit" -or $Stage -eq "evaluate") {
    Invoke-OfflineModule -Module "decoder.contvar_mf.suite" -Log "suite.log" -ModuleArgs @("--phase", $Stage, "--device", $Device, "--resume")
}
if ($Stage -eq "all" -or $Stage -eq "report") {
    Invoke-OfflineModule -Module "decoder.contvar_mf.report" -Log "report.log"
}
if ($Stage -eq "all" -or $Stage -eq "verify") {
    Invoke-OfflineModule -Module "decoder.contvar_mf.verify_run" -Log "final_qa.log"
}
if ($Stage -eq "all" -or $Stage -eq "package") {
    Invoke-OfflineModule -Module "decoder.package_run" -Log "package.log"
}
Write-Output "Completed stage: $Stage"
