param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $LocalArgs
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$LocalPy = Join-Path $Root "conf\local.py"
$CondaPython = Join-Path $env:USERPROFILE "miniconda3\envs\fwwb-sync\python.exe"
$WorkspaceCondaPython = Join-Path $Root ".conda-envs\fwwb-sync\python.exe"
$PortablePython = Join-Path $Root ".tools\python\python.exe"
$SyncMode = @("--overwrite-all")

if (Test-Path -LiteralPath $WorkspaceCondaPython) {
    & $WorkspaceCondaPython $LocalPy --root $Root @SyncMode @LocalArgs
    exit $LASTEXITCODE
}

if (Test-Path -LiteralPath $CondaPython) {
    & $CondaPython $LocalPy --root $Root @SyncMode @LocalArgs
    exit $LASTEXITCODE
}

if (-not (Test-Path -LiteralPath $PortablePython)) {
    throw "Neither Conda fwwb-sync nor portable Python is available."
}

& $PortablePython $LocalPy --root $Root @SyncMode @LocalArgs
exit $LASTEXITCODE
