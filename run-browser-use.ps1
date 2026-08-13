param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]] $BrowserUseArgs
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$BrowserUse = Join-Path $Root ".tools\python\Scripts\browser-use.exe"
$StateRoot = Join-Path $Root ".browser-use"
$CdpPort = if ($env:BU_CDP_PORT) { [int] $env:BU_CDP_PORT } else { 9223 }

if (-not (Test-Path -LiteralPath $BrowserUse)) {
    

    
}

$env:BH_HOME = Join-Path $StateRoot "browser-harne ss"
$env:BH_CONFIG_DIR = Join-Path $StateRoot "config"
$env:BH_RUNTIME_DIR = Join-Path $StateRoot "runtime"
$env:BH_TMP_DIR = Join-Path $StateRoot "tmp"
$env:BH_AGENT_WORKSPACE = Join-Path $StateRoot "agent-workspace"

function Test-CdpEndpoint {
    param([int] $Port)

    try {
        $response = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$Port/json/version" -TimeoutSec 1
        return $response.StatusCode -eq 200
    }
    catch {
        return $false
    }
}

function Start-BrowserUseBrowser {
    param([int] $Port)

    if (Test-CdpEndpoint -Port $Port) {
        return
    }

    $ProfileDir = Join-Path $StateRoot "browser-profile"
    New-Item -ItemType Directory -Force -Path $ProfileDir | Out-Null

    $ProgramFilesX86 = ${env:ProgramFiles(x86)}
    $Candidates = @(
        (Join-Path $env:ProgramFiles "Google\Chrome\Application\chrome.exe"),
        (Join-Path $ProgramFilesX86 "Google\Chrome\Application\chrome.exe"),
        (Join-Path $env:LOCALAPPDATA "Google\Chrome\Application\chrome.exe"),
        (Join-Path $env:ProgramFiles "Microsoft\Edge\Application\msedge.exe"),
        (Join-Path $ProgramFilesX86 "Microsoft\Edge\Application\msedge.exe"),
        (Join-Path $env:LOCALAPPDATA "Microsoft\Edge\Application\msedge.exe")
    )

    $Browser = $Candidates | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -First 1
    if (-not $Browser) {
        throw "No Chrome or Edge executable found. Start Chrome/Edge manually with --remote-debugging-port=$Port, or set BU_CDP_URL."
    }

    $Args = @(
        "--remote-debugging-port=$Port",
        "--user-data-dir=$ProfileDir",
        "--no-first-run",
        "--disable-default-apps",
        "about:blank"
    )
    Start-Process -FilePath $Browser -ArgumentList $Args | Out-Null

    $Deadline = (Get-Date).AddSeconds(15)
    while ((Get-Date) -lt $Deadline) {
        if (Test-CdpEndpoint -Port $Port) {
            return
        }
        Start-Sleep -Milliseconds 300
    }

    throw "Browser started, but CDP endpoint http://127.0.0.1:$Port/json/version did not become ready."
}

if (-not $env:BU_CDP_URL -and -not $env:BU_CDP_WS) {
    $env:BU_CDP_URL = "http://127.0.0.1:$CdpPort"
    Start-BrowserUseBrowser -Port $CdpPort
}

& $BrowserUse @BrowserUseArgs
exit $LASTEXITCODE
