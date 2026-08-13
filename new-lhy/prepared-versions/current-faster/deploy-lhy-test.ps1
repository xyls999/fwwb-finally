[CmdletBinding()]
param(
    [string]$RobotHost = "192.168.123.18",
    [string]$RobotUser = "unitree",
    [string]$IdentityFile = "$HOME\.ssh\lhy_test_ed25519",
    [string]$BindAddress = "192.168.123.108",
    [switch]$ValidateOnly,
    [switch]$NoStart
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "lhy-test-files.ps1")

$identity = (Resolve-Path -LiteralPath $IdentityFile -ErrorAction Stop).Path
$target = "${RobotUser}@${RobotHost}"
$manifest = Get-LhyLocalManifest
$stageName = "lhy-test-$($manifest.ReleaseHash.Substring(0, 16))"
$remoteStage = "/tmp/$stageName"
$localStage = Join-Path ([System.IO.Path]::GetTempPath()) $stageName

function Invoke-CheckedNative {
    param([string]$FileName, [string[]]$Arguments)
    & $FileName @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$FileName failed with exit code $LASTEXITCODE"
    }
}

Write-Host "Local release: $($manifest.ReleaseHash)"
Write-Host "Approved ONNX: $($manifest.ModelHash)"
Write-Host "Remote target: $target"

if ($ValidateOnly) {
    Write-Host "Local deployment validation passed. No network connection was made."
    exit 0
}

try {
    if (Test-Path -LiteralPath $localStage) {
        Remove-Item -LiteralPath $localStage -Recurse -Force
    }
    New-Item -ItemType Directory -Path $localStage | Out-Null

    foreach ($relativePath in $LhyDeployFiles.Keys) {
        $source = Join-Path $LhyLocalRoot ($relativePath -replace "/", "\")
        $destination = Join-Path $localStage ($relativePath -replace "/", "\")
        New-Item -ItemType Directory -Path (Split-Path -Parent $destination) -Force | Out-Null
        Copy-Item -LiteralPath $source -Destination $destination -Force
    }
    [System.IO.File]::WriteAllText(
        (Join-Path $localStage "manifest.sha256"), $manifest.Text,
        (New-Object System.Text.UTF8Encoding($false)))
    [System.IO.File]::WriteAllText(
        (Join-Path $localStage "release.sha256"), $manifest.ReleaseHash + "`n",
        (New-Object System.Text.UTF8Encoding($false)))

    $sshOptions = @(
        "-i", $identity, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
        "-o", "BindAddress=$BindAddress", "-o", "ConnectTimeout=8",
        "-o", "ServerAliveInterval=5"
    )
    Invoke-CheckedNative ssh ($sshOptions + @($target, "rm -rf '$remoteStage' && mkdir -p '$remoteStage'"))
    Invoke-CheckedNative scp ($sshOptions + @("-r", "$localStage\.", "${target}:$remoteStage/"))

    $installScript = @"
set -euo pipefail
ROOT='$LhyRemoteRoot'
LAB='$LhyRemoteLab'
STAGE='$remoteStage'
EXPECTED_RELEASE='$($manifest.ReleaseHash)'

cd "`$STAGE"
sha256sum -c manifest.sha256
[[ "`$(cat release.sha256)" == "`$EXPECTED_RELEASE" ]]

stamp="`$(date +%Y%m%d_%H%M%S)"
backup="`$ROOT/backups/pre_release_`$stamp"
mkdir -p "`$backup"
cp -a "`$LAB/deploy/robots/go2_loco/config/config.yaml" \
      "`$LAB/deploy/robots/go2_loco/build/go2_loco_ctrl" "`$backup/"

while read -r hash relative; do
    relative="`$(printf '%s' "`$relative" | sed 's#^  *##')"
    case "`$relative" in
        deploy/robots/go2_loco/*)
            destination="`$LAB/`$relative" ;;
        deploy/include/*)
            destination="`$LAB/`$relative" ;;
        scripts/*)
            destination="`$ROOT/`$relative" ;;
        logs/loco_lbc_181984/*)
            destination="`$LAB/`$relative" ;;
        *)
            echo "Unexpected manifest path: `$relative" >&2
            exit 1 ;;
    esac
    mkdir -p "`$(dirname "`$destination")"
    install -m 644 "`$STAGE/`$relative" "`$destination"
done < manifest.sha256
chmod 755 "`$ROOT/scripts/run_loco_stage_mode.sh" \
    "`$ROOT/scripts/run_loco_stage_test.sh" \
    "`$ROOT/scripts/validate_deployment_contract.py"

build="`$LAB/deploy/robots/go2_loco/build_181984_clean"
find "`$build" -exec touch {} +
cmake --build "`$build" --target clean
cmake --build "`$build" --target go2_loco_ctrl -- -j2

if pgrep -x go2_loco_ctrl >/dev/null 2>&1; then
    pkill -INT -x go2_loco_ctrl || true
    for i in `$(seq 1 30); do
        pgrep -x go2_loco_ctrl >/dev/null 2>&1 || break
        sleep 0.2
    done
fi
pgrep -x go2_loco_ctrl >/dev/null 2>&1 && pkill -TERM -x go2_loco_ctrl || true
pkill -TERM -f '[r]un_loco_stage_mode.sh' || true
pkill -TERM -f '[r]un_loco_stage_test.sh' || true

install -m 755 "`$build/go2_loco_ctrl" \
    "`$LAB/deploy/robots/go2_loco/build/go2_loco_ctrl"

active_model_sha="`$(sha256sum "`$LAB/logs/loco_lbc_181984/exported/policy.onnx" | awk '{print `$1}')"
[[ "`$active_model_sha" == '$LhyExpectedModelSha256' ]]
grep -aFq 'reusing last valid frame' \
    "`$LAB/deploy/robots/go2_loco/build/go2_loco_ctrl"
grep -aFq 'holding state without FixStand transition' \
    "`$LAB/deploy/robots/go2_loco/build/go2_loco_ctrl"
grep -aFq 'no post-ONNX raw action shaping' \
    "`$LAB/deploy/robots/go2_loco/build/go2_loco_ctrl"
python3 "`$ROOT/scripts/validate_deployment_contract.py" \
    "`$LAB/deploy/robots/go2_loco/config/config.yaml" \
    "`$LAB/logs/loco_lbc_181984/params/deploy.yaml"
cp "`$STAGE/manifest.sha256" "`$ROOT/.active-release-files.sha256"
printf '%s\n' "`$EXPECTED_RELEASE" > "`$ROOT/.active-release.sha256"
echo "Installed release: `$EXPECTED_RELEASE"
echo "Installed model: `$active_model_sha"
"@

    $tempInstall = Join-Path $localStage "install-remote.sh"
    [System.IO.File]::WriteAllText(
        $tempInstall, $installScript, (New-Object System.Text.UTF8Encoding($false)))
    $cmdLine = "`"$((Get-Command ssh).Source)`" " +
        (($sshOptions | ForEach-Object { "`"$_`"" }) -join " ") +
        " $target `"bash -s`" < `"$tempInstall`""
    & $env:ComSpec /d /s /c $cmdLine
    if ($LASTEXITCODE -ne 0) {
        throw "Remote compile/install failed with exit code $LASTEXITCODE"
    }
}
finally {
    Remove-Item -LiteralPath $localStage -Recurse -Force -ErrorAction SilentlyContinue
}

if (-not $NoStart) {
    & (Join-Path $PSScriptRoot "start-lhy-test.ps1") `
        -RobotHost $RobotHost -RobotUser $RobotUser -IdentityFile $identity `
        -BindAddress $BindAddress
    exit $LASTEXITCODE
}
