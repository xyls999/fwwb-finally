[CmdletBinding()]
param(
    [string]$RobotHost = "192.168.123.18",
    [string]$RobotUser = "unitree",
    [string]$IdentityFile = "$HOME\.ssh\lhy_test_ed25519",
    [string]$BindAddress = "192.168.123.108"
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "lhy-test-files.ps1")

$target = "${RobotUser}@${RobotHost}"
$identity = (Resolve-Path -LiteralPath $IdentityFile -ErrorAction Stop).Path
$localManifest = Get-LhyLocalManifest
$remoteCommandTemplate = @'
set -eu
ROOT=/home/unitree/Kaiwu-test/lhy-test/sim2real_test_loco/deploy_loco
export LOCO_TEST_ROOT="$ROOT"
cd "$ROOT"

CONFIG="$ROOT/runtime/unitree_rl_lab_test/deploy/robots/go2_loco/config/config.yaml"
MODEL="$ROOT/runtime/unitree_rl_lab_test/logs/loco_lbc_181984/exported/policy.onnx"
DEPLOY="$ROOT/runtime/unitree_rl_lab_test/logs/loco_lbc_181984/params/deploy.yaml"
EXPECTED_MODEL_SHA256="30edae86f9aa5eec333286e06d0e68186a0f1acb3c5ca5356006448538d0eae4"
EXPECTED_RELEASE_SHA256="__EXPECTED_RELEASE_SHA256__"

if [[ ! -f "$ROOT/.active-release.sha256" ]] ||
   [[ "$(cat "$ROOT/.active-release.sha256")" != "$EXPECTED_RELEASE_SHA256" ]]; then
    echo "ERROR: the robot does not have this local release installed." >&2
    echo "Expected release: $EXPECTED_RELEASE_SHA256" >&2
    echo "Run E:\\fwwb\\deploy-lhy-test.cmd first." >&2
    exit 1
fi

show_status()
{
    echo "--- processes ---"
    pgrep -af 'go2_loco_ctrl|run_loco_stage' || true
    echo "--- active deployment ---"
    grep -Fq 'policy_dir: ../../../logs/loco_lbc_181984' "$CONFIG"
    [[ "$(grep -Fc 'Passive: LT + Y.on_pressed' "$CONFIG")" -eq 2 ]]
    python3 "$ROOT/scripts/validate_deployment_contract.py" "$CONFIG" "$DEPLOY"
    grep -nE 'policy_dir: ../../../logs/loco_lbc_181984|command_source: uwb|Passive: LT \+ Y' "$CONFIG"
    grep -nE 'command_contract:|min_vx: 0.35|max_vx: 0.75|max_vy: 0.0|max_wz: 0.40|distance_slow_enabled: false|heading_slow_enabled: false|maze_goal_distance_m: 0.0|maze_max_vx: 0.75' "$DEPLOY"
    actual_model_sha256="$(sha256sum "$MODEL" | awk '{print $1}')"
    if [[ "$actual_model_sha256" != "$EXPECTED_MODEL_SHA256" ]]; then
        echo "ERROR: active ONNX hash mismatch: $actual_model_sha256" >&2
        return 1
    fi
    echo "model sha256: $actual_model_sha256"
    if grep -aFq 'reusing last valid frame' \
       "$ROOT/runtime/unitree_rl_lab_test/deploy/robots/go2_loco/build/go2_loco_ctrl"; then
        echo "depth fallback: reuse last valid frame"
    else
        echo "ERROR: active controller does not contain the expected depth fallback." >&2
        return 1
    fi
    if grep -aFq 'no post-ONNX raw action shaping' \
       "$ROOT/runtime/unitree_rl_lab_test/deploy/robots/go2_loco/build/go2_loco_ctrl"; then
        echo "action mapping: simulation deploy contract, no post-ONNX shaping"
    else
        echo "ERROR: active controller still contains an unverified action mapping." >&2
        return 1
    fi
}

if pgrep -x go2_loco_ctrl >/dev/null 2>&1; then
    echo "lhy-test is already running; no second controller is needed."
    show_status
    exit 0
fi

./scripts/run_loco_stage_mode.sh uwb --check
nohup env LOCO_TEST_ROOT="$ROOT" \
    "$ROOT/scripts/run_loco_stage_mode.sh" uwb \
    > /tmp/lhy-test-launch.log 2>&1 < /dev/null &
launcher_pid=$!

echo "lhy-test launcher PID: $launcher_pid"
sleep 5
pgrep -x go2_loco_ctrl >/dev/null 2>&1 || {
    echo "ERROR: go2_loco_ctrl did not start." >&2
    tail -100 /tmp/lhy-test-launch.log >&2 || true
    exit 1
}
show_status
echo "--- startup log ---"
tail -80 /tmp/lhy-test-launch.log || true
'@
$remoteCommand = $remoteCommandTemplate.Replace(
    "__EXPECTED_RELEASE_SHA256__", $localManifest.ReleaseHash)

Write-Host "Connecting to $target with the dedicated lhy-test SSH key."
Write-Host "Required release: $($localManifest.ReleaseHash)"
$cleanRemoteCommand = $remoteCommand.TrimStart([char]0xFEFF)
$tempScript = Join-Path ([System.IO.Path]::GetTempPath()) `
    ("lhy-test-" + [guid]::NewGuid().ToString("N") + ".sh")
try {
    [System.IO.File]::WriteAllText(
        $tempScript, $cleanRemoteCommand, (New-Object System.Text.UTF8Encoding($false)))
    $sshExe = (Get-Command ssh -ErrorAction Stop).Source
    $cmdLine = "`"$sshExe`" -i `"$identity`" -o IdentitiesOnly=yes " +
        "-o BatchMode=yes -o BindAddress=$BindAddress -o ConnectTimeout=8 " +
        "-o ServerAliveInterval=5 " +
        "$target `"bash -s`" < `"$tempScript`""
    & $env:ComSpec /d /s /c $cmdLine
    $sshExitCode = $LASTEXITCODE
}
finally {
    Remove-Item -LiteralPath $tempScript -Force -ErrorAction SilentlyContinue
}
if ($sshExitCode -ne 0) {
    exit $sshExitCode
}

Write-Host "Controller launch command completed. The robot remains in Passive until remote-control input."
