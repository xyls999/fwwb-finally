Set-StrictMode -Version Latest

$LhyLocalRoot = Join-Path $PSScriptRoot "code"
$LhyRemoteRoot = "/home/unitree/Kaiwu-test/lhy-test/sim2real_test_loco/deploy_loco"
$LhyRemoteLab = "$LhyRemoteRoot/runtime/unitree_rl_lab_test"
$LhyExpectedModelSha256 = "30edae86f9aa5eec333286e06d0e68186a0f1acb3c5ca5356006448538d0eae4"

$LhyDeployFiles = [ordered]@{
    "deploy/robots/go2_loco/src/State_VisionLoco.cpp" =
        "$LhyRemoteLab/deploy/robots/go2_loco/src/State_VisionLoco.cpp"
    "deploy/robots/go2_loco/include/State_VisionLoco.h" =
        "$LhyRemoteLab/deploy/robots/go2_loco/include/State_VisionLoco.h"
    "deploy/robots/go2_loco/include/DepthSource.h" =
        "$LhyRemoteLab/deploy/robots/go2_loco/include/DepthSource.h"
    "deploy/robots/go2_loco/config/config.yaml" =
        "$LhyRemoteLab/deploy/robots/go2_loco/config/config.yaml"
    "deploy/include/isaaclab/algorithms/goal_command_adapter_181984.h" =
        "$LhyRemoteLab/deploy/include/isaaclab/algorithms/goal_command_adapter_181984.h"
    "deploy/include/isaaclab/algorithms/loco_runner.h" =
        "$LhyRemoteLab/deploy/include/isaaclab/algorithms/loco_runner.h"
    "deploy/include/isaaclab/algorithms/stair_recovery_supervisor.h" =
        "$LhyRemoteLab/deploy/include/isaaclab/algorithms/stair_recovery_supervisor.h"
    "scripts/run_loco_stage_mode.sh" = "$LhyRemoteRoot/scripts/run_loco_stage_mode.sh"
    "scripts/run_loco_stage_test.sh" = "$LhyRemoteRoot/scripts/run_loco_stage_test.sh"
    "scripts/validate_deployment_contract.py" =
        "$LhyRemoteRoot/scripts/validate_deployment_contract.py"
    "logs/loco_lbc_181984/exported/policy.onnx" =
        "$LhyRemoteLab/logs/loco_lbc_181984/exported/policy.onnx"
    "logs/loco_lbc_181984/params/deploy.yaml" =
        "$LhyRemoteLab/logs/loco_lbc_181984/params/deploy.yaml"
}

function Get-LhyLocalManifest {
    $rows = New-Object System.Collections.Generic.List[string]
    foreach ($relativePath in $LhyDeployFiles.Keys) {
        $localPath = Join-Path $LhyLocalRoot ($relativePath -replace "/", "\")
        if (-not (Test-Path -LiteralPath $localPath -PathType Leaf)) {
            throw "Required deployment file is missing: $localPath"
        }
        $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $localPath).Hash.ToLowerInvariant()
        $rows.Add("$hash  $relativePath")
    }

    $modelRow = $rows | Where-Object { $_ -like "*logs/loco_lbc_181984/exported/policy.onnx" }
    $modelHash = ($modelRow -split "\s+", 2)[0]
    if ($modelHash -ne $LhyExpectedModelSha256) {
        throw "The local ONNX is not the approved 181984 model: $modelHash"
    }

    $configPath = Join-Path $LhyLocalRoot "deploy\robots\go2_loco\config\config.yaml"
    $configText = Get-Content -LiteralPath $configPath -Raw
    $requiredConfig = @(
        "policy_dir: ../../../logs/loco_lbc_181984",
        "fixed_cmd: [0.75, 0.0, 0.0]",
        "command_source: uwb",
        "bearing_filter_alpha: 1.0",
        "position_filter_alpha: 1.0"
    )
    foreach ($needle in $requiredConfig) {
        if (-not $configText.Contains($needle)) {
            throw "Current config is missing required value: $needle"
        }
    }
    $stopMappingCount = [regex]::Matches(
        $configText, [regex]::Escape("Passive: LT + Y.on_pressed")).Count
    if ($stopMappingCount -ne 2) {
        throw "Both enabled stop transitions must use LT + Y."
    }

    $deployPath = Join-Path $LhyLocalRoot "logs\loco_lbc_181984\params\deploy.yaml"
    $deployText = Get-Content -LiteralPath $deployPath -Raw
    foreach ($needle in @(
        "command_contract:", "min_vx: 0.35", "max_vx: 0.75", "max_vy: 0.0",
        "max_wz: 0.40", "distance_slow_enabled: false",
        "heading_slow_enabled: false", "maze_goal_distance_m: 0.0",
        "maze_max_vx: 0.75"
    )) {
        if (-not $deployText.Contains($needle)) {
            throw "Model deploy contract is missing required value: $needle"
        }
    }

    $manifestText = ($rows -join "`n") + "`n"
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($manifestText)
        $releaseHash = ([BitConverter]::ToString($sha.ComputeHash($bytes))).Replace("-", "").ToLowerInvariant()
    }
    finally {
        $sha.Dispose()
    }

    [pscustomobject]@{
        ReleaseHash = $releaseHash
        ModelHash = $modelHash
        Text = $manifestText
        Rows = $rows
    }
}
