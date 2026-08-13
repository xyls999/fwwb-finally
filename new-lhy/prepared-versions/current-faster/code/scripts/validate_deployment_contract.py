#!/usr/bin/env python3
"""Validate that the robot config and model deploy contract agree."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


EXPECTED_POLICY_DIR = "../../../logs/loco_lbc_181984"
EXPECTED_COMMAND = {
    "min_vx": 0.35,
    "max_vx": 0.75,
    "max_vy": 0.0,
    "max_wz": 0.40,
    "maze_goal_distance_m": 0.0,
    "maze_max_vx": 0.75,
}


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("deploy", type=Path)
    args = parser.parse_args()

    vision = load_yaml(args.config)["FSM"]["VisionLoco"]
    deploy = load_yaml(args.deploy)
    contract = deploy["command_contract"]

    if vision["policy_dir"] != EXPECTED_POLICY_DIR:
        raise ValueError(f"unexpected policy_dir: {vision['policy_dir']}")
    if vision["command_source"] != "uwb":
        raise ValueError("VisionLoco.command_source must be uwb")
    if "stair_recovery" in vision:
        raise ValueError("obsolete stair_recovery config is still present")
    if "forward_posture_enabled" in vision.get("uwb", {}):
        raise ValueError("obsolete forward posture config is still present")
    if len(vision["safety"]["target_lower"]) != 12:
        raise ValueError("safety.target_lower must contain 12 values")
    if len(vision["safety"]["target_upper"]) != 12:
        raise ValueError("safety.target_upper must contain 12 values")

    for key, expected in EXPECTED_COMMAND.items():
        actual = float(contract[key])
        if actual != expected:
            raise ValueError(f"command_contract.{key}={actual}, expected {expected}")
    if contract["distance_slow_enabled"] is not False:
        raise ValueError("distance_slow_enabled must be false")
    if contract["heading_slow_enabled"] is not False:
        raise ValueError("heading_slow_enabled must be false")

    if float(deploy["step_dt"]) != 0.02:
        raise ValueError("model step_dt must be 0.02")
    scale = deploy["actions"]["JointPositionAction"]["scale"]
    if [float(value) for value in scale] != [0.25] * 12:
        raise ValueError("JointPositionAction.scale must be 12 x 0.25")

    print("DEPLOYMENT_CONTRACT_PASS")


if __name__ == "__main__":
    main()
