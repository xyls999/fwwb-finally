"""Focused tests for side-wall stall and reactive stair-lift shaping."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import unittest

import torch


ROOT = Path(__file__).resolve().parents[2]
tools_module = sys.modules.setdefault("tools", ModuleType("tools"))
base_env_module = sys.modules.setdefault("tools.base_env", ModuleType("tools.base_env"))
base_reward_module = ModuleType("tools.base_env.base_reward")
base_reward_module.RewardProcessBase = object
sys.modules["tools.base_env.base_reward"] = base_reward_module
setattr(tools_module, "base_env", base_env_module)
setattr(base_env_module, "base_reward", base_reward_module)

spec = importlib.util.spec_from_file_location(
    "teacher_reactive_reward_process",
    ROOT / "agent_ppo" / "feature" / "reward_process.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
RewardProcess = module.RewardProcess


class _Scene(dict):
    def __init__(self, robot, sensors):
        super().__init__(robot=robot)
        self.sensors = sensors


class TeacherReactiveRewardTest(unittest.TestCase):
    def test_side_wall_stall_requires_command_and_persistence(self):
        reward = RewardProcess.__new__(RewardProcess)
        grid = torch.ones(1, 16, 16)
        grid[:, :3, :12] = -1.0
        command = torch.tensor([[0.25, 0.0, 0.0]])
        robot = SimpleNamespace(
            data=SimpleNamespace(
                root_lin_vel_b=torch.zeros(1, 3),
                root_ang_vel_b=torch.zeros(1, 3),
            )
        )
        reward.env = SimpleNamespace(
            num_envs=1,
            device=torch.device("cpu"),
            common_step_counter=0,
        )
        reward._height_grid = lambda: grid
        reward._goal_delta_body = lambda: (torch.zeros(1, 2), torch.tensor([3.0]))
        reward._tracking_command = lambda _name="base_velocity": command
        reward._get_robot_asset = lambda: robot
        reward._maze_context_gate = lambda *args, **kwargs: torch.ones(1)
        reward._done_mask = lambda: torch.zeros(1, dtype=torch.bool)

        costs = []
        for frame in range(7):
            reward.env.common_step_counter = frame
            costs.append(
                reward._reward_side_wall_stuck(grace_steps=3, ramp_steps=2).item()
            )
        self.assertEqual(costs[2], 0.0)
        self.assertGreater(costs[-1], 0.0)

        command.zero_()
        reward.env.common_step_counter += 1
        self.assertEqual(
            reward._reward_side_wall_stuck(grace_steps=3, ramp_steps=2).item(),
            0.0,
        )

    def test_left_wall_escape_prefers_right_turn(self):
        reward = RewardProcess.__new__(RewardProcess)
        grid = torch.ones(1, 16, 16)
        grid[:, :3, :12] = -1.0
        robot = SimpleNamespace(
            data=SimpleNamespace(
                root_lin_vel_b=torch.zeros(1, 3),
                root_ang_vel_b=torch.tensor([[0.0, 0.0, -0.40]]),
            )
        )
        reward.env = SimpleNamespace(
            num_envs=1,
            device=torch.device("cpu"),
            common_step_counter=0,
        )
        reward._height_grid = lambda: grid
        reward._goal_delta_body = lambda: (torch.zeros(1, 2), torch.tensor([3.0]))
        reward._tracking_command = lambda _name="base_velocity": torch.tensor(
            [[0.25, 0.0, 0.0]]
        )
        reward._get_robot_asset = lambda: robot
        reward._maze_context_gate = lambda *args, **kwargs: torch.ones(1)
        reward._done_mask = lambda: torch.zeros(1, dtype=torch.bool)

        for frame in range(5):
            reward.env.common_step_counter = frame
            preferred = reward._reward_side_wall_escape(grace_steps=2)
        robot.data.root_ang_vel_b[:, 2] = 0.40
        reward.env.common_step_counter += 1
        opposite = reward._reward_side_wall_escape(grace_steps=2)
        self.assertGreater(preferred.item(), opposite.item())

    def test_toe_strike_opens_high_lift_window_but_flat_gait_is_bounded(self):
        reward = RewardProcess.__new__(RewardProcess)
        body_ids = [0, 1, 2, 3]
        forces = torch.tensor(
            [[[10.0, 0.0, 1.0], [0.0, 0.0, 20.0], [0.0, 0.0, 20.0], [0.0, 0.0, 20.0]]]
        )
        foot_pos = torch.zeros(1, 4, 3)
        foot_vel = torch.zeros(1, 4, 3)
        sensor = SimpleNamespace(data=SimpleNamespace(net_forces_w=forces))
        robot = SimpleNamespace(
            data=SimpleNamespace(
                body_pos_w=foot_pos,
                body_lin_vel_w=foot_vel,
                root_lin_vel_w=torch.zeros(1, 3),
            )
        )
        reward.env = SimpleNamespace(
            num_envs=1,
            device=torch.device("cpu"),
            common_step_counter=0,
            scene=_Scene(robot, {"contact": sensor}),
        )
        reward._get_foot_sensor_cfg = lambda: SimpleNamespace(
            name="contact", body_ids=body_ids
        )
        reward._get_foot_asset_cfg = lambda: SimpleNamespace(
            name="robot", body_ids=body_ids
        )
        reward._tracking_command = lambda _name="base_velocity": torch.tensor(
            [[0.25, 0.0, 0.0]]
        )
        reward._stair_context_gate = lambda: torch.ones(1)
        reward._done_mask = lambda: torch.zeros(1, dtype=torch.bool)

        self.assertEqual(reward._reward_stair_toe_reaction_lift().item(), 0.0)
        forces[:, 0] = 0.0
        foot_pos[:, 0, 2] = 0.20
        foot_vel[:, 0, 2] = 0.35
        reward.env.common_step_counter += 1
        self.assertGreater(reward._reward_stair_toe_reaction_lift().item(), 0.90)

        reward.env._stair_toe_reaction_steps.zero_()
        reward.env.common_step_counter += 1
        excessive = reward._reward_excessive_foot_lift().item()
        self.assertGreater(excessive, 0.0)

        reward.env._stair_toe_reaction_steps[:, 0] = 2
        reward.env.common_step_counter += 1
        allowed = reward._reward_excessive_foot_lift().item()
        self.assertLess(allowed, excessive)


if __name__ == "__main__":
    unittest.main()
