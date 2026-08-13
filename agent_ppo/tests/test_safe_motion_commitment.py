"""Checks that mandatory motion remains subordinate to obstacle safety."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


ROOT = Path(__file__).resolve().parents[2]


@unittest.skipIf(torch is None, "torch is not installed in the lightweight local Python")
class SafeMotionCommitmentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tools_module = sys.modules.setdefault("tools", ModuleType("tools"))
        base_env_module = sys.modules.setdefault(
            "tools.base_env", ModuleType("tools.base_env")
        )
        base_reward_module = ModuleType("tools.base_env.base_reward")
        base_reward_module.RewardProcessBase = object
        sys.modules["tools.base_env.base_reward"] = base_reward_module
        setattr(tools_module, "base_env", base_env_module)
        setattr(base_env_module, "base_reward", base_reward_module)

        spec = importlib.util.spec_from_file_location(
            "reward_process_safe_motion_test",
            ROOT / "agent_ppo" / "feature" / "reward_process.py",
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        cls.RewardProcess = module.RewardProcess

    def _reward(self, commands, velocities, grids, stair_gate=None, quaternions=None):
        count = commands.shape[0]
        reward = self.RewardProcess.__new__(self.RewardProcess)
        reward.env = SimpleNamespace(num_envs=count, device=torch.device("cpu"))
        if quaternions is None:
            quaternions = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(count, 1)
        reward._get_robot_asset = lambda: SimpleNamespace(
            data=SimpleNamespace(
                root_lin_vel_b=velocities,
                root_quat_w=quaternions,
            )
        )
        reward._tracking_command = lambda _name="base_velocity": commands
        reward._height_grid = lambda: grids
        reward._stair_context_gate = lambda: (
            torch.zeros(count) if stair_gate is None else stair_gate
        )
        reward._maze_context_gate = lambda *args, **kwargs: torch.ones(count)
        reward._goal_delta_body = lambda: (
            torch.zeros(count, 2),
            torch.full((count,), 2.0),
        )
        reward._done_mask = lambda: torch.zeros(count, dtype=torch.bool)
        return reward._reward_safe_motion_commitment()

    def test_idle_cost_is_high_in_open_space_and_suppressed_at_a_front_wall(self):
        commands = torch.tensor([[0.20, 0.0, 0.0]]).repeat(3, 1)
        velocities = torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.12, 0.0, 0.0]]
        )
        grids = torch.ones(3, 16, 16)
        grids[1] = -1.0

        cost = self._reward(commands, velocities, grids)

        self.assertGreater(cost[0].item(), 0.90)
        self.assertLess(cost[1].item(), 0.10)
        self.assertLess(cost[2].item(), cost[0].item())

    def test_turning_stairs_and_posture_recovery_reduce_forward_pressure(self):
        commands = torch.tensor(
            [
                [0.20, 0.0, 0.0],
                [0.20, 0.0, 0.40],
                [0.20, 0.0, 0.0],
                [0.20, 0.0, 0.0],
            ]
        )
        velocities = torch.zeros(4, 3)
        grids = torch.ones(4, 16, 16)
        stair_gate = torch.tensor([0.0, 0.0, 1.0, 0.0])
        quaternions = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(4, 1)
        quaternions[3] = torch.tensor([0.939373, 0.342898, 0.0, 0.0])

        cost = self._reward(
            commands,
            velocities,
            grids,
            stair_gate=stair_gate,
            quaternions=quaternions,
        )

        self.assertLess(cost[1].item(), cost[0].item() * 0.35)
        self.assertLess(cost[2].item(), cost[0].item() * 0.60)
        self.assertLess(cost[3].item(), cost[0].item() * 0.05)


if __name__ == "__main__":
    unittest.main()
