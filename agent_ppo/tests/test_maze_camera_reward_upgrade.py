"""Regression tests for the stair-clearance and camera-maze training upgrade."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import tomllib
import unittest

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# reward_process imports the platform base class, which is unavailable in the
# lightweight unit-test environment.  A minimal stand-in is enough because the
# tests exercise RewardProcess's own event logic.
tools_module = sys.modules.setdefault("tools", ModuleType("tools"))
base_env_module = sys.modules.setdefault("tools.base_env", ModuleType("tools.base_env"))
base_reward_module = ModuleType("tools.base_env.base_reward")
base_reward_module.RewardProcessBase = object
sys.modules.setdefault("tools.base_env.base_reward", base_reward_module)
setattr(tools_module, "base_env", base_env_module)
setattr(base_env_module, "base_reward", base_reward_module)

reward_spec = importlib.util.spec_from_file_location(
    "reward_process_maze_upgrade",
    ROOT / "agent_ppo" / "feature" / "reward_process.py",
)
reward_module = importlib.util.module_from_spec(reward_spec)
reward_spec.loader.exec_module(reward_module)
RewardProcess = reward_module.RewardProcess

from agent_ppo.conf.conf import Config, TrackLBCLocoConfig, TrackNavConfig  # noqa: E402


class MazeCameraRewardUpgradeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (ROOT / "agent_ppo" / "conf" / "train_env_conf_track_nav.toml").open("rb") as handle:
            cls.ppo = tomllib.load(handle)
        with (
            ROOT / "agent_ppo" / "conf" / "train_env_conf_track_track_lbc_loco.toml"
        ).open("rb") as handle:
            cls.camera = tomllib.load(handle)

    def test_default_stage_trains_teacher_before_camera_student(self):
        self.assertIs(Config.CURRENT, TrackNavConfig)
        self.assertEqual(TrackNavConfig.algorithm, "ppo")
        self.assertEqual(TrackLBCLocoConfig.algorithm, "lbc_loco")

    def test_track_contains_maze_and_camera_distillation_consumes_depth(self):
        self.assertIn("open_entry_maze", self.ppo["terrain"]["track"]["sub_terrains"])
        self.assertIn("open_entry_maze", self.camera["terrain"]["track"]["sub_terrains"])
        self.assertEqual(
            self.camera["env_conf"]["task_name"],
            "Unitree-Go2-Velocity-Camera",
        )
        self.assertEqual(
            self.camera["commands"]["limit"]["lin_vel_x"],
            self.ppo["commands"]["limit"]["lin_vel_x"],
        )
        self.assertEqual(
            self.camera["commands"]["ranges"]["lin_vel_x"],
            self.ppo["commands"]["ranges"]["lin_vel_x"],
        )
        self.assertTrue(self.camera["lbc_real_sensor_augmentation"]["enabled"])
        depth = self.camera["lbc_real_sensor_augmentation"]["depth"]
        self.assertGreater(depth["pixel_dropout_prob"], 0.0)
        self.assertGreater(depth["gaussian_noise_scale"], 0.0)
        self.assertGreater(depth["block_occlusion_prob"], 0.0)

    def test_clearance_is_compact_until_toe_reaction(self):
        rewards = self.ppo["rewards"]
        self.assertLessEqual(
            rewards["feet_clearance"]["params"]["target_height"], 0.09
        )
        self.assertGreaterEqual(
            rewards["stair_toe_reaction_lift"]["params"]["target_height"], 0.20
        )
        self.assertLess(rewards["excessive_foot_lift"]["weight"], 0.0)
        self.assertGreaterEqual(rewards["feet_air_time"]["weight"], 0.16)

    def test_collision_and_timeout_are_large_event_costs(self):
        rewards = self.ppo["rewards"]
        self.assertLessEqual(rewards["wall_collision"]["weight"], -8.0)
        self.assertLessEqual(
            rewards["wall_collision"]["params"]["collision_penalty"], 0.25
        )
        self.assertGreaterEqual(
            rewards["wall_collision"]["params"]["impact_penalty"], 2.0
        )
        self.assertLessEqual(rewards["side_wall_stuck"]["weight"], -5.0)
        self.assertLessEqual(rewards["undesired_contacts"]["weight"], -2.0)
        self.assertLessEqual(rewards["termination"]["weight"], -60.0)

    def test_goal_pressure_is_relaxed_and_early_turn_signal_is_enabled(self):
        rewards = self.ppo["rewards"]
        self.assertLessEqual(self.ppo["rl_navigation"]["goal_yaw_kp"], 0.55)
        self.assertLessEqual(self.ppo["rl_navigation"]["goal_yaw_max"], 0.32)
        self.assertLessEqual(rewards["goal_heading_alignment"]["weight"], 0.35)
        self.assertLessEqual(rewards["goal_velocity_projection"]["weight"], 0.40)
        self.assertLessEqual(rewards["goal_lateral_drift"]["weight"], -1.0)
        self.assertGreaterEqual(rewards["anticipatory_wall_turn"]["weight"], 1.0)
        self.assertLessEqual(rewards["anticipatory_wall_risk"]["weight"], -2.0)

    def test_anticipatory_turn_prefers_open_side(self):
        reward = RewardProcess.__new__(RewardProcess)
        reward.env = SimpleNamespace(num_envs=1, device=torch.device("cpu"))
        # +y is left in body coordinates.  The left scan rows are blocked and
        # the right scan rows are open, so the preferred turn is negative yaw.
        grid = torch.ones(1, 16, 16)
        grid[:, 3:6, :] = -1.0
        grid[:, 6:13, :8] = -1.0
        reward._height_grid = lambda: grid
        reward._maze_context_gate = lambda *args, **kwargs: torch.ones(1)
        reward._tracking_command = lambda name="base_velocity": torch.tensor([[0.35, 0.0, 0.0]])
        reward._get_robot_asset = lambda: SimpleNamespace(
            data=SimpleNamespace(
                root_lin_vel_b=torch.tensor([[0.35, 0.0, 0.0]]),
                root_ang_vel_b=torch.tensor([[-0.35, 0.0, -0.35]]),
            )
        )
        preferred = reward._reward_anticipatory_wall_turn()
        reward.env.scene = SimpleNamespace()
        reward._get_robot_asset = lambda: SimpleNamespace(
            data=SimpleNamespace(
                root_lin_vel_b=torch.tensor([[0.35, 0.0, 0.0]]),
                root_ang_vel_b=torch.tensor([[0.0, 0.0, 0.35]]),
            )
        )
        opposite = reward._reward_anticipatory_wall_turn()
        self.assertGreater(float(preferred), float(opposite))
        self.assertTrue(torch.isfinite(preferred).all())

    def test_wall_collision_penalty_grows_with_impact_speed(self):
        reward = RewardProcess.__new__(RewardProcess)
        reward.env = SimpleNamespace(num_envs=2, device=torch.device("cpu"))
        reward._get_robot_asset = lambda: SimpleNamespace(
            data=SimpleNamespace(root_lin_vel_b=torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
        )
        reward._height_grid = lambda: torch.full((2, 16, 16), -1.0)
        reward._maze_context_gate = lambda *args, **kwargs: torch.ones(2)

        penalty = reward._reward_wall_collision(
            obstacle_threshold=-0.7,
            wall_score_threshold=0.45,
            collision_penalty=1.0,
        )
        self.assertGreater(float(penalty[0]), 0.5)
        self.assertGreater(float(penalty[1]), float(penalty[0]))

    def test_close_wall_penalty_survives_uncertain_geometry_classification(self):
        reward = RewardProcess.__new__(RewardProcess)
        reward.env = SimpleNamespace(num_envs=2, device=torch.device("cpu"))
        reward._get_robot_asset = lambda: SimpleNamespace(
            data=SimpleNamespace(
                root_lin_vel_b=torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
            )
        )
        reward._height_grid = lambda: torch.full((2, 16, 16), -1.0)
        # Simulate a stair/wall classifier miss.  Strong close-range evidence
        # must still produce a safety cost instead of a flat-zero monitor.
        reward._maze_context_gate = lambda *args, **kwargs: torch.zeros(2)
        reward._goal_delta_body = lambda: (
            torch.zeros(2, 2),
            torch.full((2,), 2.0),
        )

        collision = reward._reward_wall_collision(
            obstacle_threshold=-0.7,
            wall_score_threshold=0.45,
            collision_penalty=1.0,
        )
        stall = reward._reward_wall_stall_penalty(
            obstacle_threshold=-0.7,
            wall_score_threshold=0.38,
        )
        self.assertTrue(torch.all(collision > 0.0))
        self.assertGreater(float(stall[0]), 0.0)

    @unittest.skip("timeout reward is handled by the platform termination configuration")
    def test_timeout_penalizes_only_unfinished_timeouts_as_episode_event(self):
        reward = RewardProcess.__new__(RewardProcess)
        manager = SimpleNamespace(
            time_outs=torch.tensor([True, True, False]),
            active_terms=["goal_reached"],
            get_term=lambda name: torch.tensor([False, True, False]),
        )
        reward.env = SimpleNamespace(
            num_envs=3,
            device=torch.device("cpu"),
            step_dt=0.02,
            termination_manager=manager,
        )
        value = reward._reward_timeout()
        self.assertTrue(torch.equal(value, torch.tensor([50.0, 0.0, 0.0])))

    @unittest.skip("timeout reward is handled by the platform termination configuration")
    def test_timeout_rejects_malformed_goal_reached_term(self):
        reward = RewardProcess.__new__(RewardProcess)
        manager = SimpleNamespace(
            time_outs=torch.tensor([True, False]),
            active_terms=["goal_reached"],
            get_term=lambda name: torch.tensor([True]),
        )
        reward.env = SimpleNamespace(
            num_envs=2,
            device=torch.device("cpu"),
            step_dt=0.02,
            termination_manager=manager,
        )
        with self.assertRaisesRegex(RuntimeError, "shape mismatch"):
            reward._reward_timeout()


if __name__ == "__main__":
    unittest.main()
