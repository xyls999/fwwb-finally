"""Regression checks for the Track teacher fine-tuning configuration."""

from pathlib import Path
import importlib.util
import inspect
import sys
import tomllib
import unittest
from types import ModuleType, SimpleNamespace

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agent_ppo.conf.conf import Config, TrackNavConfig  # noqa: E402


def _load_reward_process_for_test():
    """Load project reward logic without the platform-only ``tools`` wheel."""
    base_reward_module = ModuleType("tools.base_env.base_reward")

    class RewardProcessBase:
        def _get_robot_asset(self):
            return self.env.scene["robot"]

    base_reward_module.RewardProcessBase = RewardProcessBase
    observation_module = ModuleType("tools.base_env.observation_process")

    class ObservationProcess:
        pass

    observation_module.ObservationProcess = ObservationProcess
    sys.modules.setdefault("tools", ModuleType("tools"))
    sys.modules.setdefault("tools.base_env", ModuleType("tools.base_env"))
    sys.modules["tools.base_env.base_reward"] = base_reward_module
    sys.modules["tools.base_env.observation_process"] = observation_module
    spec = importlib.util.spec_from_file_location(
        "track_teacher_reward_process_under_test",
        ROOT / "agent_ppo" / "feature" / "reward_process.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RewardProcess


class _FakeScene:
    def __init__(self, robot, scanner):
        self.robot = robot
        self.sensors = {"height_scanner": scanner}

    def __getitem__(self, name):
        if name != "robot":
            raise KeyError(name)
        return self.robot


class TrackTeacherTrainingConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config_path = ROOT / "agent_ppo" / "conf" / "train_env_conf_track_nav.toml"
        with config_path.open("rb") as config_file:
            cls.config = tomllib.load(config_file)

    def test_track_teacher_uses_k16_compatible_checkpoint(self):
        self.assertIs(Config.CURRENT, TrackNavConfig)
        self.assertEqual(TrackNavConfig.task_type, "track")
        self.assertEqual(TrackNavConfig.algorithm, "ppo")
        self.assertEqual(TrackNavConfig.ckpt_name, "model.ckpt-nav")

        checkpoint = torch.load(
            ROOT / "ckpt" / "model.ckpt-15809.pkl",
            map_location="cpu",
            weights_only=True,
        )
        self.assertEqual(tuple(checkpoint["actor.0.weight"].shape), (512, 80))
        self.assertEqual(tuple(checkpoint["critic.0.weight"].shape), (512, 95))
        self.assertEqual(tuple(checkpoint["encoder.0.weight"].shape), (512, 256))

        configure = tomllib.loads(
            (ROOT / "conf" / "configure_app.toml").read_text(encoding="utf-8")
        )
        self.assertTrue(configure["app"]["preload_model"])
        self.assertEqual(configure["app"]["preload_model_id"], 15809)

    def test_commands_bridge_k16_and_deploy_speed_domains(self):
        commands = self.config["commands"]
        self.assertEqual(commands["limit"]["lin_vel_x"], [0.0, 0.80])
        self.assertEqual(commands["ranges"]["lin_vel_x"], [0.55, 0.80])
        self.assertEqual(commands["ranges"]["ang_vel_yaw"], [0.0, 0.0])

        phase_commands = self.config["rl_navigation"]
        self.assertFalse(phase_commands["phase_command_enabled"])
        self.assertEqual(phase_commands["pre_maze_lin_vel_x"], [0.55, 0.80])
        self.assertEqual(phase_commands["maze_lin_vel_x"], [0.55, 0.80])

        self.assertEqual(phase_commands["eval_command"], [0.55, 0.0, 0.0])

    def test_locomotion_rewards_keep_forward_gait_anchor(self):
        rewards = self.config["rewards"]
        speed_weight = rewards["track_lin_vel_xy"]["weight"]
        overspeed_weight = rewards["command_speed_advantage"]["weight"]
        posture_weight = rewards["pose_score_formula"]["weight"]

        self.assertEqual(speed_weight, 1.25)
        self.assertEqual(overspeed_weight, 1.80)
        self.assertEqual(
            rewards["command_speed_advantage"]["params"]["max_surplus"], 1.00
        )
        self.assertEqual(posture_weight, 5.0)
        self.assertEqual(rewards["energy_score_formula"]["weight"], 2.65)
        self.assertEqual(rewards["flat_orientation"]["weight"], -0.55)

    def test_wall_penalty_has_stationary_baseline_and_speed_growth(self):
        rewards = self.config["rewards"]
        collision = rewards["wall_collision"]
        params = collision["params"]
        self.assertEqual(collision["weight"], -8.0)
        self.assertEqual(params["touch_penalty"], 0.12)
        self.assertEqual(params["slow_speed"], 0.15)
        self.assertEqual(params["impact_speed"], 0.55)
        self.assertGreater(params["impact_penalty"], params["touch_penalty"])
        self.assertIn("wall_stall_penalty", rewards)
        self.assertIn("wall_proximity", rewards)

    def test_completion_reward_dominates_time_penalty(self):
        rewards = self.config["rewards"]
        self.assertEqual(rewards["task_complete"]["weight"], 190.0)
        self.assertEqual(rewards["reach_goal"]["weight"], 38.0)
        self.assertLess(rewards["navigation_time"]["weight"], 0.0)
        self.assertGreater(rewards["navigation_time"]["weight"], -0.01)

    def test_height_scan_rewards_use_local_foot_context(self):
        clearance = self.config["rewards"]["feet_clearance"]["params"]
        self.assertEqual(clearance["near_x_start"], 2)
        self.assertEqual(clearance["near_x_end"], 10)
        self.assertEqual(clearance["body_y_start"], 5)
        self.assertEqual(clearance["body_y_end"], 11)
        self.assertEqual(clearance["delta_quantile"], 0.85)

    def test_navigation_and_score_calibration_use_the_same_reference(self):
        rewards = self.config["rewards"]
        self.assertEqual(
            rewards["forward_heading_velocity"]["params"]["target_speed"], 0.58
        )
        self.assertEqual(
            rewards["goal_velocity_projection"]["params"]["max_speed"], 0.80
        )
        self.assertEqual(rewards["score_guidance"]["params"]["power_scale"], 45.0)
        self.assertEqual(rewards["forward_overspeed_penalty"]["weight"], 0.0)
        self.assertEqual(rewards["forward_overspeed_penalty"]["params"]["speed_limit"], 0.85)

    def test_k16_obstacle_baseline_is_not_mixed_with_external_disturbances(self):
        self.assertNotIn("sub_terrains_random", self.config["terrain"]["track"])
        domain_rand = self.config["domain_rand"]
        self.assertTrue(domain_rand["enable_domain_rand"])
        self.assertFalse(domain_rand["push_robots"])
        self.assertEqual(domain_rand["max_push_vel_xy"], 0.0)
        self.assertFalse(self.config["noise"]["add_noise"])

    def test_uncalibrated_teacher_uwb_controller_is_disabled(self):
        command = self.config["track_uwb_command"]
        self.assertFalse(command["enabled"])

    def test_teacher_observes_near_cells_used_by_wall_rewards(self):
        self.assertEqual(self.config["teacher_observation"]["near_scan_mask_cols"], 0)
        self.assertEqual(TrackNavConfig.height_scan_near_mask_cols, 0)

        spec = importlib.util.spec_from_file_location(
            "nav_observation_utils_teacher_test",
            ROOT / "agent_ppo" / "feature" / "nav_observation_utils.py",
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        obs = torch.ones(1, 301)
        unmasked = module.zero_near_height_scan(obs, 45, near_cols=0)
        legacy = module.zero_near_height_scan(obs, 45, near_cols=5)
        self.assertTrue(torch.equal(unmasked, obs))
        self.assertTrue(
            torch.equal(
                legacy[:, 45:301].reshape(1, 16, 16)[:, :, :5],
                torch.zeros(1, 16, 5),
            )
        )

    def test_maze_rewards_enable_detours_without_firing_on_stairs(self):
        rewards = self.config["rewards"]
        self.assertGreater(rewards["obstacle_detour"]["weight"], 0.0)
        for name in (
            "goal_heading_alignment",
            "goal_velocity_projection",
            "goal_backtrack_penalty",
            "approach_goal",
        ):
            self.assertTrue(rewards[name]["params"]["relieve_when_blocked"])

        RewardProcess = _load_reward_process_for_test()
        process = RewardProcess()
        grid = torch.zeros(1, 16, 16)
        grid[:, 6:10, :6] = -1.0  # front pillar
        grid[:, 10:, :6] = -1.0  # right side blocked; left side clear
        pos_w = torch.zeros(1, 3)
        ray_hits_w = torch.zeros(1, 256, 3)
        ray_hits_w[..., 2] = -grid.reshape(1, 256)
        scanner = SimpleNamespace(
            data=SimpleNamespace(pos_w=pos_w, ray_hits_w=ray_hits_w)
        )
        robot = SimpleNamespace(
            data=SimpleNamespace(
                root_pos_w=torch.tensor([[30.0, 0.0, 0.35]]),
                root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
                root_ang_vel_b=torch.tensor([[0.0, 0.0, 0.45]]),
                root_lin_vel_b=torch.zeros(1, 3),
            )
        )
        process.env = SimpleNamespace(
            num_envs=1,
            device=torch.device("cpu"),
            goal_positions=torch.tensor([[36.0, 0.0, 0.0]]),
            scene=_FakeScene(robot, scanner),
        )
        self.assertGreater(process._reward_obstacle_detour().item(), 0.0)
        # The gate follows measured final-goal distance, not a hard-coded 36 m
        # Track length.  This remains maze-active on a differently placed map.
        process.env.goal_positions[:, 0] = 100.0
        robot.data.root_pos_w[:, 0] = 85.0
        self.assertGreater(process._reward_obstacle_detour().item(), 0.0)
        robot.data.root_pos_w[:, 0] = 10.0  # pre-maze terrain
        self.assertEqual(process._reward_obstacle_detour().item(), 0.0)

    def test_changed_reward_params_match_callable_signatures(self):
        RewardProcess = _load_reward_process_for_test()
        for name in (
            "goal_heading_alignment",
            "goal_velocity_projection",
            "goal_backtrack_penalty",
            "approach_goal",
            "open_space",
            "obstacle_detour",
            "directed_exploration",
        ):
            method = getattr(RewardProcess, f"_reward_{name}")
            accepted = set(inspect.signature(method).parameters) - {"self"}
            configured = set(self.config["rewards"][name].get("params", {}))
            self.assertFalse(
                configured - accepted,
                f"{name} has unsupported params: {sorted(configured - accepted)}",
            )

    def test_missing_goal_does_not_generate_maximum_dense_reward(self):
        RewardProcess = _load_reward_process_for_test()
        process = RewardProcess()
        process.env = SimpleNamespace(
            num_envs=2,
            device=torch.device("cpu"),
            goal_positions=None,
        )
        self.assertTrue(
            torch.equal(process._reward_goal_distance(), torch.zeros(2))
        )

    def test_teacher_extra_sim2real_is_disabled_for_clean_finetune(self):
        curriculum = self.config["track_sim2real"]
        self.assertNotIn("training", self.config)
        self.assertFalse(curriculum["enabled"])


if __name__ == "__main__":
    unittest.main()
