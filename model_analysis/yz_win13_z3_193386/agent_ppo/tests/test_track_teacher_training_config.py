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

from agent_ppo.conf.conf import TrackNavConfig  # noqa: E402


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

    def test_track_teacher_uses_platform_checkpoint_contract(self):
        self.assertEqual(TrackNavConfig.task_type, "track")
        self.assertEqual(TrackNavConfig.algorithm, "ppo")
        self.assertEqual(TrackNavConfig.ckpt_name, "model.ckpt-nav")

        # Checkpoints are platform-managed and are not expected in the local
        # package.  Validate the same input contracts from the stage config.
        actor_input = (
            TrackNavConfig.num_proprio_obs
            + TrackNavConfig.latent_dim
            + TrackNavConfig.num_goal_obs
        )
        critic_input = (
            TrackNavConfig.num_critic_observations
            - TrackNavConfig.num_scan
            + TrackNavConfig.latent_dim
            + TrackNavConfig.num_goal_obs
        )
        self.assertEqual(actor_input, 80)
        self.assertEqual(critic_input, 95)
        self.assertEqual(TrackNavConfig.num_scan, 256)

        configure = tomllib.loads(
            (ROOT / "conf" / "configure_app.toml").read_text(encoding="utf-8")
        )
        self.assertTrue(configure["app"]["preload_model"])
        self.assertIsInstance(configure["app"]["preload_model_id"], int)
        self.assertGreater(configure["app"]["preload_model_id"], 0)

    def test_commands_bridge_k16_and_deploy_speed_domains(self):
        commands = self.config["commands"]
        self.assertEqual(commands["limit"]["lin_vel_x"], [0.0, 0.60])
        self.assertEqual(commands["ranges"]["lin_vel_x"], [0.50, 0.60])
        self.assertEqual(commands["ranges"]["ang_vel_yaw"], [0.0, 0.0])

        phase_commands = self.config["rl_navigation"]
        self.assertFalse(phase_commands["phase_command_enabled"])
        self.assertEqual(phase_commands["pre_maze_lin_vel_x"], [0.0, 0.60])
        self.assertEqual(phase_commands["maze_lin_vel_x"], [0.0, 0.60])

        self.assertEqual(phase_commands["eval_command"], [0.55, 0.0, 0.0])

    def test_velocity_training_uses_static_warm_start_without_fake_stages(self):
        curriculum = self.config["velocity_curriculum"]
        self.assertFalse(curriculum["enabled"])
        self.assertFalse(curriculum["runtime_command_updates"])
        self.assertEqual(curriculum["moving_command_threshold"], 0.15)
        self.assertNotIn("stages", curriculum)
        self.assertEqual(
            self.config["commands"]["ranges"]["lin_vel_x"],
            [0.50, 0.60],
        )
        self.assertFalse(self.config["terrain"]["curriculum"])

    def test_locomotion_rewards_do_not_incentivize_overspeed_or_zero_yaw(self):
        rewards = self.config["rewards"]
        speed_weight = rewards["track_lin_vel_xy"]["weight"]
        overspeed_weight = rewards["command_speed_advantage"]["weight"]
        posture_weight = rewards["pose_score_formula"]["weight"]

        self.assertEqual(speed_weight, 1.25)
        self.assertEqual(overspeed_weight, 0.0)
        self.assertEqual(
            rewards["command_speed_advantage"]["params"]["max_surplus"], 1.00
        )
        self.assertEqual(posture_weight, 5.0)
        self.assertEqual(rewards["energy_score_formula"]["weight"], 2.65)
        self.assertEqual(rewards["flat_orientation"]["weight"], -0.55)
        self.assertEqual(rewards["track_ang_vel_z"]["weight"], 0.0)
        self.assertEqual(rewards["diagonal_gait_symmetry"]["weight"], 0.0)
        self.assertEqual(
            rewards["stand_still_motion"]["params"]["lin_cmd_threshold"],
            rewards["commanded_still_penalty"]["params"]["cmd_threshold"],
        )
        self.assertEqual(rewards["stand_still_motion"]["weight"], -0.75)

        for name in (
            "stair_climb_drive",
            "goal_heading_alignment",
            "approach_goal",
            "goal_distance",
            "reach_goal",
            "task_complete",
            "navigation_time",
            "obstacle_detour",
            "directed_exploration",
        ):
            params = rewards[name]["params"]
            self.assertEqual(params["command_name"], "base_velocity")
            self.assertEqual(params["min_command"], 0.15)

    def test_wall_penalty_has_stationary_baseline_and_speed_growth(self):
        rewards = self.config["rewards"]
        collision = rewards["wall_collision"]
        params = collision["params"]
        self.assertLessEqual(collision["weight"], -10.0)
        self.assertGreaterEqual(params["touch_penalty"], 0.18)
        self.assertEqual(params["slow_speed"], 0.15)
        self.assertEqual(params["impact_speed"], 0.55)
        self.assertGreater(params["impact_penalty"], params["touch_penalty"])
        self.assertIn("wall_stall_penalty", rewards)
        self.assertIn("wall_proximity", rewards)
        proximity = rewards["wall_proximity"]
        self.assertLessEqual(proximity["weight"], -0.60)
        self.assertGreaterEqual(proximity["params"]["front_cols"], 12)
        self.assertGreaterEqual(proximity["params"]["obstacle_threshold"], -0.50)
        self.assertLessEqual(proximity["params"]["wall_score_threshold"], 0.08)
        self.assertNotIn("wall_proximity_brake", rewards)
        detour = rewards["obstacle_detour"]
        self.assertGreaterEqual(detour["params"]["front_cols"], 10)
        self.assertLessEqual(detour["params"]["wall_score_threshold"], 0.15)

    def test_completion_reward_dominates_time_penalty(self):
        rewards = self.config["rewards"]
        self.assertEqual(rewards["task_complete"]["weight"], 190.0)
        self.assertEqual(rewards["reach_goal"]["weight"], 38.0)
        self.assertLess(rewards["navigation_time"]["weight"], 0.0)
        self.assertGreater(rewards["navigation_time"]["weight"], -0.01)

    def test_height_scan_rewards_use_local_foot_context(self):
        rewards = self.config["rewards"]
        clearance = rewards["feet_clearance"]["params"]
        self.assertEqual(clearance["near_x_start"], 2)
        self.assertEqual(clearance["near_x_end"], 10)
        self.assertEqual(clearance["body_y_start"], 5)
        self.assertEqual(clearance["body_y_end"], 11)
        self.assertEqual(clearance["delta_quantile"], 0.85)
        self.assertGreaterEqual(rewards["feet_clearance"]["weight"], 0.14)
        self.assertGreaterEqual(clearance["target_height"], 0.12)
        self.assertGreaterEqual(clearance["terrain_height_scale"], 0.80)
        self.assertGreaterEqual(clearance["max_terrain_extra_height"], 0.12)
        self.assertGreaterEqual(rewards["feet_air_time"]["params"]["threshold"], 0.20)
        self.assertGreaterEqual(rewards["feet_swing_forward"]["weight"], 0.04)
        self.assertGreaterEqual(
            rewards["feet_swing_forward"]["params"]["target_forward"], 0.13
        )
        self.assertGreater(rewards["stair_climb_drive"]["weight"], 0.0)
        self.assertLessEqual(rewards["undesired_contacts"]["weight"], -1.0)


    def test_swing_forward_uses_body_frame_after_turning(self):
        RewardProcess = _load_reward_process_for_test()
        root_pos = torch.zeros(1, 3)
        yaw_90_wxyz = torch.tensor(
            [[2.0 ** -0.5, 0.0, 0.0, 2.0 ** -0.5]]
        )
        feet_world = torch.tensor(
            [[[0.0, 0.20, 0.0], [0.20, 0.0, 0.0]]]
        )
        body_forward = RewardProcess._body_forward_projection(
            feet_world, root_pos, yaw_90_wxyz
        )
        self.assertAlmostEqual(body_forward[0, 0].item(), 0.20, places=5)
        self.assertAlmostEqual(body_forward[0, 1].item(), 0.0, places=5)

        foot_z = torch.tensor([[0.0, 0.0, 0.12, 0.14]])
        stance = torch.tensor([[True, True, False, False]])
        clearance = RewardProcess._swing_foot_clearance(foot_z, stance)
        self.assertAlmostEqual(clearance[0, 2].item(), 0.12, places=5)
        self.assertAlmostEqual(clearance[0, 3].item(), 0.14, places=5)

    def test_stair_drive_matches_up_and_down_direction(self):
        RewardProcess = _load_reward_process_for_test()
        process = RewardProcess()
        robot = SimpleNamespace(data=SimpleNamespace(root_lin_vel_b=torch.zeros(1, 3)))
        scanner = SimpleNamespace(data=SimpleNamespace(
            pos_w=torch.zeros(1, 3), ray_hits_w=torch.zeros(1, 256, 3)
        ))
        process.env = SimpleNamespace(
            num_envs=1,
            device=torch.device("cpu"),
            scene=_FakeScene(robot, scanner),
            command_manager=SimpleNamespace(
                get_command=lambda _name: torch.tensor([[0.55, 0.0, 0.0]])
            ),
        )
        for terrain_sign, correct_z in ((-1.0, 0.10), (1.0, -0.10)):
            grid = torch.zeros(1, 16, 16)
            for col in range(10):
                grid[:, :, col] = terrain_sign * 0.08 * col
            scanner.data.ray_hits_w[..., 2] = -grid.reshape(1, 256)
            robot.data.root_lin_vel_b[:] = torch.tensor([[0.32, 0.0, correct_z]])
            correct = process._reward_stair_climb_drive().item()
            robot.data.root_lin_vel_b[:, 2] = -correct_z
            wrong = process._reward_stair_climb_drive().item()
            self.assertGreater(correct, wrong)
        process.env.command_manager.get_command = lambda _name: torch.zeros(1, 3)
        self.assertEqual(process._reward_stair_climb_drive().item(), 0.0)

    def test_navigation_and_score_calibration_use_the_same_reference(self):
        rewards = self.config["rewards"]
        self.assertEqual(rewards["forward_heading_velocity"]["weight"], 0.0)
        self.assertEqual(
            rewards["forward_heading_velocity"]["params"]["target_speed"], 0.58
        )
        self.assertEqual(
            rewards["goal_velocity_projection"]["params"]["max_speed"], 0.60
        )
        self.assertEqual(
            rewards["goal_velocity_projection"]["params"]["command_name"],
            "base_velocity",
        )
        self.assertEqual(
            rewards["goal_velocity_projection"]["params"]["min_command"], 0.15
        )
        self.assertEqual(rewards["score_guidance"]["params"]["power_scale"], 45.0)
        self.assertLess(rewards["forward_overspeed_penalty"]["weight"], 0.0)
        self.assertEqual(
            rewards["forward_overspeed_penalty"]["params"]["speed_limit"], 0.60
        )
        relative = rewards["command_relative_overspeed"]
        self.assertEqual(relative["weight"], -0.20)
        self.assertEqual(relative["params"]["deadband"], 0.06)
        self.assertEqual(relative["params"]["scale"], 0.20)
        self.assertEqual(relative["params"]["max_penalty"], 9.0)
        self.assertEqual(rewards["stuck_penalty"]["params"]["min_command"], 0.15)
        self.assertEqual(rewards["stuck_penalty"]["params"]["still_speed"], 0.13)

    def test_goal_projection_cannot_reward_exceeding_a_slow_command(self):
        RewardProcess = _load_reward_process_for_test()
        process = RewardProcess()
        commands = torch.tensor(
            [[0.20, 0.0, 0.0], [0.60, 0.0, 0.0], [0.05, 0.0, 0.0]]
        )
        robot = SimpleNamespace(
            data=SimpleNamespace(
                root_pos_w=torch.zeros(3, 3),
                root_quat_w=torch.tensor(
                    [[1.0, 0.0, 0.0, 0.0]] * 3
                ),
                root_lin_vel_b=torch.tensor(
                    [[0.80, 0.0, 0.0], [0.80, 0.0, 0.0], [0.80, 0.0, 0.0]]
                ),
            )
        )
        process.env = SimpleNamespace(
            num_envs=3,
            device=torch.device("cpu"),
            goal_positions=torch.tensor([[5.0, 0.0, 0.0]] * 3),
            scene=_FakeScene(robot, scanner=None),
            command_manager=SimpleNamespace(get_command=lambda _name: commands),
        )

        reward = process._reward_goal_velocity_projection(
            max_speed=0.60, min_command=0.10
        )
        self.assertTrue(
            torch.allclose(reward, torch.tensor([1.0, 1.0, 0.0]))
        )

        commands[:2, 0] = torch.tensor([0.20, 0.60])
        robot.data.root_lin_vel_b[:2, 0] = torch.tensor([0.10, 0.30])
        half_speed_reward = process._reward_goal_velocity_projection(
            max_speed=0.60, min_command=0.10
        )
        self.assertTrue(
            torch.allclose(half_speed_reward[:2], torch.tensor([0.50, 0.50]))
        )

    def test_command_relative_overspeed_is_deadbanded_monotonic_and_bounded(self):
        RewardProcess = _load_reward_process_for_test()
        process = RewardProcess()
        commands = torch.tensor(
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.20, 0.0, 0.0],
             [0.20, 0.0, 0.0], [0.20, 0.0, 0.0], [0.20, 0.0, 0.0],
             [0.50, 0.0, 0.0]]
        )
        robot = SimpleNamespace(
            data=SimpleNamespace(
                root_lin_vel_b=torch.tensor(
                    [[0.05, 0.0, 0.0], [0.20, 0.0, 0.0], [0.25, 0.0, 0.0],
                     [0.27, 0.0, 0.0], [0.42, 0.0, 0.0], [2.00, 0.0, 0.0],
                     [0.75, 0.0, 0.0]]
                )
            )
        )
        process.env = SimpleNamespace(
            scene=_FakeScene(robot, scanner=None),
            command_manager=SimpleNamespace(get_command=lambda _name: commands),
        )

        penalty = process._reward_command_relative_overspeed(
            deadband=0.06, scale=0.15, max_penalty=4.0
        )
        self.assertEqual(penalty[0].item(), 0.0)
        self.assertGreater(penalty[1].item(), 0.0)
        self.assertEqual(penalty[2].item(), 0.0)
        self.assertGreater(penalty[3].item(), 0.0)
        self.assertGreater(penalty[4].item(), penalty[3].item())
        self.assertEqual(penalty[5].item(), 4.0)
        self.assertLess(penalty[6].item(), 0.10)
        weight = self.config["rewards"]["command_relative_overspeed"]["weight"]
        self.assertLess((penalty[1] * weight).item(), 0.0)
        self.assertTrue(torch.isfinite(penalty).all())

        commands = torch.zeros(3, 3)
        robot.data.root_lin_vel_b = torch.tensor(
            [[0.40, 0.0, 0.0], [0.52, 0.0, 0.0], [0.60, 0.0, 0.0]]
        )
        configured = self.config["rewards"]["command_relative_overspeed"]["params"]
        zero_command_penalty = process._reward_command_relative_overspeed(
            **configured
        )
        self.assertTrue(
            bool(torch.all(zero_command_penalty[1:] > zero_command_penalty[:-1]))
        )
        self.assertLess(zero_command_penalty[1].item(), configured["max_penalty"])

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
        source = (ROOT / "agent_ppo" / "feature" / "reward_process.py").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("def _maze_phase_gate", source)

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
            command_manager=SimpleNamespace(
                get_command=lambda _name: torch.tensor([[0.55, 0.0, 0.0]])
            ),
        )
        self.assertGreater(process._reward_obstacle_detour().item(), 0.0)
        # The same wall must trigger regardless of distance to the final goal.
        process.env.goal_positions[:, 0] = 100.0
        robot.data.root_pos_w[:, 0] = 10.0
        self.assertGreater(process._reward_obstacle_detour().item(), 0.0)
        process.env.command_manager.get_command = lambda _name: torch.zeros(1, 3)
        self.assertEqual(process._reward_obstacle_detour().item(), 0.0)

        wall_grid = torch.zeros(1, 16, 16)
        wall_grid[:, 4:12, 4:6] = -1.0
        stair_grid = torch.zeros(1, 16, 16)
        for col in range(10):
            stair_grid[:, :, col] = -0.08 * col
        slow_slope_grid = torch.zeros(1, 16, 16)
        for col in range(10):
            slow_slope_grid[:, :, col] = -0.015 * col
        single_side_wall_grid = torch.zeros(1, 16, 16)
        single_side_wall_grid[:, :3, :10] = -1.0
        wall_gate = process._maze_context_gate(
            wall_grid, obstacle_threshold=-0.55, front_cols=10
        )
        stair_gate = process._maze_context_gate(
            stair_grid, obstacle_threshold=-0.55, front_cols=10
        )
        slow_slope_gate = process._maze_context_gate(
            slow_slope_grid, obstacle_threshold=-0.55, front_cols=10
        )
        single_side_wall_gate = process._maze_context_gate(
            single_side_wall_grid, obstacle_threshold=-0.55, front_cols=10
        )
        self.assertGreater(wall_gate.item(), 0.0)
        self.assertEqual(stair_gate.item(), 0.0)
        self.assertEqual(slow_slope_gate.item(), 0.0)
        self.assertGreater(single_side_wall_gate.item(), 0.0)

    def test_changed_reward_params_match_callable_signatures(self):
        RewardProcess = _load_reward_process_for_test()
        for name in (
            "goal_heading_alignment",
            "goal_velocity_projection",
            "command_relative_overspeed",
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

    def test_navigation_progress_is_gated_off_for_exact_stop_commands(self):
        RewardProcess = _load_reward_process_for_test()
        process = RewardProcess()
        commands = torch.tensor(
            [[0.0, 0.0, 0.0], [0.55, 0.0, 0.0]]
        )
        robot = SimpleNamespace(
            data=SimpleNamespace(
                root_pos_w=torch.zeros(2, 3),
                root_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 2),
                root_lin_vel_b=torch.zeros(2, 3),
            )
        )
        process.env = SimpleNamespace(
            num_envs=2,
            device=torch.device("cpu"),
            goal_positions=torch.zeros(2, 3),
            scene=_FakeScene(robot, scanner=None),
            command_manager=SimpleNamespace(get_command=lambda _name: commands),
            termination_manager=SimpleNamespace(
                terminated=torch.zeros(2, dtype=torch.bool),
                time_outs=torch.zeros(2, dtype=torch.bool),
            ),
        )

        gate = process._moving_command_gate(min_command=0.15)
        self.assertTrue(torch.equal(gate, torch.tensor([0.0, 1.0])))
        self.assertTrue(torch.equal(process._reward_navigation_time(), gate))

        process._goal_vector_body = lambda: (
            torch.zeros(2, 2),
            torch.full((2,), 2.0),
            torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        )
        process._goal_block_relief = lambda *args, **kwargs: torch.ones(2)
        heading = process._reward_goal_heading_alignment()
        self.assertEqual(heading[0].item(), 0.0)
        self.assertGreater(heading[1].item(), 0.0)

        process._has_valid_goal = lambda: True
        process._goal_delta_body = lambda: (torch.zeros(2, 2), torch.ones(2))
        distance = process._reward_goal_distance()
        self.assertEqual(distance[0].item(), 0.0)
        self.assertGreater(distance[1].item(), 0.0)

        completed = process._reward_task_complete()
        reached = process._reward_reach_goal()
        self.assertTrue(torch.equal(completed, torch.ones(2)))
        self.assertTrue(torch.equal(reached, torch.ones(2)))

        process.env._nav_previous_goal_dist = torch.full((2,), 2.0)
        process.env._nav_previous_goal_valid = torch.ones(2, dtype=torch.bool)
        process._goal_delta_body = lambda: (
            torch.zeros(2, 2),
            torch.full((2,), 1.9),
        )
        approach = process._reward_approach_goal()
        self.assertEqual(approach[0].item(), 0.0)
        self.assertGreater(approach[1].item(), 0.0)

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
