"""Focused regression checks for the conservative TrackNav teacher stage."""

from pathlib import Path
import sys
import tomllib
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

try:
    import torch
    from torch import nn
except ModuleNotFoundError:  # Lightweight local config validation has no torch.
    torch = None
    nn = None


class TrackTeacherRobustnessConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "agent_ppo" / "conf" / "train_env_conf_track_nav.toml"
        with path.open("rb") as config_file:
            cls.config = tomllib.load(config_file)

    def test_speed_distribution_covers_slow_recovery_and_normal_motion(self):
        from agent_ppo.conf.conf import Config, TrackNavConfig

        self.assertIs(Config.CURRENT, TrackNavConfig)
        commands = self.config["commands"]
        navigation = self.config["rl_navigation"]

        self.assertEqual(commands["ranges"]["lin_vel_x"], [0.12, 0.55])
        self.assertEqual(commands["ranges"]["ang_vel_yaw"], [-0.40, 0.40])
        for phase in ("pre_maze_lin_vel_x", "slope_lin_vel_x", "stairs_lin_vel_x", "maze_lin_vel_x"):
            self.assertEqual(navigation[phase], [0.12, 0.50])
        self.assertFalse(navigation["terrain_phase_speed_enabled"])
        self.assertFalse(navigation["stair_adaptive_speed_enabled"])

    def test_signal_randomization_has_clean_cycles_and_bounded_gaps(self):
        sim2real = self.config["sim2real"]

        self.assertTrue(sim2real["enabled"])
        self.assertTrue(sim2real["cyclic_disturbance"])
        self.assertEqual(sim2real["cycle_base_strength"], 0.0)
        self.assertEqual(sim2real["cycle_peak_strength"], sim2real["max_strength"])
        self.assertEqual(sim2real["uwb_stale_duration_steps"], [3, 15])
        self.assertEqual(sim2real["uwb_dropout_duration_steps"], [3, 20])
        self.assertLessEqual(sim2real["uwb_dropout_probability"], 0.002)
        self.assertEqual(sim2real["update_interval_steps"], [4, 12])
        self.assertEqual(sim2real["tail_interval_steps"], [13, 25])
        self.assertEqual(sim2real["extreme_interval_steps"], [26, 35])
        self.assertTrue(sim2real["position_filter_enabled"])

    def test_risk_costs_target_impacts_and_persistent_blocks(self):
        rewards = self.config["rewards"]

        self.assertLessEqual(rewards["termination"]["weight"], -60.0)
        self.assertGreaterEqual(
            rewards["termination"]["params"]["high_difficulty_scale"], 0.8
        )
        self.assertLessEqual(rewards["persistent_wall_push"]["weight"], -7.0)
        self.assertLessEqual(rewards["side_wall_stuck"]["weight"], -5.0)
        self.assertGreater(rewards["wall_proximity"]["weight"], -1.0)
        self.assertLessEqual(
            rewards["wall_collision"]["params"]["collision_penalty"], 0.25
        )
        self.assertGreaterEqual(
            rewards["wall_collision"]["params"]["impact_penalty"], 2.0
        )
        self.assertLessEqual(
            rewards["wall_proximity_brake"]["params"]["safe_speed"], 0.14
        )
        self.assertLessEqual(
            rewards["stair_transition_stability"]["weight"], -0.45
        )
        self.assertLessEqual(rewards["safe_motion_commitment"]["weight"], -2.0)
        self.assertGreaterEqual(
            rewards["safe_motion_commitment"]["params"]["turn_relief_wz"],
            0.30,
        )

    def test_track_teacher_uses_soft_reference_constraint_without_actor_deadlock(self):
        from agent_ppo.conf.conf import TrackNavConfig

        self.assertEqual(TrackNavConfig.hard_reference_kl, 0.0)
        self.assertGreater(TrackNavConfig.reference_kl_coef, 0.0)
        self.assertGreater(TrackNavConfig.action_anchor_coef, 0.0)
        self.assertGreater(TrackNavConfig.soft_reference_kl, 0.0)
        self.assertGreater(TrackNavConfig.target_update_kl, 0.0)
        self.assertGreater(
            TrackNavConfig.action_anchor_ema_max,
            TrackNavConfig.action_anchor_ema,
        )

        source = (
            ROOT / "agent_ppo" / "algorithm" / "algorithm_ppo.py"
        ).read_text(encoding="utf-8")
        self.assertIn("self.target_update_kl", source)
        self.assertIn("update_kl_guarded_batches", source)

    def test_filtered_uwb_drives_both_command_and_actor_observation(self):
        source = (
            ROOT / "agent_ppo" / "workflow" / "train_workflow.py"
        ).read_text(encoding="utf-8")
        packet_index = source.index(
            "command_obs, sim2real_uwb_stats = sim2real_augmenter.apply_uwb(obs)"
        )
        command_index = source.index(
            "_apply_navigation_controller_command(\n                command_obs",
            packet_index,
        )
        self.assertLess(packet_index, command_index)
        self.assertIn("policy_obs, include_uwb=False", source)


@unittest.skipIf(torch is None, "torch is not installed in the lightweight local Python")
class TrackTeacherRobustnessRuntimeTest(unittest.TestCase):
    def test_sensor_curriculum_reaches_the_configured_endpoint(self):
        from agent_ppo.feature.track_sim2real import TrackSim2RealAugmenter

        augmenter = TrackSim2RealAugmenter(
            num_envs=4,
            num_actions=12,
            device="cpu",
            config={"max_strength": 0.075},
        )
        augmenter.strength = 0.0375
        self.assertAlmostEqual(augmenter._curriculum_ratio(), 0.5)
        augmenter.strength = 0.075
        self.assertAlmostEqual(augmenter._curriculum_ratio(), 1.0)

    def test_uwb_dropout_holds_the_last_valid_goal(self):
        from agent_ppo.feature.track_sim2real import TrackSim2RealAugmenter

        augmenter = TrackSim2RealAugmenter(
            num_envs=2,
            num_actions=12,
            device="cpu",
            config={
                "max_strength": 0.075,
                "update_interval_steps": [1, 1],
                "tail_interval_probability": 0.0,
                "extreme_interval_probability": 0.0,
                "position_filter_enabled": False,
                "bearing_bias_max_rad": 0.0,
                "distance_scale_error": 0.0,
                "bearing_noise_std_rad": 0.0,
                "distance_noise_std_m": 0.0,
                "stale_burst_start_prob": 0.0,
                "dropout_burst_start_prob": 0.0,
                "jump_burst_start_prob": 0.0,
            },
        )
        augmenter.strength = augmenter.max_strength
        augmenter.uwb_packet_process.set_strength(1.0)
        previous_goal = torch.tensor([[0.2, -0.1, 0.3], [0.4, 0.1, 0.5]])
        observation = torch.zeros(2, augmenter.GOAL_END)
        observation[:, augmenter.GOAL_START : augmenter.GOAL_END] = previous_goal
        baseline, _ = augmenter.apply_uwb(observation)
        cached_goal = baseline[:, augmenter.GOAL_START : augmenter.GOAL_END].clone()
        augmenter.uwb_packet_process.dropout_probability = 1.0
        observation[:, augmenter.GOAL_START : augmenter.GOAL_END] = 0.9

        output, metrics = augmenter.apply_observation(observation)

        self.assertTrue(
            torch.allclose(
                output[:, augmenter.GOAL_START : augmenter.GOAL_END],
                cached_goal,
                atol=1.0e-7,
            )
        )
        self.assertEqual(metrics["sim2real_sensor_strength"].item(), 1.0)
        self.assertEqual(metrics["sim2real_uwb_dropout_ratio"].item(), 1.0)

    def test_vectorized_reset_only_clears_finished_environments(self):
        from agent_ppo.feature.track_sim2real import TrackSim2RealAugmenter

        augmenter = TrackSim2RealAugmenter(
            num_envs=2,
            num_actions=12,
            device="cpu",
            config={
                "update_interval_steps": [3, 3],
                "tail_interval_probability": 0.0,
                "extreme_interval_probability": 0.0,
                "position_filter_enabled": False,
            },
        )
        augmenter.action_history.fill_(1.0)
        augmenter.scan_valid.fill_(True)
        observation = torch.zeros(2, augmenter.GOAL_END)
        observation[:, augmenter.GOAL_START] = 0.20
        observation[:, augmenter.GOAL_START + 2] = 0.10
        augmenter.apply_uwb(observation)

        augmenter.reset(torch.tensor([True, False]))

        self.assertTrue(
            torch.equal(
                augmenter.action_history[:, 0],
                torch.zeros_like(augmenter.action_history[:, 0]),
            )
        )
        self.assertTrue(
            torch.equal(
                augmenter.action_history[:, 1],
                torch.ones_like(augmenter.action_history[:, 1]),
            )
        )
        self.assertFalse(augmenter.scan_valid[0].item())
        self.assertTrue(augmenter.scan_valid[1].item())
        self.assertFalse(augmenter.uwb_packet_process._initialized[0].item())
        self.assertTrue(augmenter.uwb_packet_process._initialized[1].item())

    @unittest.skip("requires the platform common_python package")
    def test_hard_kl_recovery_only_blends_actor_parameters(self):
        from agent_ppo.algorithm.algorithm_ppo import AlgorithmPPO

        class TinyPolicy(nn.Module):
            def __init__(self, actor_value: float, critic_value: float):
                super().__init__()
                self.actor = nn.Linear(1, 1, bias=False)
                self.critic = nn.Linear(1, 1, bias=False)
                self.actor.weight.data.fill_(actor_value)
                self.critic.weight.data.fill_(critic_value)

        algorithm = AlgorithmPPO.__new__(AlgorithmPPO)
        algorithm.actor_critic = TinyPolicy(1.0, 1.0)
        algorithm.reference_actor_critic = TinyPolicy(0.0, 0.0)
        algorithm.action_anchor_ema = 0.00015
        algorithm.action_anchor_ema_max = 0.0012
        algorithm.soft_reference_kl = 0.025
        algorithm.hard_reference_kl = 0.080
        algorithm.reference_kl_anchor_gain = 1.0
        algorithm.last_reference_anchor_alpha = 0.0

        algorithm._blend_actor_towards_reference(
            torch.tensor(0.081), minimum_alpha=0.20
        )

        self.assertAlmostEqual(algorithm.actor_critic.actor.weight.item(), 0.8)
        self.assertAlmostEqual(algorithm.actor_critic.critic.weight.item(), 1.0)
        self.assertAlmostEqual(algorithm.last_reference_anchor_alpha, 0.20)


if __name__ == "__main__":
    unittest.main()
