"""Regression checks for the Track teacher fine-tuning configuration."""

from pathlib import Path
import sys
import tomllib
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agent_ppo.conf.conf import Config, TrackNavConfig  # noqa: E402


class TrackTeacherTrainingConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config_path = ROOT / "agent_ppo" / "conf" / "train_env_conf_track_nav.toml"
        with config_path.open("rb") as config_file:
            cls.config = tomllib.load(config_file)

    def test_track_teacher_uses_probe_compatible_checkpoint(self):
        self.assertEqual(TrackNavConfig.task_type, "track")
        self.assertEqual(TrackNavConfig.algorithm, "ppo")
        self.assertEqual(TrackNavConfig.ckpt_name, "model.ckpt-nav")

    def test_commands_cover_uwb_speed_with_small_generalization_margin(self):
        commands = self.config["commands"]
        self.assertEqual(commands["limit"]["lin_vel_x"], [0.0, 0.35])
        self.assertEqual(commands["ranges"]["lin_vel_x"], [0.35, 0.35])

        phase_commands = self.config["rl_navigation"]
        for phase in ("pre_maze", "slope", "stairs", "maze"):
            low, high = phase_commands[f"{phase}_lin_vel_x"]
            self.assertEqual(low, 0.35)
            self.assertEqual(high, 0.35)

        self.assertEqual(phase_commands["eval_command"], [0.35, 0.0, 0.0])
        self.assertEqual(phase_commands["suggested_speed_fallback"], 0.35)

    def test_speed_rewards_are_secondary_to_posture_stability(self):
        rewards = self.config["rewards"]
        speed_weight = rewards["track_lin_vel_xy"]["weight"]
        overspeed_weight = rewards["command_speed_advantage"]["weight"]
        posture_weight = rewards["pose_score_formula"]["weight"]

        self.assertGreaterEqual(speed_weight, 0.95)
        self.assertLessEqual(speed_weight, 1.05)
        self.assertEqual(overspeed_weight, 0.975)
        self.assertEqual(
            rewards["command_speed_advantage"]["params"]["max_surplus"], 0.30
        )
        self.assertGreaterEqual(posture_weight, 6.0)
        self.assertGreaterEqual(abs(rewards["posture_stability"]["weight"]), 0.8)
        self.assertEqual(
            rewards["track_lin_vel_xy"]["params"]["forward_overspeed_tolerance"],
            0.30,
        )

    def test_wall_penalty_has_stationary_baseline_and_speed_growth(self):
        rewards = self.config["rewards"]
        collision = rewards["wall_collision"]
        params = collision["params"]
        self.assertGreaterEqual(collision["weight"], -10.0)
        self.assertLessEqual(collision["weight"], -8.0)
        self.assertGreaterEqual(params["touch_penalty"], 0.20)
        self.assertEqual(params["slow_speed"], 0.0)
        self.assertLessEqual(params["impact_speed"], 0.35)
        self.assertGreater(params["impact_penalty"], params["touch_penalty"])
        self.assertIn("wall_clearance", rewards)
        self.assertLess(rewards["wall_clearance"]["weight"], 0.0)

    def test_timeout_and_dense_time_penalties_are_strong(self):
        rewards = self.config["rewards"]
        self.assertIn("timeout", rewards)
        self.assertLessEqual(rewards["timeout"]["weight"], -200.0)
        self.assertLessEqual(rewards["navigation_time"]["weight"], -0.03)

    def test_height_scan_uses_wider_terrain_context(self):
        navigation = self.config["rl_navigation"]
        self.assertGreaterEqual(navigation["terrain_front_cols"], 12)
        self.assertLessEqual(navigation["terrain_row_start"], 2)
        self.assertGreaterEqual(navigation["terrain_row_end"], 14)

        clearance = self.config["rewards"]["feet_clearance"]["params"]
        self.assertGreaterEqual(clearance["near_x_end"], 13)
        self.assertLessEqual(clearance["body_y_start"], 3)
        self.assertGreaterEqual(clearance["body_y_end"], 13)

    def test_navigation_and_score_calibration_use_the_same_reference(self):
        rewards = self.config["rewards"]
        self.assertEqual(
            rewards["forward_heading_velocity"]["params"]["target_speed"], 0.65
        )
        self.assertEqual(
            rewards["goal_velocity_projection"]["params"]["max_speed"], 0.65
        )
        self.assertEqual(rewards["score_guidance"]["params"]["power_scale"], 100.0)
        self.assertEqual(
            rewards["score_guidance"]["params"]["forward_overspeed_tolerance"],
            0.30,
        )
        self.assertGreaterEqual(rewards["energy_score_formula"]["weight"], 3.0)
        self.assertGreaterEqual(rewards["pose_score_formula"]["weight"], 7.0)

    def test_generalization_includes_small_external_disturbances(self):
        self.assertNotIn("sub_terrains_random", self.config["terrain"]["track"])
        domain_rand = self.config["domain_rand"]
        self.assertTrue(domain_rand["enable_domain_rand"])
        self.assertTrue(domain_rand["push_robots"])
        self.assertLessEqual(domain_rand["max_push_vel_xy"], 0.25)


if __name__ == "__main__":
    unittest.main()
