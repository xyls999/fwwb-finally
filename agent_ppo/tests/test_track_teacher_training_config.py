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

    def test_training_selects_track_teacher_and_its_checkpoint(self):
        self.assertIs(Config.CURRENT, TrackNavConfig)
        self.assertEqual(Config.CURRENT.task_type, "track")
        self.assertEqual(Config.CURRENT.algorithm, "ppo")
        self.assertEqual(Config.CURRENT.ckpt_name, "model.ckpt-track-nav")

    def test_commands_cover_uwb_speed_with_small_generalization_margin(self):
        commands = self.config["commands"]
        self.assertEqual(commands["limit"]["lin_vel_x"], [0.0, 0.35])
        self.assertEqual(commands["ranges"]["lin_vel_x"], [0.0, 0.35])

        phase_commands = self.config["rl_navigation"]
        for phase in ("pre_maze", "slope", "stairs", "maze"):
            low, high = phase_commands[f"{phase}_lin_vel_x"]
            self.assertLessEqual(low, 0.10)
            self.assertEqual(high, 0.35)

    def test_speed_rewards_are_secondary_to_posture_stability(self):
        rewards = self.config["rewards"]
        speed_weight = rewards["track_lin_vel_xy"]["weight"]
        overspeed_weight = rewards["command_speed_advantage"]["weight"]
        posture_weight = rewards["pose_score_formula"]["weight"]

        self.assertLessEqual(speed_weight, 0.60)
        self.assertLessEqual(overspeed_weight, 0.30)
        self.assertGreaterEqual(posture_weight, 6.0)
        self.assertGreaterEqual(abs(rewards["posture_stability"]["weight"]), 0.8)

    def test_generalization_includes_small_external_disturbances(self):
        domain_rand = self.config["domain_rand"]
        self.assertTrue(domain_rand["enable_domain_rand"])
        self.assertTrue(domain_rand["push_robots"])
        self.assertLessEqual(domain_rand["max_push_vel_xy"], 0.25)


if __name__ == "__main__":
    unittest.main()
