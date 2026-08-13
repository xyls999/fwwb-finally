"""Configuration reachability and reward-hygiene regression tests."""

from pathlib import Path
import sys
import tomllib
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CONF_DIR = ROOT / "agent_ppo" / "conf"

from agent_ppo.conf.conf import (  # noqa: E402
    LBCLocoConfig,
    LocomotionConfig,
    RecoveryLocomotionConfig,
    TrackLBCLocoConfig,
    TrackNavConfig,
)


class ConfigHygieneTest(unittest.TestCase):
    def _load_config(self, name):
        with (CONF_DIR / name).open("rb") as config_file:
            return tomllib.load(config_file)

    def test_stage_tomls_cover_current_training_branches(self):
        required = {
            "train_env_conf_standard_locomotion.toml",
            "train_env_conf_standard_lbc_loco.toml",
            "train_env_conf_track_nav.toml",
            "train_env_conf_track_track_lbc_loco.toml",
            "train_env_conf_standard_recovery.toml",
        }
        actual = {path.name for path in CONF_DIR.glob("*.toml")}
        self.assertTrue(required.issubset(actual))

    def test_current_stage_filenames_are_reachable(self):
        stages = (
            LocomotionConfig,
            LBCLocoConfig,
            TrackNavConfig,
            TrackLBCLocoConfig,
            RecoveryLocomotionConfig,
        )
        for stage in stages:
            expected = f"train_env_conf_{stage.task_type}_{stage.name}.toml"
            self.assertTrue((CONF_DIR / expected).exists(), expected)

    def test_track_reward_process_supports_active_navigation_terms(self):
        source = (
            ROOT / "agent_ppo" / "feature" / "reward_process.py"
        ).read_text(encoding="utf-8")
        required_methods = {
            "command_speed_advantage",
            "pose_score_formula",
            "score_guidance",
            "wall_collision",
            "wall_stall_penalty",
            "goal_velocity_projection",
            "navigation_time",
        }
        for term in required_methods:
            self.assertIn(f"def _reward_{term}", source)

    def test_locomotion_scales_match_current_profile(self):
        expected = {
            "track_lin_vel_xy": 2.5,
            "track_ang_vel_z": 1.5,
            "lin_vel_z": -0.5,
            "ang_vel_xy": -0.30,
            "joint_acc": -7.5e-7,
            "joint_torques": -1.0e-4,
            "dof_pos_limits": -0.3,
            "action_rate": -0.015,
            "action_smoothness": -0.0075,
            "undesired_contacts": -0.3,
            "feet_air_time": 1.0,
        }
        rewards = self._load_config("train_env_conf_standard_locomotion.toml").get(
            "rewards", {}
        )
        for term, weight in expected.items():
            self.assertIn(term, rewards, f"standard locomotion: missing {term}")
            self.assertAlmostEqual(
                rewards[term]["weight"], weight, msg=f"standard locomotion: {term}"
            )

    def test_track_ppo_rollout_matches_current_update_shape(self):
        self.assertEqual(TrackNavConfig.num_learning_epochs, 3)
        self.assertEqual(TrackNavConfig.num_mini_batches, 4)
        self.assertEqual(TrackNavConfig.num_steps_per_env, 48)
        self.assertEqual(TrackNavConfig.num_goal_obs, 3)
        self.assertEqual(TrackNavConfig.ckpt_name, "model.ckpt-nav")

    def test_track_navigation_penalizes_wall_contact_and_rewards_escape(self):
        rewards = self._load_config("train_env_conf_track_nav.toml")["rewards"]
        self.assertLessEqual(rewards["wall_collision"]["weight"], -8.0)
        self.assertGreater(rewards["wall_stall_penalty"]["weight"], -1.0)
        self.assertLessEqual(rewards["persistent_wall_push"]["weight"], -7.0)
        self.assertGreater(rewards["wall_proximity"]["weight"], -1.0)
        self.assertLessEqual(rewards["side_wall_stuck"]["weight"], -5.0)
        self.assertGreaterEqual(rewards["side_wall_escape"]["weight"], 3.0)
        self.assertGreaterEqual(rewards["blocked_turn_recovery"]["weight"], 3.0)
        self.assertGreaterEqual(rewards["deadend_escape"]["weight"], 4.5)

    def test_lbc_reports_dashboard_counters_from_rollout_activity(self):
        source = (
            ROOT / "agent_ppo" / "workflow" / "lbc_workflow.py"
        ).read_text(encoding="utf-8")
        for key in (
            "episode_cnt",
            "env_steps",
            "predict_count",
            "predict_cnt",
            "sample_count",
        ):
            self.assertIn(f'"{key}"', source)
        config = self._load_config("train_env_conf_track_track_lbc_loco.toml")
        self.assertEqual(config["env"]["num_envs"], 64)
        self.assertEqual(config["env"]["episode_length_s"], 60.0)


if __name__ == "__main__":
    unittest.main()
