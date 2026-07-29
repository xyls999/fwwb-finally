"""Regression checks for Track teacher-to-student visual distillation."""

from pathlib import Path
import importlib.util
import sys
import tomllib
import unittest

import torch.nn as nn


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agent_ppo.conf.conf import Config, TrackLBCLocoConfig, TrackNavConfig  # noqa: E402

algorithm_spec = importlib.util.spec_from_file_location(
    "algorithm_lbc_under_test", ROOT / "agent_ppo" / "algorithm" / "algorithm_lbc.py"
)
algorithm_module = importlib.util.module_from_spec(algorithm_spec)
algorithm_spec.loader.exec_module(algorithm_module)
AlgorithmLBC = algorithm_module.AlgorithmLBC


class TrackStudentDistillationConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config_path = (
            ROOT / "agent_ppo" / "conf" / "train_env_conf_track_track_lbc_loco.toml"
        )
        with config_path.open("rb") as config_file:
            cls.config = tomllib.load(config_file)

    def test_selects_track_visual_distillation_stage(self):
        # Teacher PPO retraining is the current first stage; visual
        # distillation remains available explicitly as TrackLBCLocoConfig.
        self.assertIs(Config.CURRENT, TrackNavConfig)
        self.assertEqual(TrackLBCLocoConfig.task_type, "track")
        self.assertEqual(TrackLBCLocoConfig.algorithm, "lbc_loco")
        self.assertEqual(TrackLBCLocoConfig.ckpt_name, "model.ckpt-track-lbc-loco")

    def test_distillation_matches_teacher_command_distribution(self):
        self.assertNotIn("sub_terrains_random", self.config["terrain"]["track"])
        commands = self.config["commands"]
        self.assertEqual(commands["limit"]["lin_vel_x"], [0.0, 0.35])
        self.assertEqual(commands["ranges"]["lin_vel_x"], [0.35, 0.35])

    def test_first_distillation_is_teacher_driven(self):
        distillation = self.config["track_lbc_loco"]
        self.assertFalse(distillation["student_drive"])
        self.assertFalse(distillation["dagger_training"])

    def test_optimizer_updates_only_student_parameters(self):
        student = nn.Linear(4, 2)
        teacher_encoder = nn.Linear(4, 2)
        teacher_actor = nn.Linear(2, 1)
        algorithm = AlgorithmLBC(
            vision_encoder=student,
            teacher_encoder=teacher_encoder,
            teacher_actor=teacher_actor,
            device="cpu",
            proprio_dim=1,
            scan_dim=1,
            latent_dim=2,
            depth_shape=(1, 1, 1),
        )

        optimized = {
            id(parameter)
            for group in algorithm.optimizer.param_groups
            for parameter in group["params"]
        }
        self.assertEqual(optimized, {id(parameter) for parameter in student.parameters()})
        self.assertTrue(all(not p.requires_grad for p in teacher_encoder.parameters()))
        self.assertTrue(all(not p.requires_grad for p in teacher_actor.parameters()))


if __name__ == "__main__":
    unittest.main()
