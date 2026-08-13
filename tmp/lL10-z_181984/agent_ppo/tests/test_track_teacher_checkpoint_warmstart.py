"""Compatibility tests for warming the Track PPO teacher from a 77-D side checkpoint."""

import importlib.util
from pathlib import Path
import sys
import unittest

import torch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

compat_spec = importlib.util.spec_from_file_location(
    "checkpoint_compat_under_test",
    ROOT / "agent_ppo" / "feature" / "checkpoint_compat.py",
)
compat_module = importlib.util.module_from_spec(compat_spec)
compat_spec.loader.exec_module(compat_module)
build_track_teacher_warmstart = compat_module.build_track_teacher_warmstart


class TrackTeacherCheckpointWarmstartTest(unittest.TestCase):
    def test_legacy_actor_is_expanded_and_missing_critic_stays_initialized(self):
        current = {
            "encoder.0.weight": torch.full((2, 2), 9.0),
            "actor.0.weight": torch.full((3, 5), 9.0),
            "actor.0.bias": torch.full((3,), 9.0),
            "critic.0.weight": torch.full((4, 7), 9.0),
            "std": torch.full((2,), 0.8),
        }
        legacy = {
            "encoder.0.weight": torch.ones(2, 2),
            "actor.0.weight": torch.arange(9, dtype=torch.float32).reshape(3, 3),
            "actor.0.bias": torch.ones(3),
        }

        merged, report = build_track_teacher_warmstart(legacy, current)

        self.assertTrue(torch.equal(merged["actor.0.weight"][:, :3], legacy["actor.0.weight"]))
        self.assertTrue(torch.equal(merged["actor.0.weight"][:, 3:], torch.zeros(3, 2)))
        self.assertTrue(torch.equal(merged["critic.0.weight"], current["critic.0.weight"]))
        self.assertTrue(torch.equal(merged["std"], current["std"]))
        self.assertIn("actor.0.weight", report["expanded"])
        self.assertIn("critic.0.weight", report["initialized"])

    def test_unexpected_non_actor_shape_mismatch_is_rejected(self):
        current = {"encoder.0.weight": torch.zeros(2, 2)}
        legacy = {"encoder.0.weight": torch.zeros(2, 1)}
        with self.assertRaisesRegex(ValueError, "Unsupported Track teacher shape mismatch"):
            build_track_teacher_warmstart(legacy, current)

    def test_checkpoint_without_encoder_or_actor_is_rejected(self):
        current = {"actor.0.weight": torch.zeros(2, 3)}
        with self.assertRaisesRegex(ValueError, "encoder.* and actor.*"):
            build_track_teacher_warmstart({"critic.0.weight": torch.zeros(1, 1)}, current)


if __name__ == "__main__":
    unittest.main()