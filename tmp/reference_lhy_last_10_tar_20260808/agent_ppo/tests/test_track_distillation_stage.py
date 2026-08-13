"""Focused checks for the task-236600 Track-LBC distillation stage."""

import json
from pathlib import Path
import sys
import tempfile
import tomllib
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agent_ppo.conf.conf import Config, TrackNavConfig
from agent_ppo.feature.model_package_metadata import resolve_teacher_checkpoint_id


class TrackDistillationStageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config_path = (
            ROOT / "agent_ppo" / "conf" / "train_env_conf_track_track_lbc_loco.toml"
        )
        with cls.config_path.open("rb") as config_file:
            cls.config = tomllib.load(config_file)

    def test_pending_stage_uses_validated_teacher_package(self):
        self.assertIs(Config.CURRENT, TrackNavConfig)
        distillation = self.config["track_lbc_loco"]
        self.assertEqual(distillation["expected_teacher_task_id"], 236600)
        self.assertEqual(distillation["initialization_mode"], "fresh_teacher")
        self.assertFalse(distillation["require_student_checkpoint"])

    def test_teacher_speed_and_unknown_terrain_support_are_preserved(self):
        self.assertEqual(
            self.config["commands"]["ranges"]["lin_vel_x"], [0.12, 0.55]
        )
        level_mix = self.config["terrain"]["level_mix"]
        self.assertEqual(level_mix["levels"], list(range(10)))
        self.assertTrue(all(weight == 0.10 for weight in level_mix["weights"]))
        self.assertAlmostEqual(sum(level_mix["weights"]), 1.0)
        self.assertEqual(
            self.config["lbc_real_sensor_augmentation"]["uwb_command"][
                "maze_max_vx"
            ],
            0.22,
        )

    def test_distillation_and_sensor_curricula_finish_during_the_run(self):
        distillation = self.config["track_lbc_loco"]
        sensor = self.config["lbc_real_sensor_augmentation"]
        self.assertEqual(
            distillation["lr_schedule_iterations"],
            distillation["max_iterations"],
        )
        self.assertLessEqual(
            sensor["clean_iterations"] + sensor["ramp_iterations"],
            distillation["max_iterations"],
        )
        self.assertGreater(sensor["depth"]["gaussian_noise_scale"], 0.0)
        self.assertGreater(sensor["depth"]["block_occlusion_prob"], 0.0)

    def test_selected_package_metadata_resolves_real_checkpoint_id(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            metadata_path = Path(temp_dir) / "kaiwu.json"
            metadata_path.write_text(
                json.dumps({"task_id": "236600", "train_step": 840}),
                encoding="utf-8",
            )
            self.assertEqual(
                resolve_teacher_checkpoint_id(temp_dir, 193386, 236600), "840"
            )
            metadata_path.write_text(
                json.dumps({"task_id": "236265", "train_step": 193386}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Wrong teacher model package"):
                resolve_teacher_checkpoint_id(temp_dir, 193386, 236600)

    def test_uwb_dropout_uses_cached_goal_and_curriculum_is_wired(self):
        augmentation_source = (
            ROOT / "agent_ppo" / "feature" / "lbc_sensor_augmentation.py"
        ).read_text(encoding="utf-8")
        workflow_source = (
            ROOT / "agent_ppo" / "workflow" / "lbc_workflow.py"
        ).read_text(encoding="utf-8")
        self.assertIn("UwbPacketProcess", augmentation_source)
        self.assertIn("self.uwb_packet_process.apply(goal)", augmentation_source)
        self.assertIn("sensor_augmenter.set_iteration(global_iteration)", workflow_source)
        self.assertIn("lbc_sensor_augmentation_strength", workflow_source)


if __name__ == "__main__":
    unittest.main()
