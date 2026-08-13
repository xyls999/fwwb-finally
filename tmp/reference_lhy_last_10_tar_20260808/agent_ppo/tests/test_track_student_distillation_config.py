"""Regression checks for Track teacher-to-student visual distillation."""

import importlib.util
import sys
import tomllib
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from agent_ppo.conf import conf as conf_module  # noqa: E402
from agent_ppo.conf.conf import TrackLBCLocoConfig, TrackNavConfig  # noqa: E402

algorithm_spec = importlib.util.spec_from_file_location(
    "algorithm_lbc_under_test", ROOT / "agent_ppo" / "algorithm" / "algorithm_lbc.py"
)
algorithm_module = importlib.util.module_from_spec(algorithm_spec)
algorithm_spec.loader.exec_module(algorithm_module)
AlgorithmLBC = algorithm_module.AlgorithmLBC


class TinyVisionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(2, 2)

    def forward(self, depth_image, proprio, masks=None):
        depth = depth_image.reshape(depth_image.shape[0], -1)
        return self.proj(torch.cat((depth, proprio), dim=-1))

    def forward_sequence(self, depth_images, proprio, dones=None, hidden_state=None):
        batch, steps = depth_images.shape[:2]
        latent = self.forward(
            depth_images.reshape(batch * steps, *depth_images.shape[2:]),
            proprio.reshape(batch * steps, -1),
        ).reshape(batch, steps, -1)
        return latent, None

    def reset_hidden_state(self, batch_size=None, device=None):
        return None


class TrackStudentDistillationConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config_path = (
            ROOT / "agent_ppo" / "conf" / "train_env_conf_track_track_lbc_loco.toml"
        )
        with config_path.open("rb") as config_file:
            cls.config = tomllib.load(config_file)

    def test_track_visual_distillation_stage_contract(self):
        self.assertEqual(TrackLBCLocoConfig.task_type, "track")
        self.assertEqual(TrackLBCLocoConfig.algorithm, "lbc_loco")
        self.assertEqual(TrackLBCLocoConfig.ckpt_name, "model.ckpt-track-lbc-loco")
        self.assertEqual(TrackLBCLocoConfig.teacher_ckpt_name, "model.ckpt-nav")
        self.assertEqual(TrackLBCLocoConfig.num_goal_obs, 3)

    def test_track_lbc_deploy_layout_removes_privileged_height_scan(self):
        train_dim = 45 + 256 + 3 + 180 * 320
        original_scale = list(range(train_dim))
        original_clip = [[-1.0, 1.0] for _ in range(train_dim)]
        deploy_cfg = {
            "observations": {
                "custom_obs": {
                    "scale": original_scale.copy(),
                    "clip": original_clip.copy(),
                    "history_length": 1,
                }
            }
        }

        adapted = conf_module.adapt_deploy_cfg_for_stage(
            deploy_cfg, TrackLBCLocoConfig
        )
        custom_obs = adapted["observations"]["custom_obs"]

        self.assertEqual(len(custom_obs["scale"]), 45 + 3 + 180 * 320)
        self.assertEqual(custom_obs["scale"][:45], original_scale[:45])
        self.assertEqual(custom_obs["scale"][45], original_scale[45 + 256])
        self.assertEqual(custom_obs["scale"][48], original_scale[45 + 256 + 3])
        self.assertEqual(len(custom_obs["clip"]), 45 + 3 + 180 * 320)

        untouched = {
            "observations": {"custom_obs": {"scale": original_scale.copy()}}
        }
        self.assertIs(
            conf_module.adapt_deploy_cfg_for_stage(untouched, TrackNavConfig),
            untouched,
        )
        self.assertEqual(len(untouched["observations"]["custom_obs"]["scale"]), train_dim)

    def test_distillation_matches_teacher_command_distribution(self):
        self.assertNotIn("sub_terrains_random", self.config["terrain"]["track"])
        commands = self.config["commands"]
        self.assertEqual(commands["limit"]["lin_vel_x"], [0.0, 0.55])
        self.assertEqual(commands["ranges"]["lin_vel_x"], [0.12, 0.55])
        self.assertEqual(commands["ranges"]["ang_vel_yaw"], [-0.40, 0.40])
        self.assertEqual(commands["resampling_time"], [2.5, 4.0])
        self.assertFalse(self.config["navigation"]["enabled"])

    def test_uwb_speed_and_camera_match_final_distillation_contract(self):
        uwb_command = self.config["lbc_real_sensor_augmentation"]["uwb_command"]
        self.assertEqual(uwb_command["max_vx"], 0.55)
        self.assertEqual(uwb_command["maze_max_vx"], 0.22)

        camera = self.config["camera"]["depth_camera"]
        self.assertEqual(conf_module._LBC_EVAL_DEPTH_CAMERA, camera)
    def test_distillation_matches_teacher_terrain_distribution(self):
        self.assertEqual(
            self.config["terrain"]["level_mix"]["weights"],
            [0.10] * 10,
        )

    def test_distillation_curricula_reach_target_during_training(self):
        distillation = self.config["track_lbc_loco"]
        self.assertFalse(distillation["student_drive"])
        self.assertTrue(distillation["dagger_training"])
        self.assertEqual(distillation["initialization_mode"], "fresh_teacher")
        self.assertEqual(distillation["expected_teacher_task_id"], 236600)
        self.assertEqual(distillation["dagger_warmup_iterations"], 50)
        self.assertEqual(distillation["dagger_start_ratio"], 0.05)
        self.assertEqual(distillation["dagger_end_ratio"], 1.0)
        self.assertTrue(distillation["sequence_training"])
        self.assertEqual(distillation["sequence_replay_envs"], 8)
        self.assertEqual(distillation["tbptt_steps"], 32)
        self.assertEqual(distillation["sequence_epochs"], 1)
        self.assertGreater(distillation["action_consistency_weight"], 0.0)
        self.assertGreater(distillation["command_dropout_prob"], 0.0)
        self.assertGreater(distillation["last_action_dropout_prob"], 0.0)
        sensor = self.config["lbc_real_sensor_augmentation"]
        self.assertEqual(distillation["max_iterations"], 1500)
        self.assertEqual(sensor["clean_iterations"], 50)
        self.assertEqual(sensor["ramp_iterations"], 400)
        self.assertEqual(distillation["dagger_ramp_iterations"], 400)
        self.assertEqual(sensor["uwb"]["update_interval_steps"], [4, 12])
        self.assertTrue(sensor["uwb"]["position_filter_enabled"])
        self.assertGreater(sensor["depth"]["force_near_burst_start_prob"], 0.0)

    def test_camera_is_raised_with_world_frame_pose(self):
        camera = self.config["camera"]["depth_camera"]
        self.assertEqual(camera["offset_pos"], [0.486886, 0.024533, 0.079897])
        self.assertEqual(camera["convention"], "world")
        self.assertEqual(
            camera["offset_rot"],
            [0.995199, -0.001619, 0.097217, 0.011225],
        )

    def test_teacher_package_contract_is_honored_by_checkpoint_loader(self):
        source = (ROOT / "agent_ppo" / "agent.py").read_text(encoding="utf-8")
        self.assertIn("resolve_teacher_checkpoint_id", source)
        self.assertIn("lbc_expected_teacher_task_id", source)
        self.assertIn("load_teacher_from_locomotion_ckpt(teacher_path)", source)

    def test_embedded_teacher_can_start_a_fresh_student(self):
        source = AlgorithmLBC(
            vision_encoder=TinyVisionEncoder(),
            teacher_encoder=nn.Linear(1, 2),
            teacher_actor=nn.Linear(6, 1),
            device="cpu",
            proprio_dim=1,
            scan_dim=1,
            num_goal_obs=3,
            latent_dim=2,
            depth_shape=(1, 1, 1),
        )
        path = Path("tmp_embedded_teacher_test.pkl")
        try:
            source.save(str(path))
            target = AlgorithmLBC(
                vision_encoder=TinyVisionEncoder(),
                teacher_encoder=nn.Linear(1, 2),
                teacher_actor=nn.Linear(6, 1),
                device="cpu",
                proprio_dim=1,
                scan_dim=1,
                num_goal_obs=3,
                latent_dim=2,
                depth_shape=(1, 1, 1),
            )
            student_before = {
                key: value.detach().clone()
                for key, value in target.vision_encoder.state_dict().items()
            }
            target.load_teacher_from_lbc_ckpt(str(path))
            for key, value in target.vision_encoder.state_dict().items():
                self.assertTrue(torch.equal(value, student_before[key]))
            for key, value in target.teacher_actor.state_dict().items():
                self.assertTrue(
                    torch.equal(value, source.teacher_actor.state_dict()[key])
                )
        finally:
            if path.exists():
                path.unlink()

    def test_uwb_command_simulation_matches_deployment_limits(self):
        command = self.config["lbc_real_sensor_augmentation"]["uwb_command"]
        self.assertTrue(command["enabled"])
        self.assertEqual(command["max_vx"], 0.55)
        self.assertEqual(command["maze_max_vx"], 0.22)
        self.assertEqual(command["max_wz"], 0.40)
        self.assertEqual(command["yaw_ema_alpha"], 0.22)
        self.assertEqual(command["min_heading_scale"], 0.15)

    def test_teacher_scan_mask_matches_track_training_contract(self):
        mask_spec = importlib.util.spec_from_file_location(
            "nav_observation_utils_under_test",
            ROOT / "agent_ppo" / "feature" / "nav_observation_utils.py",
        )
        mask_module = importlib.util.module_from_spec(mask_spec)
        mask_spec.loader.exec_module(mask_module)
        obs = torch.ones(1, 301)
        masked = mask_module.zero_track_teacher_height_scan(obs, 45)
        scan = masked[:, 45:301].reshape(1, 16, 16)
        self.assertTrue(torch.equal(scan[:, :, :5], torch.zeros(1, 16, 5)))
        self.assertTrue(torch.equal(scan[:, :4, :], torch.zeros(1, 4, 16)))
        self.assertTrue(torch.equal(scan[:, -4:, :], torch.zeros(1, 4, 16)))
        self.assertEqual(scan[0, 4, 5].item(), 1.0)

    def test_sampling_does_not_overweight_l8_l9(self):
        weights = self.config["terrain"]["level_mix"]["weights"]
        self.assertAlmostEqual(sum(weights), 1.0, places=6)
        self.assertTrue(all(weight > 0.0 for weight in weights))
        self.assertLessEqual(sum(weights[-2:]), 0.40)

    def test_sensor_augmentation_is_wired_into_existing_workflow(self):
        workflow_path = ROOT / "agent_ppo" / "workflow" / "lbc_workflow.py"
        workflow_source = workflow_path.read_text(encoding="utf-8")
        self.assertIn("agent_ppo.feature.lbc_sensor_augmentation", workflow_source)
        self.assertIn("LBCSensorAugmenter", workflow_source)
        self.assertTrue(
            (ROOT / "agent_ppo" / "feature" / "lbc_sensor_augmentation.py").exists()
        )

    def test_sensor_augmentation_has_clean_and_ramp_stages(self):
        from agent_ppo.feature.lbc_sensor_augmentation import LBCSensorAugmenter

        stage = SimpleNamespace(
            proprio_dim=1,
            scan_dim=1,
            num_goal_obs=3,
            depth_height=1,
            depth_width=1,
            depth_channels=1,
        )
        augmenter = LBCSensorAugmenter(
            {
                "enabled": True,
                "clean_iterations": 2,
                "ramp_iterations": 4,
            },
            stage,
            num_envs=1,
            device="cpu",
        )
        expected = ((0, 0.0), (2, 0.0), (4, 0.5), (6, 1.0))
        for iteration, strength in expected:
            augmenter.set_iteration(iteration)
            self.assertAlmostEqual(augmenter.strength, strength)

    def test_lbc_depth_starts_clean_before_workflow_augmentation(self):
        source = (
            ROOT / "agent_ppo" / "feature" / "lbc_observation_process.py"
        ).read_text(encoding="utf-8")
        self.assertIn('Config.CURRENT, "task_type", "standard"', source)
        self.assertIn(
            "apply_training_augmentation=apply_training_augmentation", source
        )

    def test_full_sensor_curriculum_can_generate_depth_failure_bursts(self):
        from agent_ppo.feature.lbc_sensor_augmentation import LBCSensorAugmenter

        stage = SimpleNamespace(
            proprio_dim=1,
            scan_dim=1,
            num_goal_obs=3,
            depth_height=1,
            depth_width=1,
            depth_channels=1,
        )
        augmenter = LBCSensorAugmenter(
            {
                "enabled": True,
                "clean_iterations": 0,
                "ramp_iterations": 1,
                "depth": {
                    "pixel_dropout_prob": 0.0,
                    "gaussian_noise_scale": 0.0,
                    "block_occlusion_prob": 0.0,
                    "stale_burst_start_prob": 0.0,
                    "zero_burst_start_prob": 1.0,
                    "zero_burst_steps": [1, 1],
                },
                "uwb": {
                    "bearing_noise_std_rad": 0.0,
                    "distance_noise_std_m": 0.0,
                    "stale_burst_start_prob": 0.0,
                    "jump_burst_start_prob": 0.0,
                    "dropout_burst_start_prob": 0.0,
                    "update_interval_steps": [1, 1],
                },
            },
            stage,
            num_envs=1,
            device="cpu",
        )
        obs = torch.tensor(
            [[1.0, 2.0, 0.1, 0.2, (5.0**0.5) / 20.0, 0.9]]
        )
        augmenter.set_iteration(0)
        clean, _ = augmenter.apply(obs)
        self.assertTrue(torch.allclose(clean, obs, atol=1.0e-7))
        augmenter.set_iteration(1)
        corrupted, metrics = augmenter.apply(obs)
        self.assertEqual(corrupted[0, -1].item(), 0.0)
        self.assertEqual(metrics["depth_zero_ratio"], 1.0)

    def test_real_all_near_depth_fallback_is_modeled_separately(self):
        from agent_ppo.feature.lbc_sensor_augmentation import LBCSensorAugmenter

        stage = SimpleNamespace(
            proprio_dim=1,
            scan_dim=1,
            num_goal_obs=3,
            depth_height=1,
            depth_width=1,
            depth_channels=1,
        )
        augmenter = LBCSensorAugmenter(
            {
                "enabled": True,
                "clean_iterations": 0,
                "ramp_iterations": 1,
                "depth": {
                    "pixel_dropout_prob": 0.0,
                    "gaussian_noise_scale": 0.0,
                    "block_occlusion_prob": 0.0,
                    "stale_burst_start_prob": 0.0,
                    "zero_burst_start_prob": 0.0,
                    "force_near_burst_start_prob": 1.0,
                    "force_near_burst_steps": [1, 1],
                    "force_near_depth_m": 0.10,
                },
                "uwb": {
                    "update_interval_steps": [1, 1],
                    "tail_interval_probability": 0.0,
                    "extreme_interval_probability": 0.0,
                    "position_filter_enabled": False,
                    "stale_burst_start_prob": 0.0,
                    "jump_burst_start_prob": 0.0,
                    "dropout_burst_start_prob": 0.0,
                },
            },
            stage,
            num_envs=1,
            device="cpu",
        )
        augmenter.set_iteration(1)
        obs = torch.tensor(
            [[1.0, 2.0, 0.1, 0.2, (5.0**0.5) / 20.0, 0.9]]
        )
        corrupted, metrics = augmenter.apply(obs)

        self.assertAlmostEqual(corrupted[0, -1].item(), 0.02, places=6)
        self.assertEqual(metrics["depth_force_near_ratio"], 1.0)

    def test_uwb_command_contract_is_active_from_clean_stage(self):
        from agent_ppo.feature.lbc_sensor_augmentation import LBCSensorAugmenter

        stage = SimpleNamespace(
            proprio_dim=45,
            scan_dim=1,
            num_goal_obs=3,
            depth_height=1,
            depth_width=1,
            depth_channels=1,
        )
        augmenter = LBCSensorAugmenter(
            {
                "enabled": True,
                "clean_iterations": 0,
                "ramp_iterations": 1,
                "depth": {
                    "pixel_dropout_prob": 0.0,
                    "gaussian_noise_scale": 0.0,
                    "block_occlusion_prob": 0.0,
                    "stale_burst_start_prob": 0.0,
                    "zero_burst_start_prob": 0.0,
                },
                "uwb": {
                    "bearing_noise_std_rad": 0.0,
                    "distance_noise_std_m": 0.0,
                    "stale_burst_start_prob": 0.0,
                    "jump_burst_start_prob": 0.0,
                    "dropout_burst_start_prob": 0.0,
                    "update_interval_steps": [1, 1],
                },
                "uwb_command": {
                    "enabled": True,
                    "max_vx": 0.55,
                    "max_wz": 0.40,
                    "yaw_kp": 0.80,
                    "yaw_ema_alpha": 0.22,
                    "heading_slow_angle_rad": 0.90,
                    "min_heading_scale": 0.15,
                    "maze_goal_distance_m": 20.0,
                    "maze_max_vx": 0.24,
                },
            },
            stage,
            num_envs=1,
            device="cpu",
        )
        obs = torch.zeros(1, 50)
        obs[:, 6] = 0.55
        obs[:, 47] = 0.10  # goal y=1m, bearing=90 degrees
        obs[:, 48] = 0.50  # goal distance=10m
        augmenter.set_iteration(0)
        clean, _ = augmenter.apply(obs)
        self.assertGreater(clean[0, 6].item(), 0.0)
        self.assertLessEqual(clean[0, 6].item(), 0.24)
        self.assertGreater(clean[0, 8].item(), 0.0)
        augmenter.set_iteration(1)
        command_obs = clean
        for _ in range(100):
            command_obs, _ = augmenter.apply(obs)
        self.assertGreater(command_obs[0, 6].item(), 0.0)
        self.assertLessEqual(command_obs[0, 6].item(), 0.24)
        self.assertAlmostEqual(command_obs[0, 8].item(), 0.40, places=4)

    def test_dagger_drive_choice_persists_for_configured_block(self):
        from agent_ppo.workflow import lbc_workflow

        scheduler = lbc_workflow._PersistentDriveScheduler(
            num_envs=1,
            device="cpu",
            min_block_steps=3,
            max_block_steps=3,
        )
        self.assertTrue(scheduler.sample(1.0).item())
        self.assertTrue(scheduler.sample(0.0).item())
        self.assertTrue(scheduler.sample(0.0).item())
        self.assertFalse(scheduler.sample(0.0).item())

    def test_dagger_step_keeps_the_platform_env_protocol(self):
        from agent_ppo.workflow import lbc_workflow

        algorithm = AlgorithmLBC(
            vision_encoder=TinyVisionEncoder(),
            teacher_encoder=nn.Linear(1, 2),
            teacher_actor=nn.Linear(6, 1),
            device="cpu",
            proprio_dim=1,
            scan_dim=1,
            num_goal_obs=3,
            latent_dim=2,
            depth_shape=(1, 1, 1),
        )
        obs = torch.randn(2, 6)

        class FakeEnv:
            def __init__(self, next_obs):
                self.next_obs = next_obs
                self.actions = None

            def step(self, actions):
                self.actions = actions
                zeros = torch.zeros(actions.shape[0])
                dones = torch.zeros(actions.shape[0], dtype=torch.bool)
                return 1, self.next_obs, zeros, dones, dones, ({}, None)

        env = FakeEnv(obs.clone())
        agent = SimpleNamespace(
            device=torch.device("cpu"),
            learn=lambda list_sample_data=None: None,
        )
        next_obs, metrics, dones, rollout = lbc_workflow._lbc_step(
            env,
            agent,
            algorithm,
            obs,
            dagger_training=True,
            student_drive_ratio=1.0,
        )
        self.assertEqual(env.actions.shape, (2, 1))
        self.assertTrue(torch.equal(next_obs, obs))
        self.assertEqual(metrics["student_drive_ratio"], 1.0)
        self.assertEqual(algorithm.total_steps, 1)
        self.assertFalse(dones.any())
        self.assertIn("rewards", rollout)

    def test_teacher_observation_shares_student_command_but_keeps_clean_scan(self):
        from agent_ppo.workflow import lbc_workflow

        clean = torch.tensor([[1.0, 10.0, 20.0, 30.0, 40.0]])
        student = torch.tensor([[2.0, 11.0, 21.0, 31.0, 41.0]])
        teacher = lbc_workflow._teacher_observation(clean, student, 1, 2)
        self.assertTrue(torch.equal(teacher, torch.tensor([[2.0, 10.0, 20.0, 31.0, 41.0]])))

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

    def test_algorithm_splits_track_lbc_goal_layout(self):
        algorithm = AlgorithmLBC(
            vision_encoder=TinyVisionEncoder(),
            teacher_encoder=nn.Linear(1, 2),
            teacher_actor=nn.Linear(6, 1),
            device="cpu",
            proprio_dim=1,
            scan_dim=1,
            num_goal_obs=3,
            latent_dim=2,
            depth_shape=(1, 1, 1),
            action_consistency_weight=0.5,
            latent_cosine_weight=0.1,
        )
        obs = torch.randn(4, 6)

        split = algorithm._split_obs(obs)
        self.assertEqual(split["proprio"].shape, (4, 1))
        self.assertEqual(split["height_scan"].shape, (4, 1))
        self.assertEqual(split["goal"].shape, (4, 3))
        self.assertEqual(split["depth_image"].shape, (4, 1, 1, 1))

        metrics = algorithm.update(obs)
        self.assertIn("action_consistency_loss", metrics)
        self.assertIn("action_mse_loss", metrics)
        self.assertIn("temporal_loss", metrics)
        self.assertIn("cosine_loss", metrics)

    def test_algorithm_supports_deploy_layout_without_height_scan(self):
        algorithm = AlgorithmLBC(
            vision_encoder=TinyVisionEncoder(),
            teacher_encoder=nn.Linear(1, 2),
            teacher_actor=nn.Linear(6, 1),
            device="cpu",
            proprio_dim=1,
            scan_dim=1,
            num_goal_obs=3,
            latent_dim=2,
            depth_shape=(1, 1, 1),
        )
        deploy_obs = torch.randn(4, 5)

        split = algorithm._split_obs(deploy_obs)
        self.assertIsNone(split["height_scan"])
        self.assertEqual(split["goal"].shape, (4, 3))
        actions = algorithm.act_student(deploy_obs)
        self.assertEqual(actions.shape, (4, 1))
        with self.assertRaises(ValueError):
            algorithm.compute_latent_loss(deploy_obs)

    def test_sequence_distillation_replays_lstm_frames_without_interface_change(self):
        algorithm = AlgorithmLBC(
            vision_encoder=TinyVisionEncoder(),
            teacher_encoder=nn.Linear(1, 2),
            teacher_actor=nn.Linear(6, 1),
            device="cpu",
            proprio_dim=1,
            scan_dim=1,
            num_goal_obs=3,
            latent_dim=2,
            depth_shape=(1, 1, 1),
            action_consistency_weight=0.5,
            temporal_consistency_weight=0.1,
        )
        student_obs = torch.randn(2, 4, 6)
        teacher_obs = student_obs.clone()
        teacher_obs[:, :, 1] += 0.25
        dones = torch.zeros(2, 4, dtype=torch.bool)
        dones[0, 1] = True

        metrics, hidden = algorithm.update_sequence(
            student_obs,
            dones,
            teacher_obs_sequence=teacher_obs,
        )
        self.assertIsNone(hidden)
        self.assertIn("temporal_consistency_loss", metrics)
        self.assertIn("action_consistency_loss", metrics)
        self.assertEqual(algorithm.total_steps, 1)

    def test_hard_sample_weight_upweights_large_teacher_actions(self):
        common = dict(
            vision_encoder=TinyVisionEncoder(),
            teacher_encoder=nn.Linear(1, 2),
            teacher_actor=nn.Linear(6, 1),
            device="cpu",
            proprio_dim=1,
            scan_dim=1,
            num_goal_obs=3,
            latent_dim=2,
            depth_shape=(1, 1, 1),
        )
        unweighted_algorithm = AlgorithmLBC(**common, hard_sample_weight=0.0)
        weighted_algorithm = AlgorithmLBC(**common, hard_sample_weight=2.0)
        student_actions = torch.tensor([[0.0], [0.1]])
        teacher_actions = torch.tensor([[2.0], [0.0]])
        weighted = weighted_algorithm._weighted_action_mse(
            student_actions, teacher_actions
        )
        unweighted = unweighted_algorithm._weighted_action_mse(
            student_actions, teacher_actions
        )
        self.assertGreater(weighted.item(), unweighted.item())

    def test_student_shortcut_inputs_can_be_masked_without_changing_interface(self):
        algorithm = AlgorithmLBC(
            vision_encoder=nn.Linear(45, 2),
            teacher_encoder=nn.Linear(1, 2),
            teacher_actor=nn.Linear(50, 1),
            device="cpu",
            proprio_dim=45,
            scan_dim=1,
            num_goal_obs=3,
            latent_dim=2,
            depth_shape=(1, 1, 1),
        )
        algorithm.configure_student_input_dropout(
            command_probability=1.0,
            last_action_probability=1.0,
        )
        proprio = torch.ones(4, 45)
        masked = algorithm._student_encoder_proprio(proprio)
        self.assertTrue(torch.equal(masked[:, :6], proprio[:, :6]))
        self.assertTrue(torch.equal(masked[:, 9:33], proprio[:, 9:33]))
        self.assertTrue(torch.equal(masked[:, 6:9], torch.zeros(4, 3)))
        self.assertTrue(torch.equal(masked[:, 33:45], torch.zeros(4, 12)))
        algorithm.set_student_input_dropout_scale(0.0)
        self.assertTrue(torch.equal(algorithm._student_encoder_proprio(proprio), proprio))

    def test_checkpoint_goal_dim_is_validated(self):
        algorithm = AlgorithmLBC(
            vision_encoder=TinyVisionEncoder(),
            teacher_encoder=nn.Linear(1, 2),
            teacher_actor=nn.Linear(6, 1),
            device="cpu",
            proprio_dim=1,
            scan_dim=1,
            num_goal_obs=3,
            latent_dim=2,
            depth_shape=(1, 1, 1),
        )
        path = Path("tmp_lbc_goal_dim_test.pkl")
        try:
            algorithm.save(str(path))

            same = AlgorithmLBC(
                vision_encoder=TinyVisionEncoder(),
                teacher_encoder=nn.Linear(1, 2),
                teacher_actor=nn.Linear(6, 1),
                device="cpu",
                proprio_dim=1,
                scan_dim=1,
                num_goal_obs=3,
                latent_dim=2,
                depth_shape=(1, 1, 1),
            )
            same.load(str(path), expected_format="lbc_loco")

            mismatch = AlgorithmLBC(
                vision_encoder=TinyVisionEncoder(),
                teacher_encoder=nn.Linear(1, 2),
                teacher_actor=nn.Linear(3, 1),
                device="cpu",
                proprio_dim=1,
                scan_dim=1,
                num_goal_obs=0,
                latent_dim=2,
                depth_shape=(1, 1, 1),
            )
            with self.assertRaises(ValueError):
                mismatch.load(str(path), expected_format="lbc_loco")
        finally:
            if path.exists():
                path.unlink()


if __name__ == "__main__":
    unittest.main()
