"""Unit tests for the fail-closed Track velocity curriculum."""

import ast
import copy
import importlib.util
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from types import ModuleType
import tomllib
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]


def _load_velocity_curriculum_for_test():
    """Load feature files without importing the platform-only feature package."""

    package_name = "agent_ppo.feature"
    bridge_name = f"{package_name}.isaac_env_bridge"
    saved = {
        name: sys.modules.get(name)
        for name in (package_name, bridge_name)
    }
    feature_package = ModuleType(package_name)
    feature_package.__path__ = []
    sys.modules[package_name] = feature_package
    try:
        bridge_spec = importlib.util.spec_from_file_location(
            bridge_name,
            ROOT / "agent_ppo" / "feature" / "isaac_env_bridge.py",
        )
        bridge_module = importlib.util.module_from_spec(bridge_spec)
        sys.modules[bridge_name] = bridge_module
        bridge_spec.loader.exec_module(bridge_module)

        curriculum_spec = importlib.util.spec_from_file_location(
            "velocity_curriculum_under_test",
            ROOT / "agent_ppo" / "feature" / "velocity_curriculum.py",
        )
        curriculum_module = importlib.util.module_from_spec(curriculum_spec)
        curriculum_spec.loader.exec_module(curriculum_module)
        return curriculum_module
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


_CURRICULUM_MODULE = _load_velocity_curriculum_for_test()
VelocityCurriculum = _CURRICULUM_MODULE.VelocityCurriculum
build_velocity_curriculum_monitor_data = (
    _CURRICULUM_MODULE.build_velocity_curriculum_monitor_data
)
initialize_velocity_curriculum_for_workflow = (
    _CURRICULUM_MODULE.initialize_velocity_curriculum_for_workflow
)
sample_rollout_velocity_stats = _CURRICULUM_MODULE.sample_rollout_velocity_stats


class _Logger:
    def __init__(self):
        self.messages = []

    def info(self, message):
        self.messages.append(("info", message))

    def warning(self, message):
        self.messages.append(("warning", message))

    def error(self, message):
        self.messages.append(("error", message))


class _FakeCommandManager:
    def __init__(self, num_envs=10):
        self.num_envs = num_envs
        self.reset_calls = 0
        self.compute_calls = 0
        self._stop_count = 0
        self.term = SimpleNamespace(
            cfg=SimpleNamespace(
                ranges=SimpleNamespace(
                    lin_vel_x=(0.0, 0.0),
                    lin_vel_y=(0.0, 0.0),
                    ang_vel_z=(0.0, 0.0),
                ),
                rel_standing_envs=0.0,
            )
        )
        self.command = torch.zeros(num_envs, 3)

    def get_term(self, name):
        if name != "base_velocity":
            raise KeyError(name)
        return self.term

    def get_command(self, name):
        if name != "base_velocity":
            raise KeyError(name)
        return self.command

    def reset(self):
        self.reset_calls += 1
        cfg = self.term.cfg
        ranges = cfg.ranges
        self._stop_count = int(round(cfg.rel_standing_envs * self.num_envs))
        command = torch.zeros(self.num_envs, 3)
        command[:, 0] = torch.linspace(
            ranges.lin_vel_x[0], ranges.lin_vel_x[1], self.num_envs
        )
        command[:, 1] = torch.linspace(
            ranges.lin_vel_y[0], ranges.lin_vel_y[1], self.num_envs
        )
        command[:, 2] = torch.linspace(
            ranges.ang_vel_z[0], ranges.ang_vel_z[1], self.num_envs
        )
        self.command = command

    def compute(self, dt):
        self.compute_calls += 1
        self.command[:self._stop_count] = 0.0


class _FakeEnv:
    def __init__(self, num_envs=10):
        self.command_manager = _FakeCommandManager(num_envs)
        self.scene = {}


class _AisrvProxy:
    """Platform-like proxy that rejects any attempt to inspect worker internals."""

    def __init__(self):
        self.reset_calls = 0
        self.probed_attributes = []

    def reset(self, _usr_conf):
        self.reset_calls += 1
        raise AssertionError("disabled curriculum must not reset the env")

    def step(self, _actions):
        raise AssertionError("curriculum initialization must not step the env")

    def __getattr__(self, name):
        self.probed_attributes.append(name)
        raise AssertionError(f"workflow inspected remote env attribute: {name}")


def _curriculum_config(**overrides):
    velocity_curriculum = {
        "runtime_command_updates": True,
        "promote_threshold": 0.70,
        "demote_threshold": 0.45,
        "promote_count": 2,
        "demote_count": 2,
        "min_stage_updates": [3, 3, 3, 3],
        "demote_grace_updates": 1,
        "moving_command_threshold": 0.15,
        "standing_fraction": 0.10,
        "max_standing_speed": 0.10,
        "require_safety_metrics": True,
        "max_undesired_contact_penalty": 0.03,
        "max_stuck_penalty": 0.02,
        "enforce_constant_upper": True,
        "enforce_zero_lateral_yaw": True,
        "stages": [
            {"lin_vel_x": [0.50, 0.60], "lin_vel_y": [0.0, 0.0], "ang_vel_yaw": [0.0, 0.0]},
            {"lin_vel_x": [0.35, 0.60], "lin_vel_y": [0.0, 0.0], "ang_vel_yaw": [0.0, 0.0]},
            {"lin_vel_x": [0.20, 0.60], "lin_vel_y": [0.0, 0.0], "ang_vel_yaw": [0.0, 0.0]},
            {"lin_vel_x": [0.15, 0.60], "lin_vel_y": [0.0, 0.0], "ang_vel_yaw": [0.0, 0.0]},
        ],
    }
    velocity_curriculum.update(overrides)
    return {
        "commands": {
            "limit": {
                "lin_vel_x": [0.0, 0.60],
                "lin_vel_y": [0.0, 0.0],
                "ang_vel_z": [-1.2, 1.2],
            },
            "ranges": {
                "lin_vel_x": [0.50, 0.60],
                "lin_vel_y": [0.0, 0.0],
                "ang_vel_yaw": [0.0, 0.0],
            },
        },
        "rewards": {
            "track_lin_vel_xy": {"weight": 1.25, "params": {"std": 0.22}}
        },
        "velocity_curriculum": velocity_curriculum,
    }


class VelocityCurriculumTest(unittest.TestCase):
    def setUp(self):
        self.logger = _Logger()
        self.env = _FakeEnv()
        self.obs = torch.zeros(10, 304)
        self.critic_obs = torch.zeros(10, 319)

    @staticmethod
    def _safe_rollout(ratio=0.80, standing_speed=0.05):
        return {
            "rollout_moving_track_lin_vel_xy_ratio": ratio,
            "rollout_moving_track_lin_vel_xy_reward": ratio * 1.25,
            "rollout_standing_actual_xy_speed": standing_speed,
        }

    @staticmethod
    def _episode(contact=-0.01, stuck=-0.01):
        return [{
            "reward_undesired_contacts": contact,
            "reward_stuck_penalty": stuck,
        }]

    def test_runtime_stage_application_resamples_and_syncs_observations(self):
        config = _curriculum_config()
        curriculum = VelocityCurriculum(self.logger, config)
        obs, critic_obs = curriculum.initialize_runtime(
            self.env, self.obs, self.critic_obs
        )

        manager = self.env.command_manager
        self.assertEqual(manager.reset_calls, 1)
        self.assertEqual(manager.compute_calls, 1)
        self.assertEqual(manager.term.cfg.ranges.lin_vel_x, (0.50, 0.60))
        self.assertEqual(manager.term.cfg.rel_standing_envs, 0.10)
        self.assertTrue(torch.equal(obs[:, 6:9], manager.command))
        self.assertTrue(torch.equal(critic_obs[:, 9:12], manager.command))
        self.assertTrue(torch.equal(manager.command[0], torch.zeros(3)))

    def test_disabled_track_curriculum_never_inspects_aisrv_proxy(self):
        config_path = ROOT / "agent_ppo" / "conf" / "train_env_conf_track_nav.toml"
        with config_path.open("rb") as config_file:
            config = tomllib.load(config_file)
        original_config = copy.deepcopy(config)
        proxy = _AisrvProxy()
        legacy_factory_called = False

        def legacy_factory(_logger, _config):
            nonlocal legacy_factory_called
            legacy_factory_called = True
            raise AssertionError("disabled Track config entered legacy reset mode")

        curriculum, runtime_updates, obs, critic_obs = (
            initialize_velocity_curriculum_for_workflow(
                self.logger,
                config,
                proxy,
                self.obs,
                self.critic_obs,
                legacy_factory=legacy_factory,
            )
        )

        self.assertIsNone(curriculum)
        self.assertFalse(runtime_updates)
        self.assertIs(obs, self.obs)
        self.assertIs(critic_obs, self.critic_obs)
        self.assertFalse(legacy_factory_called)
        self.assertEqual(proxy.reset_calls, 0)
        self.assertEqual(proxy.probed_attributes, [])
        self.assertEqual(config, original_config)
        self.assertEqual(build_velocity_curriculum_monitor_data(curriculum), {})

    def test_all_existing_velocity_curriculum_tomls_remain_compatible(self):
        config_dir = ROOT / "agent_ppo" / "conf"
        checked = []
        for config_path in config_dir.glob("*.toml"):
            with config_path.open("rb") as config_file:
                config = tomllib.load(config_file)
            curriculum_conf = config.get("velocity_curriculum")
            if not curriculum_conf or not curriculum_conf.get("enabled", True):
                continue
            VelocityCurriculum(self.logger, config)
            checked.append(config_path.name)
        self.assertNotIn("train_env_conf_track_nav.toml", checked)
        self.assertIn("train_env_conf_standard_locomotion.toml", checked)

    def test_workflow_initializer_rejects_cross_process_runtime_updates(self):
        config = _curriculum_config()
        proxy = _AisrvProxy()
        with self.assertRaisesRegex(RuntimeError, "Aisrv cannot access"):
            initialize_velocity_curriculum_for_workflow(
                self.logger,
                config,
                proxy,
                self.obs,
                self.critic_obs,
            )
        self.assertEqual(proxy.probed_attributes, [])
        self.assertEqual(proxy.reset_calls, 0)

    def test_unreachable_runtime_manager_fails_closed(self):
        curriculum = VelocityCurriculum(self.logger, _curriculum_config())
        with self.assertRaisesRegex(RuntimeError, "unwrap"):
            curriculum.initialize_runtime(SimpleNamespace(), self.obs, self.critic_obs)

    def test_policy_observation_cannot_silently_replace_privileged_critic_obs(self):
        curriculum = VelocityCurriculum(self.logger, _curriculum_config())
        with self.assertRaisesRegex(RuntimeError, "319-D privileged"):
            curriculum.initialize_runtime(self.env, self.obs, self.obs)

    def test_minimum_stage_updates_prevent_early_promotion(self):
        config = _curriculum_config()
        curriculum = VelocityCurriculum(self.logger, config)
        obs, critic_obs = curriculum.initialize_runtime(
            self.env, self.obs, self.critic_obs
        )
        for _ in range(3):
            obs, critic_obs, changed = curriculum.check_and_update(
                self._episode(), config, self.env, obs, critic_obs,
                rollout_stats=self._safe_rollout(),
            )
            self.assertFalse(changed)
            self.assertEqual(curriculum.stage, 0)

        obs, critic_obs, changed = curriculum.check_and_update(
            self._episode(), config, self.env, obs, critic_obs,
            rollout_stats=self._safe_rollout(),
        )
        self.assertTrue(changed)
        self.assertEqual(curriculum.stage, 1)
        self.assertEqual(self.env.command_manager.reset_calls, 2)

    def test_safety_gate_blocks_promotion_and_demotes_an_unsafe_stage(self):
        config = _curriculum_config(
            promote_count=1,
            min_stage_updates=[1, 1, 1, 1],
        )
        curriculum = VelocityCurriculum(self.logger, config)
        obs, critic_obs = curriculum.initialize_runtime(
            self.env, self.obs, self.critic_obs
        )

        obs, critic_obs, changed = curriculum.check_and_update(
            self._episode(contact=-0.06), config, self.env, obs, critic_obs,
            rollout_stats=self._safe_rollout(),
        )
        self.assertFalse(changed)
        self.assertEqual(curriculum.stage, 0)

        obs, critic_obs, changed = curriculum.check_and_update(
            self._episode(), config, self.env, obs, critic_obs,
            rollout_stats=self._safe_rollout(),
        )
        self.assertTrue(changed)
        self.assertEqual(curriculum.stage, 1)

        for expected_changed in (False, True):
            obs, critic_obs, changed = curriculum.check_and_update(
                self._episode(stuck=-0.05), config, self.env, obs, critic_obs,
                rollout_stats=self._safe_rollout(),
            )
            self.assertEqual(changed, expected_changed)
        self.assertEqual(curriculum.stage, 0)

    def test_safety_metrics_survive_short_gaps_and_expire(self):
        config = _curriculum_config(
            promote_count=10,
            min_stage_updates=[1, 1, 1, 1],
            safety_metric_max_age_updates=2,
        )
        curriculum = VelocityCurriculum(self.logger, config)
        obs, critic_obs = curriculum.initialize_runtime(
            self.env, self.obs, self.critic_obs
        )

        obs, critic_obs, _ = curriculum.check_and_update(
            self._episode(), config, self.env, obs, critic_obs,
            rollout_stats=self._safe_rollout(),
        )
        self.assertTrue(curriculum.last_safety_available)
        for expected_age in (1, 2):
            obs, critic_obs, _ = curriculum.check_and_update(
                [], config, self.env, obs, critic_obs,
                rollout_stats=self._safe_rollout(),
            )
            self.assertTrue(curriculum.last_safety_available)
            self.assertEqual(curriculum.safety_age_updates, expected_age)

        obs, critic_obs, _ = curriculum.check_and_update(
            [], config, self.env, obs, critic_obs,
            rollout_stats=self._safe_rollout(),
        )
        self.assertFalse(curriculum.last_safety_available)
        self.assertFalse(curriculum.last_safety_ok)

    def test_rollout_bins_cover_boundaries_once_and_exclude_standing_from_tracking(self):
        critic_obs = torch.zeros(1, 5, 12)
        commands = torch.tensor([0.00, 0.10, 0.15, 0.30, 0.60])
        critic_obs[0, :, 9] = commands
        critic_obs[0, :, 0] = commands + 0.02
        critic_obs[0, :2, 0] = 0.50
        critic_obs[0, :, 3] = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
        storage = SimpleNamespace(privileged_observations=critic_obs, step=1)

        stats = sample_rollout_velocity_stats(
            storage, _curriculum_config(), self.logger
        )
        coverage = sum(
            stats[f"{name}_sample_ratio"]
            for name in (
                "vel_bin_000_010",
                "vel_bin_010_015",
                "vel_bin_015_030",
                "vel_bin_030_060",
            )
        )
        self.assertAlmostEqual(coverage, 1.0)
        self.assertAlmostEqual(stats["vel_bin_000_010_sample_ratio"], 0.2)
        self.assertAlmostEqual(stats["vel_bin_010_015_sample_ratio"], 0.2)
        self.assertAlmostEqual(stats["vel_bin_015_030_sample_ratio"], 0.2)
        self.assertAlmostEqual(stats["vel_bin_030_060_sample_ratio"], 0.4)
        self.assertAlmostEqual(stats["rollout_moving_sample_ratio"], 0.6)
        self.assertAlmostEqual(stats["vel_exact_stop_sample_ratio"], 0.2)
        self.assertAlmostEqual(stats["vel_bin_000_010_actual_vx"], 0.50)
        self.assertAlmostEqual(stats["vel_bin_010_015_mae"], 0.40)
        self.assertAlmostEqual(
            stats["vel_bin_015_030_relative_overspeed"], 0.02, places=5
        )
        self.assertAlmostEqual(
            stats["vel_bin_030_060_ang_vel_xy"], 0.45, places=5
        )
        self.assertIn("rollout_moving_track_lin_vel_xy_ratio", stats)
        self.assertGreater(
            stats["rollout_moving_track_lin_vel_xy_ratio"],
            stats["rollout_track_lin_vel_xy_ratio"],
        )

    def test_workflow_uses_guarded_curriculum_initializer(self):
        source_path = ROOT / "agent_ppo" / "workflow" / "train_workflow.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        class_names = {
            node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)
        }
        imported_names = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and node.module == "agent_ppo.feature.velocity_curriculum"
            for alias in node.names
        }
        self.assertNotIn("VelocityCurriculum", class_names)
        self.assertIn("initialize_velocity_curriculum_for_workflow", imported_names)
        self.assertIn("build_velocity_curriculum_monitor_data", imported_names)
        source = source_path.read_text(encoding="utf-8")
        self.assertIn(
            "legacy_factory=_LegacyInlineVelocityCurriculum",
            source,
        )
        self.assertNotIn("vel_curriculum.initialize_runtime", source)
        self.assertIn(
            'not curriculum_active and key.startswith("vel_curriculum_")',
            source,
        )

    def test_low_speed_rollout_metrics_are_wired_to_monitor_panels(self):
        monitor_source = (
            ROOT / "agent_ppo" / "conf" / "monitor_builder.py"
        ).read_text(encoding="utf-8")
        for bucket in (
            "vel_bin_000_010",
            "vel_bin_010_015",
            "vel_bin_015_030",
            "vel_bin_030_060",
        ):
            for suffix in (
                "sample_ratio",
                "actual_vx",
                "mae",
                "relative_overspeed",
                "ang_vel_xy",
            ):
                self.assertIn(f"{bucket}_{suffix}", monitor_source)
        metric_names = re.findall(r'metrics_name="([^"]+)"', monitor_source)
        self.assertTrue(metric_names)
        self.assertLessEqual(max(map(len, metric_names)), 40)


if __name__ == "__main__":
    unittest.main()
