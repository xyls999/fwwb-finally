import unittest
import ast
import importlib.util
from pathlib import Path
import sys

import torch

_MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "feature" / "lbc_live_score.py"
)
_SPEC = importlib.util.spec_from_file_location("lbc_live_score_under_test", _MODULE_PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)
collect_pure_student_score_delta = _MODULE.collect_pure_student_score_delta
collect_pure_student_scores_from_infos = (
    _MODULE.collect_pure_student_scores_from_infos
)
find_platform_scorer = _MODULE.find_platform_scorer
snapshot_platform_scores = _MODULE.snapshot_platform_scores


def _terrain_buffer():
    return {
        "episode_total_scores": [],
        "episode_step_scores": [],
        "episode_pose_scores": [],
        "episode_energy_scores": [],
    }


class _FakeScorer:
    def __init__(self):
        self.terrain_names = ["stairs", "maze"]
        self._env_terrain_name_idx = torch.tensor([0, 1, 0, 1])
        self._per_terrain = {
            "stairs": _terrain_buffer(),
            "maze": _terrain_buffer(),
        }
        self._lifetime_per_terrain = None


class _Wrapper:
    def __init__(self, env):
        self.env = env


class _BaseEnv:
    def __init__(self, scorer):
        self._scorer = scorer


class _EnvMonitor:
    def __init__(self, scorer):
        self._scorer = scorer


class _OpaquePlatformWrapper:
    def __init__(self, robot):
        self._runtime_robot_owner = robot


class TestLbcLiveScore(unittest.TestCase):
    def test_dagger_reserves_student_only_scoring_lanes(self):
        workflow_path = (
            Path(__file__).resolve().parents[1] / "workflow" / "lbc_workflow.py"
        )
        tree = ast.parse(workflow_path.read_text(encoding="utf-8"))
        scheduler_node = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            and node.name == "_PersistentDriveScheduler"
        )
        namespace = {"torch": torch}
        exec(
            compile(
                ast.Module(body=[scheduler_node], type_ignores=[]),
                str(workflow_path),
                "exec",
            ),
            namespace,
        )
        scheduler = namespace["_PersistentDriveScheduler"](
            num_envs=4,
            device="cpu",
            min_steps=1,
            max_steps=2,
            rescue_patience_steps=1,
            rescue_teacher_steps=1,
            rescue_enabled=True,
            score_eval_envs=1,
        )

        ownership = scheduler.sample(0.0).view(-1)
        self.assertEqual(ownership.tolist(), [True, False, False, False])
        rescue = scheduler.observe_stuck(
            ownership,
            torch.ones(4, dtype=torch.bool),
        )
        self.assertFalse(bool(rescue[0]))
        scheduler.reset(torch.tensor([True, False, False, False]))
        self.assertTrue(bool(scheduler.student[0]))

    def test_collects_only_pure_student_episodes_in_scorer_order(self):
        scorer = _FakeScorer()
        env = _Wrapper(_Wrapper(_BaseEnv(scorer)))
        snapshot = snapshot_platform_scores(env)

        # BaseScorer appends done envs in ascending env-id order, grouped into
        # each terrain buffer as it iterates. Here stairs receives env 0 and 2;
        # maze receives env 1.
        scorer._per_terrain["stairs"]["episode_total_scores"].extend([80.0, 60.0])
        scorer._per_terrain["stairs"]["episode_step_scores"].extend([70.0, 50.0])
        scorer._per_terrain["stairs"]["episode_pose_scores"].extend([90.0, 80.0])
        scorer._per_terrain["stairs"]["episode_energy_scores"].extend([75.0, 65.0])
        scorer._per_terrain["maze"]["episode_total_scores"].append(95.0)
        scorer._per_terrain["maze"]["episode_step_scores"].append(90.0)
        scorer._per_terrain["maze"]["episode_pose_scores"].append(92.0)
        scorer._per_terrain["maze"]["episode_energy_scores"].append(88.0)

        metrics = collect_pure_student_score_delta(
            snapshot,
            dones=torch.tensor([True, True, True, False]),
            pure_student_dones=torch.tensor([True, False, True, False]),
        )

        self.assertEqual(metrics["student_platform_score_count"], 2.0)
        self.assertEqual(metrics["student_platform_total_score_sum"], 140.0)
        self.assertEqual(metrics["student_platform_time_score_sum"], 120.0)
        self.assertEqual(metrics["student_platform_pose_score_sum"], 170.0)
        self.assertEqual(metrics["student_platform_energy_score_sum"], 140.0)

    def test_rejects_replaced_training_buffer_after_flush(self):
        scorer = _FakeScorer()
        env = _BaseEnv(scorer)
        snapshot = snapshot_platform_scores(env)
        scorer._per_terrain = {
            "stairs": _terrain_buffer(),
            "maze": _terrain_buffer(),
        }

        metrics = collect_pure_student_score_delta(
            snapshot,
            dones=torch.tensor([False, False, False, False]),
            pure_student_dones=torch.tensor([False, False, False, False]),
        )
        self.assertEqual(metrics, {})

    def test_rejects_append_count_mismatch(self):
        scorer = _FakeScorer()
        snapshot = snapshot_platform_scores(_BaseEnv(scorer))
        scorer._per_terrain["stairs"]["episode_total_scores"].append(80.0)
        scorer._per_terrain["stairs"]["episode_step_scores"].append(70.0)
        scorer._per_terrain["stairs"]["episode_pose_scores"].append(90.0)
        scorer._per_terrain["stairs"]["episode_energy_scores"].append(75.0)

        metrics = collect_pure_student_score_delta(
            snapshot,
            dones=torch.tensor([False, False, False, False]),
            pure_student_dones=torch.tensor([False, False, False, False]),
        )
        self.assertEqual(metrics, {})

    def test_returns_none_when_platform_scorer_is_unavailable(self):
        env = _Wrapper(object())
        self.assertIsNone(find_platform_scorer(env))
        self.assertIsNone(snapshot_platform_scores(env))

    def test_finds_scorer_owned_by_monitor_through_private_platform_wrapper(self):
        scorer = _FakeScorer()
        robot = object.__new__(_BaseEnv)
        robot._env_monitor = _EnvMonitor(scorer)
        env = _OpaquePlatformWrapper(robot)

        self.assertIs(find_platform_scorer(env), scorer)
        self.assertIsNotNone(snapshot_platform_scores(env))

    def test_collects_vector_episode_scores_from_step_infos(self):
        infos = {
            "episode_total_score": torch.tensor([81.0, 55.0]),
            "episode_step_score": torch.tensor([72.0, 44.0]),
            "episode_pose_score": torch.tensor([90.0, 66.0]),
            "episode_energy_score": torch.tensor([78.0, 77.0]),
        }
        metrics, reachable = collect_pure_student_scores_from_infos(
            infos,
            dones=torch.tensor([True, True]),
            pure_student_dones=torch.tensor([True, False]),
        )
        self.assertTrue(reachable)
        self.assertEqual(metrics["student_platform_score_count"], 1.0)
        self.assertEqual(metrics["student_platform_total_score_sum"], 81.0)

    def test_does_not_mislabel_reward_as_platform_score(self):
        metrics, reachable = collect_pure_student_scores_from_infos(
            {"episode": [{"reward": 123.0}, {"reward": 456.0}]},
            dones=torch.tensor([True, True]),
            pure_student_dones=torch.tensor([True, True]),
        )
        self.assertEqual(metrics, {})
        self.assertFalse(reachable)


if __name__ == "__main__":
    unittest.main()
