import sys
import types
import unittest

import torch


# The competition runtime supplies create_cls.  AlgorithmPPO only needs the
# RolloutStorage definition during import, so a minimal local stub is enough.
if "common_python.utils.common_func" not in sys.modules:
    common_python = types.ModuleType("common_python")
    utils = types.ModuleType("common_python.utils")
    common_func = types.ModuleType("common_python.utils.common_func")

    def create_cls(name, **defaults):
        def init(self, **values):
            for key, default in defaults.items():
                setattr(self, key, values.get(key, default))

        return type(name, (), {"__init__": init})

    common_func.create_cls = create_cls
    sys.modules.setdefault("common_python", common_python)
    sys.modules.setdefault("common_python.utils", utils)
    sys.modules.setdefault("common_python.utils.common_func", common_func)

from agent_ppo.algorithm.algorithm_ppo import AlgorithmPPO


class _TinyPolicy(torch.nn.Module):
    def __init__(self, actor_value, critic_value=7.0, std_value=1.0):
        super().__init__()
        self.actor = torch.nn.Linear(1, 1, bias=False)
        self.encoder = torch.nn.Linear(1, 1, bias=False)
        self.critic = torch.nn.Linear(1, 1, bias=False)
        self.std = torch.nn.Parameter(torch.tensor([std_value]))
        with torch.no_grad():
            self.actor.weight.fill_(actor_value)
            self.encoder.weight.fill_(actor_value)
            self.critic.weight.fill_(critic_value)


class _Monitor:
    def __init__(self):
        self.payload = None

    def put_data(self, payload):
        self.payload = payload


def _make_guard_algorithm():
    algorithm = AlgorithmPPO.__new__(AlgorithmPPO)
    algorithm.actor_critic = _TinyPolicy(actor_value=1.0)
    algorithm.reference_actor_critic = _TinyPolicy(
        actor_value=0.0, critic_value=-3.0, std_value=0.5
    )
    algorithm.action_anchor_ema = 0.00015
    algorithm.action_anchor_ema_max = 0.0008
    algorithm.soft_reference_kl = 0.025
    algorithm.hard_reference_kl = 0.080
    algorithm.reference_kl_anchor_gain = 5.0
    algorithm.last_reference_anchor_alpha = 0.0
    algorithm.learning_rate = 1.0e-3
    algorithm.hard_reference_lr_decay = 0.5
    algorithm.hard_reference_min_lr = 1.0e-5
    algorithm.hard_reference_lr_decay_guard_rate = 0.5
    algorithm.hard_reference_lr_decay_cooldown_steps = 50
    algorithm.train_step = 100
    algorithm.last_reference_guard_lr_decay_step = 50
    algorithm.logger = None
    algorithm.optimizer = torch.optim.Adam(
        algorithm.actor_critic.parameters(), lr=algorithm.learning_rate
    )
    return algorithm


class PPOReferenceGuardTests(unittest.TestCase):
    def test_hard_recovery_blends_actor_and_std_but_not_critic(self):
        algorithm = _make_guard_algorithm()

        algorithm._blend_actor_towards_reference(
            torch.tensor(0.09), override_alpha=0.20
        )

        self.assertAlmostEqual(algorithm.actor_critic.actor.weight.item(), 0.8)
        self.assertAlmostEqual(algorithm.actor_critic.encoder.weight.item(), 0.8)
        self.assertAlmostEqual(algorithm.actor_critic.std.item(), 0.9)
        self.assertAlmostEqual(algorithm.actor_critic.critic.weight.item(), 7.0)
        self.assertAlmostEqual(algorithm.last_reference_anchor_alpha, 0.20)

    def test_soft_pullback_can_reach_configured_ceiling(self):
        algorithm = _make_guard_algorithm()

        algorithm._blend_actor_towards_reference(torch.tensor(0.080))

        self.assertAlmostEqual(
            algorithm.last_reference_anchor_alpha,
            algorithm.action_anchor_ema_max,
        )

    def test_hard_guard_learning_rate_decay_respects_floor(self):
        algorithm = _make_guard_algorithm()

        algorithm._decay_learning_rate_for_reference_guard()
        self.assertAlmostEqual(algorithm.learning_rate, 5.0e-4)
        self.assertAlmostEqual(
            algorithm.optimizer.param_groups[0]["lr"], 5.0e-4
        )

        algorithm.learning_rate = 1.2e-5
        algorithm._decay_learning_rate_for_reference_guard()
        self.assertAlmostEqual(algorithm.learning_rate, 1.0e-5)

    def test_rare_guard_does_not_decay_learning_rate(self):
        algorithm = _make_guard_algorithm()

        applied = algorithm._maybe_decay_learning_rate_for_reference_guard(
            reference_guard_rate=0.17,
            update_applied_ratio=0.83,
        )

        self.assertFalse(applied)
        self.assertAlmostEqual(algorithm.learning_rate, 1.0e-3)

    def test_sustained_guard_decays_once_per_cooldown(self):
        algorithm = _make_guard_algorithm()

        first = algorithm._maybe_decay_learning_rate_for_reference_guard(
            reference_guard_rate=0.60,
            update_applied_ratio=0.40,
        )
        self.assertTrue(first)
        self.assertAlmostEqual(algorithm.learning_rate, 5.0e-4)

        algorithm.train_step = 120
        during_cooldown = algorithm._maybe_decay_learning_rate_for_reference_guard(
            reference_guard_rate=1.0,
            update_applied_ratio=0.0,
        )
        self.assertFalse(during_cooldown)
        self.assertAlmostEqual(algorithm.learning_rate, 5.0e-4)

        algorithm.train_step = 150
        after_cooldown = algorithm._maybe_decay_learning_rate_for_reference_guard(
            reference_guard_rate=1.0,
            update_applied_ratio=0.0,
        )
        self.assertTrue(after_cooldown)
        self.assertAlmostEqual(algorithm.learning_rate, 2.5e-4)

    def test_monitor_reports_guard_health_and_weighted_total_loss(self):
        algorithm = _make_guard_algorithm()
        algorithm.monitor = _Monitor()
        algorithm.logger = None
        algorithm.last_report_monitor_time = 0.0
        algorithm.value_loss_coef = 2.0
        algorithm.entropy_coef = 0.01
        algorithm.action_anchor_coef = 0.04
        algorithm.reference_kl_coef = 0.01

        algorithm._report_training_metrics(
            0.1,
            0.2,
            -3.0,
            0.5,
            0.04,
            0.001,
            observed_reference_kl=0.081,
            max_observed_reference_kl=0.09,
            reference_guard_rate=0.75,
            update_applied_ratio=0.25,
        )

        payload = next(iter(algorithm.monitor.payload.values()))
        self.assertEqual(payload["reference_policy_kl_observed"], 0.081)
        self.assertEqual(payload["reference_policy_kl_max"], 0.09)
        self.assertEqual(payload["reference_guard_rate"], 0.75)
        self.assertEqual(payload["ppo_update_applied_ratio"], 0.25)
        self.assertEqual(payload["reference_guard_lr_decay_applied"], 0.0)
        expected_total = 0.1 + 2.0 * 0.2 - 0.01 * -3.0 + 0.04 * 0.5 + 0.01 * 0.04
        self.assertAlmostEqual(payload["total_loss"], expected_total)


if __name__ == "__main__":
    unittest.main()
