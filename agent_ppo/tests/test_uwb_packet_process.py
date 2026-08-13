"""Behavioral checks for the shared real-UWB packet/filter contract."""

from __future__ import annotations

import unittest

try:
    import torch
except ModuleNotFoundError:  # Config-only local environments may omit torch.
    torch = None


@unittest.skipIf(torch is None, "torch is not installed in the lightweight local Python")
class UwbPacketProcessTest(unittest.TestCase):
    @staticmethod
    def _config(**overrides):
        config = {
            "packet_process_enabled": True,
            "position_filter_enabled": False,
            "update_interval_steps": [3, 3],
            "tail_interval_probability": 0.0,
            "extreme_interval_probability": 0.0,
            "bearing_bias_max_rad": 0.0,
            "distance_scale_error": 0.0,
            "bearing_noise_std_rad": 0.0,
            "distance_noise_std_m": 0.0,
            "stale_burst_start_prob": 0.0,
            "dropout_burst_start_prob": 0.0,
            "jump_burst_start_prob": 0.0,
        }
        config.update(overrides)
        return config

    def test_packet_is_held_between_slow_uwb_callbacks(self):
        from agent_ppo.feature.uwb_packet_process import UwbPacketProcess

        process = UwbPacketProcess(self._config(), 1, "cpu")
        first = torch.tensor([[0.20, 0.00, 0.10]])
        changed = torch.tensor([[0.00, 0.20, 0.10]])

        initial, valid, _ = process.apply(first)
        held_one, _, metrics_one = process.apply(changed)
        held_two, _, _ = process.apply(changed)
        refreshed, _, metrics_refresh = process.apply(changed)

        self.assertTrue(valid.item())
        self.assertTrue(torch.equal(initial, first))
        self.assertTrue(torch.equal(held_one, first))
        self.assertTrue(torch.equal(held_two, first))
        self.assertTrue(torch.allclose(refreshed, changed, atol=1.0e-7))
        self.assertEqual(metrics_one["uwb_hold_ratio"].item(), 1.0)
        self.assertEqual(metrics_refresh["uwb_packet_refresh_ratio"].item(), 1.0)

    def test_deployment_filter_smooths_a_direction_jump(self):
        from agent_ppo.feature.uwb_packet_process import UwbPacketProcess

        process = UwbPacketProcess(
            self._config(
                position_filter_enabled=True,
                update_interval_steps=[1, 1],
            ),
            1,
            "cpu",
        )
        process.apply(torch.tensor([[0.20, 0.00, 0.10]]))
        filtered, _, metrics = process.apply(torch.tensor([[0.00, 0.20, 0.10]]))

        self.assertGreater(filtered[0, 0].item(), 0.0)
        self.assertGreater(filtered[0, 1].item(), 0.0)
        self.assertLess(filtered[0, 1].item(), 0.20)
        self.assertGreater(metrics["uwb_filter_residual_m"].item(), 0.0)

    def test_local_subgoal_radius_is_independent_from_final_distance(self):
        from agent_ppo.feature.uwb_packet_process import UwbPacketProcess

        process = UwbPacketProcess(
            self._config(update_interval_steps=[1, 1]),
            1,
            "cpu",
        )
        # The subgoal is 2 m ahead while the final finish is 12 m away. The old
        # implementation incorrectly rebuilt local XY with the 12 m radius.
        goal = torch.tensor([[0.20, 0.00, 0.60]])
        output, valid, metrics = process.apply(goal)

        self.assertTrue(valid.item())
        self.assertTrue(torch.equal(output, goal))
        self.assertEqual(metrics["uwb_filter_residual_m"].item(), 0.0)

    def test_final_distance_filter_does_not_move_local_subgoal(self):
        from agent_ppo.feature.uwb_packet_process import UwbPacketProcess

        process = UwbPacketProcess(
            self._config(
                position_filter_enabled=True,
                update_interval_steps=[1, 1],
            ),
            1,
            "cpu",
        )
        process.apply(torch.tensor([[0.20, 0.00, 0.60]]))
        output, _, metrics = process.apply(torch.tensor([[0.20, 0.00, 0.20]]))

        self.assertAlmostEqual(output[0, 0].item(), 0.20, places=6)
        self.assertAlmostEqual(output[0, 1].item(), 0.00, places=6)
        self.assertGreater(output[0, 2].item(), 0.20)
        self.assertLess(output[0, 2].item(), 0.60)
        self.assertGreater(
            metrics["uwb_distance_filter_residual_m"].item(),
            0.0,
        )

    def test_first_finite_packet_cannot_be_lost_to_synthetic_dropout(self):
        from agent_ppo.feature.uwb_packet_process import UwbPacketProcess

        process = UwbPacketProcess(
            self._config(
                update_interval_steps=[1, 1],
                dropout_burst_start_prob=1.0,
            ),
            1,
            "cpu",
        )
        process.set_strength(1.0)
        distance = (0.15**2 + 0.05**2) ** 0.5 * 10.0
        goal = torch.tensor([[0.15, -0.05, distance / 20.0]])
        output, valid, metrics = process.apply(goal)

        self.assertTrue(valid.item())
        self.assertTrue(torch.equal(output, goal))
        self.assertEqual(metrics["uwb_dropout_ratio"].item(), 0.0)

    def test_partial_episode_reset_does_not_clear_other_uwb_history(self):
        from agent_ppo.feature.uwb_packet_process import UwbPacketProcess

        process = UwbPacketProcess(self._config(), 2, "cpu")
        baseline = torch.tensor(
            [[0.20, 0.00, 0.10], [0.20, 0.00, 0.10]]
        )
        changed = torch.tensor(
            [[0.00, 0.20, 0.10], [0.00, 0.20, 0.10]]
        )
        process.apply(baseline)
        process.reset(torch.tensor([True, False]))

        output, valid, _ = process.apply(changed)

        self.assertTrue(valid.all().item())
        self.assertTrue(torch.allclose(output[0], changed[0], atol=1.0e-7))
        self.assertTrue(torch.equal(output[1], baseline[1]))


if __name__ == "__main__":
    unittest.main()
