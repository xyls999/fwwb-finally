import pathlib
import sys
import tomllib
import types
import unittest
from unittest import mock

import torch

# The competition runtime provides this package.  Local unit tests only need
# RewardProcess's pure tensor helpers, so install the smallest compatible stub
# instead of coupling the test to an Isaac/Kaiwu installation.
if "tools.base_env.base_reward" not in sys.modules:
    tools_module = types.ModuleType("tools")
    base_env_module = types.ModuleType("tools.base_env")
    base_reward_module = types.ModuleType("tools.base_env.base_reward")

    class _RewardProcessBase:
        pass

    base_reward_module.RewardProcessBase = _RewardProcessBase
    sys.modules.setdefault("tools", tools_module)
    sys.modules.setdefault("tools.base_env", base_env_module)
    sys.modules.setdefault("tools.base_env.base_reward", base_reward_module)

from agent_ppo.feature.reward_process import RewardProcess


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
TRACK_NAV_TOML = REPO_ROOT / "agent_ppo" / "conf" / "train_env_conf_track_nav.toml"


class _FakeEnv:
    def __init__(self, num_envs: int):
        self.num_envs = num_envs
        self.device = torch.device("cpu")


def _make_wall_process(grids: torch.Tensor, stair_gate: torch.Tensor | None = None):
    process = RewardProcess.__new__(RewardProcess)
    process.env = _FakeEnv(grids.shape[0])
    process._height_grid = lambda: grids
    process._navigation_grid = lambda fallback_to_height=False: None
    process._maze_context_gate = lambda *args, **kwargs: torch.ones(grids.shape[0])
    if stair_gate is None:
        stair_gate = torch.zeros(grids.shape[0])
    process._stair_context_gate = lambda: stair_gate
    return process


class BodyWallClearanceTests(unittest.TestCase):
    def test_rough_terrain_speed_overshoot_is_penalized(self):
        process = RewardProcess.__new__(RewardProcess)
        process.env = _FakeEnv(2)
        process._get_robot_asset = lambda: types.SimpleNamespace(
            data=types.SimpleNamespace(
                root_lin_vel_b=torch.tensor([[0.55, 0.0, 0.0], [0.55, 0.0, 0.0]])
            )
        )
        process._tracking_command = lambda command_name: torch.tensor(
            [[0.30, 0.0, 0.0], [0.55, 0.0, 0.0]]
        )
        process._stair_context_gate = lambda: torch.zeros(2)
        process.env._rl_phase_command_state = {"terrain_id": torch.tensor([1, 0])}
        process._height_grid = lambda: None

        penalty = process._reward_command_speed_overshoot()

        self.assertGreater(penalty[0].item(), 0.5)
        self.assertEqual(penalty[1].item(), 0.0)

    def test_air_time_symmetry_is_relaxed_on_stairs(self):
        process = RewardProcess.__new__(RewardProcess)
        process.env = _FakeEnv(2)
        sensor_cfg = types.SimpleNamespace(name="feet", body_ids=[0, 1, 2, 3])
        process._get_foot_sensor_cfg = lambda: sensor_cfg
        process.env.scene = types.SimpleNamespace(
            sensors={
                "feet": types.SimpleNamespace(
                    data=types.SimpleNamespace(
                        last_air_time=torch.tensor(
                            [[0.0, 0.1, 0.3, 0.5], [0.0, 0.1, 0.3, 0.5]]
                        )
                    )
                )
            }
        )
        process._stair_context_gate = lambda: torch.tensor([0.0, 1.0])

        penalty = process._reward_air_time_variance_penalty(stair_relief=0.90)

        self.assertGreater(penalty[0].item(), 0.0)
        self.assertLess(penalty[1].item(), 0.11 * penalty[0].item())

    def test_topk_wall_score_detects_a_thin_corner(self):
        process = RewardProcess.__new__(RewardProcess)
        sector = torch.ones(1, 10, 4)
        sector[0, 4, 1] = -1.0

        score = process._topk_wall_score_from_sector(
            sector,
            obstacle_threshold=-0.35,
            temperature=0.18,
            topk_cells=3,
        )

        self.assertGreater(score.item(), 0.30)

    def test_wall_collision_is_nonzero_for_fast_thin_maze_corner(self):
        process = RewardProcess.__new__(RewardProcess)
        process.env = _FakeEnv(1)
        grid = torch.ones(1, 16, 16)
        grid[0, 7, 1] = -1.0
        process._height_grid = lambda: grid
        process._maze_safety_gate = lambda *args, **kwargs: torch.ones(1)
        robot = types.SimpleNamespace(
            data=types.SimpleNamespace(root_lin_vel_b=torch.tensor([[0.50, 0.0, 0.0]]))
        )
        process._get_robot_asset = lambda: robot

        penalty = process._reward_wall_collision(
            front_cols=4,
            topk_cells=3,
            wall_score_threshold=0.18,
            touch_penalty=0.20,
            slow_speed=0.10,
            impact_speed=0.50,
            impact_penalty=1.80,
        )

        self.assertGreater(penalty.item(), 0.10)

    def test_maze_body_contact_reuses_real_undesired_contact_signal(self):
        process = RewardProcess.__new__(RewardProcess)
        process.env = _FakeEnv(2)
        process._height_grid = lambda: torch.ones(2, 16, 16)
        process._maze_safety_gate = lambda *args, **kwargs: torch.tensor([1.0, 0.0])
        base_class = RewardProcess.__mro__[1]

        with mock.patch.object(
            base_class,
            "_reward_undesired_contacts",
            new=lambda self, threshold: torch.tensor([2.0, 3.0]),
            create=True,
        ):
            penalty = process._reward_maze_body_contact(threshold=1.0)

        self.assertTrue(torch.allclose(penalty, torch.tensor([2.0, 0.0])))

    def test_sustained_real_contact_accumulates_only_in_maze(self):
        process = RewardProcess.__new__(RewardProcess)
        process.env = _FakeEnv(2)
        process.env.termination_manager = types.SimpleNamespace(
            terminated=torch.zeros(2, dtype=torch.bool),
            time_outs=torch.zeros(2, dtype=torch.bool),
        )
        process._height_grid = lambda: torch.ones(2, 16, 16)
        # The second environment represents residual stair-gate leakage and
        # must never build a maze contact streak.
        process._maze_safety_gate = lambda *args, **kwargs: torch.tensor([1.0, 0.02])
        base_class = RewardProcess.__mro__[1]

        with mock.patch.object(
            base_class,
            "_reward_undesired_contacts",
            new=lambda self, threshold: torch.tensor([2.0, 2.0]),
            create=True,
        ):
            penalties = [
                process._reward_maze_contact_duration(grace_steps=2, ramp_steps=4)
                for _ in range(6)
            ]

        self.assertEqual(penalties[0][0].item(), 0.0)
        self.assertGreater(penalties[3][0].item(), penalties[2][0].item())
        self.assertEqual(penalties[-1][0].item(), 1.0)
        self.assertTrue(all(value[1].item() == 0.0 for value in penalties))
        self.assertTrue(
            torch.equal(process.env._maze_body_contact_steps, torch.tensor([6, 0]))
        )

    def test_navigation_grid_uses_official_13_by_11_track_scanner(self):
        process = RewardProcess.__new__(RewardProcess)
        process.env = _FakeEnv(1)
        scan = torch.arange(143, dtype=torch.float32).reshape(1, 143) / 100.0
        ray_hits = torch.zeros(1, 143, 3)
        ray_hits[..., 2] = -scan
        scanner = types.SimpleNamespace(
            data=types.SimpleNamespace(
                pos_w=torch.zeros(1, 3),
                ray_hits_w=ray_hits,
            )
        )
        process.env.scene = types.SimpleNamespace(sensors={"nav_scanner": scanner})

        grid = process._navigation_grid()

        self.assertEqual(tuple(grid.shape), (1, 13, 11))
        self.assertTrue(torch.allclose(grid.reshape(1, 143), scan))

    def test_navigation_grid_falls_back_when_track_scanner_is_missing(self):
        process = RewardProcess.__new__(RewardProcess)
        process.env = _FakeEnv(1)
        process.env.scene = types.SimpleNamespace(sensors={})
        fallback = torch.ones(1, 16, 16)
        process._height_grid = lambda: fallback

        self.assertIs(process._navigation_grid(), fallback)
        self.assertIsNone(process._navigation_grid(fallback_to_height=False))

    def test_near_side_wall_is_riskier_than_outer_wall_or_open_space(self):
        grids = torch.ones(3, 16, 16)
        grids[0, 6, :10] = -1.0  # inside the body safety envelope
        grids[1, 0, :10] = -1.0  # wall exists, but outside the envelope
        process = _make_wall_process(grids)

        risk = process._reward_body_wall_clearance()

        self.assertGreater(risk[0].item(), 0.8)
        self.assertLess(risk[1].item(), 1.0e-5)
        self.assertLess(risk[2].item(), 1.0e-5)
        self.assertTrue(torch.all((risk >= 0.0) & (risk <= 1.0)))

    def test_single_column_doorway_edge_survives_topk_reduction(self):
        grids = torch.ones(1, 16, 16)
        grids[0, 6, 2] = -1.0
        process = _make_wall_process(grids)

        risk = process._reward_body_wall_clearance(topk_cells=3)

        self.assertGreater(risk.item(), 0.20)

    def test_late_maze_phase_keeps_floor_for_thin_corner(self):
        grids = torch.ones(1, 16, 16)
        grids[0, 6, 2] = -1.0
        process = _make_wall_process(grids)
        process.env.goal_positions = torch.zeros(1, 3)
        process._goal_delta_body = lambda: (
            torch.zeros(1, 2),
            torch.tensor([10.0]),
        )
        process._maze_context_gate = lambda *args, **kwargs: torch.zeros(1)

        risk = process._reward_body_wall_clearance(
            topk_cells=3,
            phase_gate_floor=0.35,
        )

        self.assertGreater(risk.item(), 0.05)

    def test_stair_context_suppresses_wall_clearance_penalty(self):
        grids = torch.ones(2, 16, 16)
        grids[:, 6, :10] = -1.0
        process = _make_wall_process(grids, torch.tensor([0.0, 1.0]))

        risk = process._reward_body_wall_clearance(stair_suppression=0.98)

        self.assertGreater(risk[0].item(), 0.8)
        self.assertLess(risk[1].item(), 0.03 * risk[0].item())

    def test_training_config_enables_clearance_and_real_stair_margin(self):
        with TRACK_NAV_TOML.open("rb") as stream:
            config = tomllib.load(stream)

        rewards = config["rewards"]
        self.assertLess(rewards["body_wall_clearance"]["weight"], 0.0)
        self.assertLess(rewards["maze_body_contact"]["weight"], 0.0)
        self.assertEqual(rewards["wall_collision"]["params"]["topk_cells"], 3)
        self.assertEqual(config["rl_navigation"]["eval_command"][0], 0.55)
        self.assertEqual(config["rl_navigation"]["maze_lin_vel_x"], [0.16, 0.24])
        self.assertEqual(config["rl_navigation"]["slope_lin_vel_x"], [0.36, 0.48])
        self.assertEqual(config["rl_navigation"]["stairs_lin_vel_x"], [0.35, 0.47])
        self.assertEqual(config["rl_navigation"]["terrain_step_quantile"], 0.70)
        self.assertEqual(config["rl_navigation"]["terrain_slope_delta_threshold"], 0.020)
        self.assertEqual(
            config["rl_navigation"]["terrain_stair_second_diff_min_step_scale"],
            2.5,
        )
        self.assertLess(rewards["command_speed_overshoot"]["weight"], 0.0)
        self.assertLess(rewards["maze_contact_duration"]["weight"], 0.0)
        self.assertLessEqual(rewards["maze_body_contact"]["weight"], -3.0)
        self.assertLessEqual(rewards["persistent_wall_push"]["weight"], -7.5)
        self.assertEqual(
            rewards["air_time_variance_penalty"]["params"]["stair_relief"],
            0.90,
        )
        self.assertEqual(
            rewards["body_wall_clearance"]["params"]["stair_suppression"],
            0.98,
        )
        self.assertEqual(
            rewards["body_wall_clearance"]["params"]["topk_cells"],
            3,
        )
        self.assertGreaterEqual(
            rewards["feet_clearance"]["params"]["stair_target_extra_height"],
            0.045,
        )
        self.assertGreaterEqual(
            rewards["stair_step_commitment"]["params"]["target_clearance"],
            0.18,
        )


if __name__ == "__main__":
    unittest.main()
