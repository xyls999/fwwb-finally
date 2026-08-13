import copy
import math
import pathlib
import tempfile
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from agent_ppo.algorithm.algorithm_lbc import AlgorithmLBC
from agent_ppo.workflow.lbc_workflow import (
    _lbc_step,
    _step_cosine_scheduler_monotonic,
)


class _DummyVision(nn.Module):
    def __init__(self, proprio_dim=3, depth_dim=4, hidden_dim=5, latent_dim=3):
        super().__init__()
        self.rnn = nn.LSTM(proprio_dim + depth_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, latent_dim)
        self._hidden_state = None
        self.forward_calls = 0

    def _features(self, depth_image, proprio):
        return torch.cat((depth_image.flatten(1), proprio), dim=-1)

    def forward(self, depth_image, proprio, masks=None):
        self.forward_calls += 1
        features = self._features(depth_image, proprio)
        batch = features.shape[0]
        if self._hidden_state is None or self._hidden_state[0].shape[1] != batch:
            self.reset_hidden_state(batch, features.device)
        if masks is not None:
            reset = ~masks.bool()
            self._hidden_state = tuple(
                state * (~reset).to(state.dtype).view(1, -1, 1)
                for state in self._hidden_state
            )
        output, hidden = self.rnn(features.unsqueeze(1), self._hidden_state)
        self._hidden_state = tuple(state.detach() for state in hidden)
        return F.normalize(self.output(output[:, 0]), dim=-1)

    def forward_sequence(self, depth_images, proprio, dones=None, hidden_state=None):
        batch, steps = proprio.shape[:2]
        if hidden_state is None:
            hidden_state = (
                proprio.new_zeros(1, batch, self.rnn.hidden_size),
                proprio.new_zeros(1, batch, self.rnn.hidden_size),
            )
        outputs = []
        hidden = hidden_state
        for step in range(steps):
            if step > 0 and dones is not None:
                keep = (~dones[:, step - 1]).to(proprio.dtype).view(1, -1, 1)
                hidden = tuple(state * keep for state in hidden)
            features = self._features(depth_images[:, step], proprio[:, step])
            output, hidden = self.rnn(features.unsqueeze(1), hidden)
            outputs.append(self.output(output[:, 0]))
        return F.normalize(torch.stack(outputs, dim=1), dim=-1), tuple(
            state.detach() for state in hidden
        )

    def reset_hidden_state(self, batch_size=None, device=None, dtype=None):
        if batch_size is None:
            self._hidden_state = None
            return
        dtype = dtype or next(self.parameters()).dtype
        self._hidden_state = (
            torch.zeros(1, batch_size, self.rnn.hidden_size, device=device, dtype=dtype),
            torch.zeros(1, batch_size, self.rnn.hidden_size, device=device, dtype=dtype),
        )

    def reset_hidden_state_for_envs(self, env_ids):
        if self._hidden_state is not None:
            for state in self._hidden_state:
                state[:, env_ids] = 0.0

    def get_hidden_state(self):
        return self._hidden_state

    def set_hidden_state(self, hidden_state):
        self._hidden_state = hidden_state


class _Teacher(nn.Module):
    def __init__(self, scan_dim=2, latent_dim=3):
        super().__init__()
        self.linear = nn.Linear(scan_dim, latent_dim)

    def forward(self, scan):
        return F.normalize(self.linear(scan), dim=-1)


class _InfiniteGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value.detach().new_tensor(1.0)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.new_full((), float("inf"))


def _make_algorithm(seed=1):
    torch.manual_seed(seed)
    vision = _DummyVision()
    teacher = _Teacher()
    actor = nn.Sequential(nn.Linear(3 + 3 + 1, 2))
    return AlgorithmLBC(
        vision_encoder=vision,
        teacher_encoder=teacher,
        teacher_actor=actor,
        device="cpu",
        learning_rate=1.0e-3,
        latent_dim=3,
        max_grad_norm=1.0,
        proprio_dim=3,
        scan_dim=2,
        goal_dim=1,
        depth_shape=(2, 2, 1),
    )


def _observations(batch=2, steps=None):
    shape = (batch, 3 + 2 + 1 + 4) if steps is None else (batch, steps, 10)
    obs = torch.randn(*shape)
    obs[..., -4:] = torch.sigmoid(obs[..., -4:])
    return obs


def _make_wall_algorithm(seed=3):
    torch.manual_seed(seed)
    vision = _DummyVision()
    teacher = _Teacher(scan_dim=256)
    actor = nn.Sequential(nn.Linear(3 + 3 + 1, 2))
    return AlgorithmLBC(
        vision_encoder=vision,
        teacher_encoder=teacher,
        teacher_actor=actor,
        device="cpu",
        learning_rate=1.0e-3,
        latent_dim=3,
        max_grad_norm=1.0,
        proprio_dim=3,
        scan_dim=256,
        goal_dim=1,
        depth_shape=(2, 2, 1),
    )


def _wall_observations(batch=2, steps=None):
    obs_dim = 3 + 256 + 1 + 4
    shape = (batch, obs_dim) if steps is None else (batch, steps, obs_dim)
    obs = torch.randn(*shape)
    obs[..., 3 : 3 + 256] = 0.0
    obs[..., -4:] = torch.sigmoid(obs[..., -4:])
    return obs


def _loss_dict(loss):
    zero = loss.detach().new_zeros(())
    latent = loss.detach().new_tensor([[1.0, 0.0, 0.0]])
    actions = loss.detach().new_zeros(1, 2)
    return {
        "loss": loss,
        "mse_loss": zero,
        "l2_distance": zero,
        "action_mse_loss": zero,
        "cosine_loss": zero,
        "temporal_loss": zero,
        "action_bound_loss": zero,
        "action_slew_loss": zero,
        "teacher_latent": latent,
        "student_latent": latent,
        "teacher_actions": actions,
        "student_actions": actions,
    }


class _FakeAgent:
    device = "cpu"

    def __init__(self):
        self.learn_calls = 0

    def learn(self, list_sample_data=None):
        self.learn_calls += 1

    @staticmethod
    def _postprocess_lbc_actions(actions):
        return torch.where(
            torch.isfinite(actions), actions, torch.zeros_like(actions)
        ).clamp(-6.0, 6.0)


class _FakeEnv:
    def __init__(self, next_obs):
        self.next_obs = next_obs
        self.actions = None

    def step(self, actions):
        self.actions = actions
        batch = actions.shape[0]
        return (
            1,
            self.next_obs,
            torch.ones(batch),
            torch.zeros(batch, dtype=torch.bool),
            torch.zeros(batch, dtype=torch.bool),
            ({}, None),
        )


class AlgorithmLBCTests(unittest.TestCase):
    def test_wall_corner_has_larger_bounded_weight_than_open_and_one_side(self):
        algorithm = _make_wall_algorithm()
        algorithm.configure_distillation_losses(
            wall_sample_weight=2.0,
            wall_obstacle_threshold=-0.30,
            wall_temperature=0.12,
        )
        scans = torch.zeros(3, 256)
        grids = scans.reshape(3, 16, 16)
        grids[1, 3:8, 0:6] = -1.0
        grids[2, 3:14, 0:6] = -1.0

        weights, risks = algorithm._wall_sample_weights(scans)

        self.assertEqual(weights[0].item(), 1.0)
        self.assertGreater(weights[1].item(), weights[0].item())
        self.assertGreater(weights[2].item(), weights[1].item())
        self.assertGreater(risks[2].item(), risks[1].item())
        self.assertLessEqual(weights.max().item(), 3.0)

    def test_wall_risk_is_continuous_before_hard_threshold(self):
        algorithm = _make_wall_algorithm()
        algorithm.configure_distillation_losses(
            wall_sample_weight=2.0,
            wall_obstacle_threshold=-0.30,
            wall_temperature=0.12,
        )
        scans = torch.zeros(3, 256)
        grids = scans.reshape(3, 16, 16)
        # Keep the same obstacle footprint while moving it through the old
        # hard threshold.  A frame just above -0.30 must still receive a
        # non-zero risk so the student is trained before it actually brushes
        # the wall.
        grids[1, 3:14, 0:10] = -0.25
        grids[2, 3:14, 0:10] = -0.45
        weights, risks = algorithm._wall_sample_weights(scans)
        self.assertGreater(risks[1].item(), 0.0)
        self.assertGreater(risks[2].item(), risks[1].item())
        self.assertGreater(weights[1].item(), 1.0)

    def test_wall_weighted_step_and_sequence_losses_are_finite_and_trainable(self):
        algorithm = _make_wall_algorithm()
        algorithm.configure_distillation_losses(
            action_weight=1.0,
            cosine_weight=0.1,
            temporal_weight=0.1,
            action_slew_weight=0.1,
            latent_smooth_l1_beta=1.0,
            wall_sample_weight=2.0,
            wall_obstacle_threshold=-0.30,
            wall_temperature=0.12,
        )
        obs = _wall_observations(batch=2)
        wall_scan = torch.zeros(16, 16)
        wall_scan[3:14, 0:6] = -1.0
        obs[1, 3 : 3 + 256] = wall_scan.reshape(-1)
        step_loss = algorithm.compute_latent_loss(obs)
        self.assertTrue(torch.isfinite(step_loss["loss"]))
        self.assertGreater(step_loss["wall_weight_max"].item(), 1.0)
        step_loss["loss"].backward()
        step_grads = [
            parameter.grad
            for parameter in algorithm.vision_encoder.parameters()
            if parameter.grad is not None
        ]
        self.assertTrue(step_grads)
        self.assertTrue(all(torch.isfinite(grad).all() for grad in step_grads))
        self.assertGreater(sum(grad.abs().sum().item() for grad in step_grads), 0.0)

        algorithm.optimizer.zero_grad(set_to_none=True)
        sequence = _wall_observations(batch=2, steps=3)
        sequence[1, :, 3 : 3 + 256] = wall_scan.reshape(1, -1)
        sequence_loss = algorithm.compute_sequence_loss(
            sequence, torch.zeros(2, 3, dtype=torch.bool)
        )
        self.assertTrue(torch.isfinite(sequence_loss["loss"]))
        self.assertGreater(sequence_loss["wall_risk_max"].item(), 0.0)
        sequence_loss["loss"].backward()
        sequence_grads = [
            parameter.grad
            for parameter in algorithm.vision_encoder.parameters()
            if parameter.grad is not None
        ]
        self.assertTrue(sequence_grads)
        self.assertTrue(all(torch.isfinite(grad).all() for grad in sequence_grads))
        self.assertGreater(
            sum(grad.abs().sum().item() for grad in sequence_grads), 0.0
        )

    def test_student_input_dropout_masks_only_encoder_copy(self):
        algorithm = _make_algorithm()
        algorithm.proprio_dim = 45
        algorithm.configure_student_input_dropout(1.0, 1.0)
        algorithm.set_student_input_dropout_scale(1.0)
        proprio = torch.randn(3, 45)
        original = proprio.clone()

        student = algorithm._student_encoder_proprio(proprio)
        self.assertTrue(torch.equal(student[:, 6:9], torch.zeros(3, 3)))
        self.assertTrue(torch.equal(student[:, 33:45], torch.zeros(3, 12)))
        self.assertTrue(torch.equal(proprio, original))
        self.assertTrue(torch.equal(student[:, :6], proprio[:, :6]))

        algorithm.eval_mode()
        self.assertTrue(torch.equal(algorithm._student_encoder_proprio(proprio), proprio))

    def test_latent_smooth_l1_keeps_raw_mse_metric(self):
        algorithm = _make_algorithm()
        algorithm.latent_smooth_l1_beta = 1.0
        loss = algorithm.compute_latent_loss(_observations())
        expected = F.smooth_l1_loss(
            loss["student_latent"],
            loss["teacher_latent"],
            beta=1.0,
            reduction="none",
        ).sum(dim=-1).mean()
        self.assertTrue(torch.allclose(loss["latent_loss"], expected))
        self.assertGreaterEqual(loss["mse_loss"].item(), 0.0)

    def test_hard_mining_uses_current_disagreement(self):
        algorithm = _make_algorithm()
        algorithm.hard_sample_weight = 1.0
        student = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
        teacher = torch.zeros_like(student)
        self.assertAlmostEqual(
            algorithm._weighted_action_mse(student, teacher).item(), 4.6, places=6
        )

    def test_wall_and_hard_action_weights_do_not_multiply(self):
        algorithm = _make_algorithm()
        algorithm.hard_sample_weight = 1.5
        student = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
        teacher = torch.zeros_like(student)
        wall_weights = torch.tensor([1.0, 1.0, 1.0, 3.0])
        self.assertAlmostEqual(
            algorithm._weighted_action_mse(
                student, teacher, sample_weights=wall_weights
            ).item(),
            32.0 / 6.0,
            places=6,
        )

    def test_teacher_aware_bound_is_zero_for_exact_imitation(self):
        algorithm = _make_algorithm()
        algorithm.action_soft_limit = 2.5
        algorithm.action_teacher_margin = 0.1
        teacher = torch.full((4, 2), 3.0)
        self.assertEqual(algorithm._action_bound_loss(teacher, teacher).item(), 0.0)

    def test_nonfinite_loss_and_gradient_do_not_update_parameters(self):
        for make_loss in (
            lambda parameter: parameter.sum() * float("nan"),
            lambda parameter: _InfiniteGradient.apply(parameter.sum()),
        ):
            algorithm = _make_algorithm()
            parameter = next(algorithm.vision_encoder.parameters())
            before = [item.detach().clone() for item in algorithm.vision_encoder.parameters()]
            metrics = algorithm._apply_latent_update(_loss_dict(make_loss(parameter)))
            self.assertEqual(metrics["update_applied"], 0.0)
            self.assertEqual(algorithm.total_steps, 0)
            for old, new in zip(before, algorithm.vision_encoder.parameters()):
                self.assertTrue(torch.equal(old, new.detach()))

    def test_collect_only_advances_hidden_without_optimizer_step(self):
        algorithm = _make_algorithm()
        before = [item.detach().clone() for item in algorithm.vision_encoder.parameters()]
        teacher, student, metrics = algorithm.collect_teacher_student_step(
            _observations()
        )
        self.assertEqual(teacher.shape, student.shape)
        self.assertEqual(metrics["update_applied"], 0.0)
        self.assertEqual(metrics["nonfinite_update_skipped"], 0.0)
        self.assertEqual(algorithm.total_steps, 0)
        self.assertIsNotNone(algorithm.vision_encoder.get_hidden_state())
        for old, new in zip(before, algorithm.vision_encoder.parameters()):
            self.assertTrue(torch.equal(old, new.detach()))

    def test_collect_only_rollout_finishes_before_any_optimizer_step(self):
        algorithm = _make_algorithm()
        agent = _FakeAgent()
        obs = _observations()
        env = _FakeEnv(obs.clone())
        before = [item.detach().clone() for item in algorithm.vision_encoder.parameters()]
        next_obs, metrics, dones, rollout = _lbc_step(
            env,
            agent,
            algorithm,
            obs,
            dagger_training=True,
            student_drive_ratio=0.0,
            collect_only=True,
        )
        self.assertEqual(algorithm.total_steps, 0)
        self.assertEqual(agent.learn_calls, 0)
        self.assertTrue(torch.isfinite(env.actions).all())
        self.assertTrue(torch.equal(next_obs, obs))
        self.assertFalse(dones.any())
        for old, new in zip(before, algorithm.vision_encoder.parameters()):
            self.assertTrue(torch.equal(old, new.detach()))

    def test_online_dagger_step_updates_once_without_double_forward(self):
        algorithm = _make_algorithm()
        agent = _FakeAgent()
        obs = _observations()
        env = _FakeEnv(obs.clone())

        _next_obs, metrics, _dones, _rollout = _lbc_step(
            env,
            agent,
            algorithm,
            obs,
            dagger_training=True,
            student_drive_ratio=0.0,
            collect_only=False,
        )
        self.assertEqual(algorithm.total_steps, 1)
        self.assertEqual(metrics["update_applied"], 1.0)
        self.assertEqual(agent.learn_calls, 1)
        self.assertEqual(algorithm.vision_encoder.forward_calls, 1)
        self.assertTrue(torch.isfinite(env.actions).all())

    def test_burn_in_update_does_not_touch_live_hidden_and_rebuild_masks_done(self):
        algorithm = _make_algorithm()
        algorithm.vision_encoder.reset_hidden_state(2, "cpu")
        live_before = tuple(
            state.clone() for state in algorithm.vision_encoder.get_hidden_state()
        )
        obs = _observations(batch=2, steps=5)
        dones = torch.zeros(2, 5, dtype=torch.bool)
        dones[0, 1] = True
        metrics = algorithm.update_sequence_window(obs, dones, burn_steps=2)
        self.assertEqual(metrics["update_applied"], 1.0)
        for old, new in zip(live_before, algorithm.vision_encoder.get_hidden_state()):
            self.assertTrue(torch.equal(old, new))

        dones[1, -1] = True
        algorithm.rebuild_student_rollout_state(obs, dones)
        hidden = algorithm.vision_encoder.get_hidden_state()
        self.assertTrue(torch.equal(hidden[0][:, 1], torch.zeros_like(hidden[0][:, 1])))
        self.assertTrue(torch.equal(hidden[1][:, 1], torch.zeros_like(hidden[1][:, 1])))

    def test_rebuild_zeros_environment_with_nonfinite_history(self):
        algorithm = _make_algorithm()
        obs = _observations(batch=2, steps=5)
        dones = torch.zeros(2, 5, dtype=torch.bool)
        obs[0, -1, -1] = float("nan")

        algorithm.rebuild_student_rollout_state(obs, dones)
        hidden = algorithm.vision_encoder.get_hidden_state()
        for state in hidden:
            self.assertTrue(torch.isfinite(state).all())
            self.assertTrue(torch.equal(state[:, 0], torch.zeros_like(state[:, 0])))
        self.assertFalse(
            torch.equal(hidden[0][:, 1], torch.zeros_like(hidden[0][:, 1]))
        )

    def test_checkpoint_roundtrip_includes_optimizer_and_scheduler(self):
        algorithm = _make_algorithm()
        obs = _observations()
        algorithm.update(obs)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            algorithm.optimizer, T_max=10, eta_min=1.0e-5
        )
        algorithm.attach_lr_scheduler(scheduler)
        algorithm.update(obs)
        scheduler.step()
        algorithm.current_iteration = 3

        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "model.pkl"
            algorithm.save(str(path))
            restored = _make_algorithm(seed=99)
            loaded = restored.load(
                str(path), expected_format="lbc_loco", load_optimizer=True
            )

        for key, value in algorithm.vision_encoder.state_dict().items():
            self.assertTrue(torch.equal(value, restored.vision_encoder.state_dict()[key]))
        self.assertEqual(restored.current_iteration, 3)
        self.assertEqual(restored.total_steps, algorithm.total_steps)
        self.assertEqual(restored.pending_lr_scheduler_state, scheduler.state_dict())
        self.assertEqual(loaded["format"], "lbc_loco")
        self.assertEqual(
            restored.optimizer.param_groups[0]["lr"],
            algorithm.optimizer.param_groups[0]["lr"],
        )

    def test_fresh_teacher_load_does_not_restore_student_or_optimizer(self):
        source = _make_algorithm(seed=7)
        source.update(_observations())
        fresh = _make_algorithm(seed=19)
        student_before = copy.deepcopy(fresh.vision_encoder.state_dict())

        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "model.pkl"
            source.save(str(path))
            fresh.load_teacher_from_lbc_ckpt(str(path))

        for key, value in student_before.items():
            self.assertTrue(torch.equal(value, fresh.vision_encoder.state_dict()[key]))
        for key, value in source.teacher_actor.state_dict().items():
            self.assertTrue(torch.equal(value, fresh.teacher_actor.state_dict()[key]))
        self.assertFalse(fresh.student_checkpoint_loaded)
        self.assertEqual(fresh.total_steps, 0)

    def test_cosine_scheduler_stays_at_floor_after_horizon(self):
        parameter = nn.Parameter(torch.tensor(1.0))
        optimizer = torch.optim.Adam([parameter], lr=1.0e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=2, eta_min=1.0e-5
        )

        optimizer.step()
        self.assertTrue(_step_cosine_scheduler_monotonic(scheduler))
        optimizer.step()
        self.assertTrue(_step_cosine_scheduler_monotonic(scheduler))
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 1.0e-5)
        for _ in range(4):
            self.assertFalse(_step_cosine_scheduler_monotonic(scheduler))
            self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 1.0e-5)
        self.assertEqual(scheduler.last_epoch, scheduler.T_max)


if __name__ == "__main__":
    unittest.main()
