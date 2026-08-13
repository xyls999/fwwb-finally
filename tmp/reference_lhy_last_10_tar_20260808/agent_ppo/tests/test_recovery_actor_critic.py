from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from agent_ppo.model.recovery_actor_critic import RecoveryActorCritic


PROPRIO_DIM = 45
GEOMETRY_OBS_DIM = 8
GEOMETRY_LATENT_DIM = 32
NOMINAL_ACTION_DIM = 12
TRACKING_ERROR_DIM = 12
RECOVERY_INPUT_DIM = 101
RAW_ACTION_DIM = 16
CRITIC_OBS_DIM = 23


def _make_nominal_modules() -> tuple[nn.Module, nn.Module]:
    encoder = nn.Sequential(
        nn.Linear(GEOMETRY_OBS_DIM, GEOMETRY_LATENT_DIM),
        nn.Tanh(),
    )
    actor = nn.Sequential(
        nn.Linear(PROPRIO_DIM + GEOMETRY_LATENT_DIM, 48),
        nn.ELU(),
        nn.Linear(48, NOMINAL_ACTION_DIM),
    )
    return encoder, actor


def _make_model() -> RecoveryActorCritic:
    torch.manual_seed(7)
    encoder, actor = _make_nominal_modules()
    return RecoveryActorCritic(
        nominal_geometry_encoder=encoder,
        nominal_actor=actor,
        num_critic_obs=CRITIC_OBS_DIM,
        num_proprio=PROPRIO_DIM,
        num_geometry_latent=GEOMETRY_LATENT_DIM,
        num_nominal_actions=NOMINAL_ACTION_DIM,
        num_tracking_errors=TRACKING_ERROR_DIM,
        num_policy_actions=RAW_ACTION_DIM,
        lstm_hidden_size=64,
        lstm_num_layers=2,
        actor_hidden_dims=(96, 64),
        critic_hidden_dims=(64, 32),
        init_noise_std=0.4,
    )


def _features(model: RecoveryActorCritic, *leading: int) -> torch.Tensor:
    return model.build_recovery_features(
        proprio=torch.randn(*leading, PROPRIO_DIM),
        geometry_latent=torch.randn(*leading, GEOMETRY_LATENT_DIM),
        nominal_requested=torch.randn(*leading, NOMINAL_ACTION_DIM),
        tracking_error=torch.randn(*leading, TRACKING_ERROR_DIM),
    )


def test_single_step_actor_distribution_and_privileged_critic_shapes() -> None:
    model = _make_model()
    features = _features(model, 3)

    raw_action = model.act(features)
    value = model.evaluate(torch.randn(3, CRITIC_OBS_DIM))
    hidden = model.get_hidden_states()

    assert features.shape == (3, RECOVERY_INPUT_DIM)
    assert raw_action.shape == (3, RAW_ACTION_DIM)
    assert model.action_mean.shape == (3, RAW_ACTION_DIM)
    assert model.action_std.shape == (3, RAW_ACTION_DIM)
    assert model.get_actions_log_prob(raw_action).shape == (3,)
    assert model.entropy.shape == (3,)
    assert value.shape == (3, 1)
    assert hidden is not None
    assert hidden[0].shape == (2, 3, 64)
    assert hidden[1].shape == (2, 3, 64)


def test_clean_start_mean_has_zero_residual_closed_gate_and_open_scales() -> None:
    model = _make_model()

    mean = model.act_inference(_features(model, 4))

    torch.testing.assert_close(mean[:, :12], torch.zeros(4, 12))
    assert torch.all(torch.sigmoid(mean[:, 12]) <= 0.01 + 1.0e-7)
    assert torch.all(torch.sigmoid(mean[:, 13:]) >= 0.99 - 1.0e-7)


def test_reset_zeros_only_done_environment_online_states() -> None:
    model = _make_model()
    model.act(_features(model, 3))
    before = model.get_hidden_states()
    assert before is not None

    model.reset(torch.tensor([False, True, False]))
    after = model.get_hidden_states()
    assert after is not None

    torch.testing.assert_close(after[0][:, 0], before[0][:, 0])
    torch.testing.assert_close(after[1][:, 2], before[1][:, 2])
    torch.testing.assert_close(after[0][:, 1], torch.zeros_like(after[0][:, 1]))
    torch.testing.assert_close(after[1][:, 1], torch.zeros_like(after[1][:, 1]))


def test_forward_sequence_is_pure_and_resets_before_episode_start() -> None:
    model = _make_model()
    model.act(_features(model, 2))
    online_before = model.get_hidden_states()
    assert online_before is not None

    sequence = _features(model, 5, 2)
    initial = (
        torch.randn(2, 2, 64),
        torch.randn(2, 2, 64),
    )
    episode_starts = torch.zeros(5, 2, dtype=torch.bool)
    episode_starts[2] = True

    output = model.forward_sequence(sequence, initial, episode_starts)
    suffix = model.forward_sequence(
        sequence[2:],
        model.initial_hidden_state(batch_size=2, reference=sequence),
    )
    online_after = model.get_hidden_states()

    assert output.mean.shape == (5, 2, RAW_ACTION_DIM)
    assert output.std.shape == (5, 2, RAW_ACTION_DIM)
    assert output.final_hidden_state[0].shape == (2, 2, 64)
    torch.testing.assert_close(output.mean[2:], suffix.mean)
    assert online_after is not None
    torch.testing.assert_close(online_after[0], online_before[0])
    torch.testing.assert_close(online_after[1], online_before[1])


def test_sequence_action_evaluation_returns_task4_dict_without_state_mutation() -> None:
    model = _make_model()
    model.act(_features(model, 3))
    online_before = model.get_hidden_states()
    assert online_before is not None
    sequence = _features(model, 4, 3)
    critic_observations = torch.randn(4, 3, CRITIC_OBS_DIM)
    initial = model.initial_hidden_state(batch_size=3, reference=sequence)
    raw_actions = torch.randn(4, 3, RAW_ACTION_DIM)
    episode_starts = torch.zeros(4, 3, 1, dtype=torch.bool)
    episode_starts[2, 1] = True

    evaluation = model.evaluate_actions_sequence(
        sequence,
        critic_observations,
        raw_actions,
        initial,
        episode_starts,
    )
    online_after = model.get_hidden_states()

    assert set(evaluation) == {
        "log_prob",
        "entropy",
        "values",
        "mean",
        "std",
        "final_hidden_state",
    }
    assert evaluation["log_prob"].shape == (4, 3, 1)
    assert evaluation["entropy"].shape == (4, 3, 1)
    assert evaluation["values"].shape == (4, 3, 1)
    assert evaluation["mean"].shape == (4, 3, RAW_ACTION_DIM)
    assert evaluation["std"].shape == (4, 3, RAW_ACTION_DIM)
    assert evaluation["final_hidden_state"][0].shape == (2, 3, 64)
    assert online_after is not None
    torch.testing.assert_close(online_after[0], online_before[0])
    torch.testing.assert_close(online_after[1], online_before[1])


def test_privileged_critic_is_feed_forward_and_independent_from_actor_state() -> None:
    model = _make_model()
    critic_obs = torch.randn(5, 2, CRITIC_OBS_DIM)

    value_before = model.evaluate(critic_obs)
    model.act(_features(model, 2))
    value_after = model.evaluate(critic_obs)

    assert value_before.shape == (5, 2, 1)
    torch.testing.assert_close(value_after, value_before)
    actor_parameter_ids = {
        id(parameter)
        for module in (model.recovery_lstm, model.actor_trunk, model.actor_head)
        for parameter in module.parameters()
    }
    critic_parameter_ids = {id(parameter) for parameter in model.critic.parameters()}
    assert actor_parameter_ids.isdisjoint(critic_parameter_ids)


def test_nominal_modules_stay_frozen_and_eval_but_allow_input_gradients() -> None:
    model = _make_model()
    model.train()

    assert not model.nominal_geometry_encoder.training
    assert not model.nominal_actor.training
    assert all(not parameter.requires_grad for parameter in model.nominal_parameters())

    geometry_observation = torch.randn(3, GEOMETRY_OBS_DIM, requires_grad=True)
    proprio = torch.randn(3, PROPRIO_DIM, requires_grad=True)
    geometry_latent = model.encode_nominal_geometry(geometry_observation)
    nominal_requested = model.compute_nominal_requested(proprio, geometry_latent)
    nominal_requested.square().sum().backward()

    assert geometry_observation.grad is not None
    assert torch.count_nonzero(geometry_observation.grad) > 0
    assert proprio.grad is not None
    assert torch.count_nonzero(proprio.grad) > 0
    assert all(parameter.grad is None for parameter in model.nominal_parameters())


def test_backward_updates_only_recovery_and_critic_not_nominal_parameters() -> None:
    model = _make_model()
    sequence = _features(model, 3, 2)
    output = model.forward_sequence(
        sequence,
        model.initial_hidden_state(batch_size=2, reference=sequence),
    )
    value = model.evaluate(torch.randn(3, 2, CRITIC_OBS_DIM))

    (output.mean.sum() + value.sum()).backward()

    assert all(parameter.grad is None for parameter in model.nominal_parameters())
    assert model.actor_head.weight.grad is not None
    assert torch.count_nonzero(model.actor_head.weight.grad) > 0
    critic_grads = [parameter.grad for parameter in model.critic.parameters()]
    assert all(gradient is not None for gradient in critic_grads)
    assert any(torch.count_nonzero(gradient) > 0 for gradient in critic_grads)


def test_feature_builder_rejects_wrong_component_dimension() -> None:
    model = _make_model()

    with pytest.raises(ValueError, match="tracking_error"):
        model.build_recovery_features(
            proprio=torch.randn(2, PROPRIO_DIM),
            geometry_latent=torch.randn(2, GEOMETRY_LATENT_DIM),
            nominal_requested=torch.randn(2, NOMINAL_ACTION_DIM),
            tracking_error=torch.randn(2, TRACKING_ERROR_DIM - 1),
        )


def test_log_std_initializes_to_requested_noise() -> None:
    model = _make_model()

    expected = torch.full((RAW_ACTION_DIM,), math.log(0.4))
    torch.testing.assert_close(model.log_std.detach(), expected)
