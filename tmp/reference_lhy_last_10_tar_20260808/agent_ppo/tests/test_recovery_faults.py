from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from agent_ppo.recovery.env_adapter import (
    EnvironmentContractError,
    RecoveryEnvAdapter,
)
from agent_ppo.recovery.faults import (
    ActionFaultConfig,
    ActionFaultInjector,
    ObservationFaultConfig,
    ObservationFaultInjector,
    leg_joint_indices,
)


def test_action_faults_are_seeded_and_preserve_tensor_contract() -> None:
    config = ActionFaultConfig(
        scale_range=(0.7, 1.2),
        bias_range=(-0.1, 0.1),
        lowpass_alpha_range=(0.2, 0.8),
    )
    first = ActionFaultInjector(3, 12, device="cpu", seed=7, config=config)
    second = ActionFaultInjector(3, 12, device="cpu", seed=7, config=config)
    actions = torch.linspace(-1.0, 1.0, 36, dtype=torch.float64).reshape(3, 12)

    first_output = first.apply(actions)
    second_output = second.apply(actions)

    assert torch.equal(first_output, second_output)
    assert first_output.shape == actions.shape
    assert first_output.dtype == actions.dtype
    assert first_output.device == actions.device
    assert torch.isfinite(first_output).all()


def test_clean_action_fault_configuration_is_exact_identity() -> None:
    injector = ActionFaultInjector(2, 12, device="cpu", seed=1)
    actions = torch.randn(2, 12)

    assert torch.equal(injector.apply(actions), actions)
    assert torch.equal(injector.apply(actions + 1.0), actions + 1.0)


def test_fifo_delay_uses_current_action_on_initialization_and_resets_per_env() -> None:
    injector = ActionFaultInjector(
        2,
        12,
        device="cpu",
        seed=1,
        config=ActionFaultConfig(delay_frames_range=(2, 2)),
    )
    zero = torch.zeros(2, 12)
    one = torch.ones(2, 12)
    two = torch.full((2, 12), 2.0)

    assert torch.equal(injector.apply(zero), zero)
    assert torch.equal(injector.apply(one), zero)
    assert torch.equal(injector.apply(two), zero)

    injector.reset(torch.tensor([0]), initial_action=torch.full((1, 12), 9.0))
    output = injector.apply(torch.full((2, 12), 3.0))
    assert torch.equal(output[0], torch.full((12,), 9.0))
    assert torch.equal(output[1], torch.ones(12))


def test_single_leg_hold_has_three_joint_group_and_smooth_release() -> None:
    injector = ActionFaultInjector(
        1,
        12,
        device="cpu",
        seed=2,
        config=ActionFaultConfig(release_frames=2),
    )
    held = torch.zeros(1, 12)
    injector.apply(held)
    injector.start_leg_hold(torch.tensor([0]), leg="rear_right", frames=1, action=held)
    target = torch.ones(1, 12)

    during_hold = injector.apply(target)
    first_release = injector.apply(target)
    released = injector.apply(target)

    leg = leg_joint_indices("rear_right")
    other = [index for index in range(12) if index not in leg]
    assert leg == (9, 10, 11)
    assert torch.equal(during_hold[0, list(leg)], torch.zeros(3))
    assert torch.equal(during_hold[0, other], torch.ones(9))
    assert torch.all((first_release[0, list(leg)] > 0.0) & (first_release[0, list(leg)] < 1.0))
    assert torch.equal(released, target)


def test_observation_faults_are_seeded_actor_only_and_finite() -> None:
    config = ObservationFaultConfig(
        gravity_rotation_radians=(-0.2, 0.2),
        joint_position_bias_range=(-0.05, 0.05),
        height_dropout_probability=0.5,
    )
    first = ObservationFaultInjector(2, actor_obs_dim=301, device="cpu", seed=9, config=config)
    second = ObservationFaultInjector(2, actor_obs_dim=301, device="cpu", seed=9, config=config)
    actor = torch.randn(2, 301, dtype=torch.float64)
    actor[0, 0] = torch.nan
    critic = torch.randn(2, 316, dtype=torch.float64)

    first_result = first.apply(actor, critic)
    second_result = second.apply(actor, critic)

    assert torch.equal(first_result.actor_obs, second_result.actor_obs)
    assert torch.equal(first_result.critic_obs, critic)
    assert first_result.critic_obs.data_ptr() != critic.data_ptr()
    assert first_result.actor_obs.shape == actor.shape
    assert first_result.actor_obs.dtype == actor.dtype
    assert torch.isfinite(first_result.actor_obs).all()


def test_velocity_freeze_and_reset_are_per_environment() -> None:
    injector = ObservationFaultInjector(2, actor_obs_dim=301, device="cpu", seed=3)
    initial = torch.zeros(2, 301)
    initial[0, 21:33] = 4.0
    initial[1, 21:33] = 5.0
    critic = torch.zeros(2, 316)
    injector.start_velocity_freeze(torch.tensor([0, 1]), frames=2, actor_obs=initial)

    changed = initial.clone()
    changed[:, 21:33] = 9.0
    frozen = injector.apply(changed, critic).actor_obs
    assert torch.equal(frozen[0, 21:33], torch.full((12,), 4.0))
    assert torch.equal(frozen[1, 21:33], torch.full((12,), 5.0))

    injector.reset(torch.tensor([0]))
    partly_reset = injector.apply(changed, critic).actor_obs
    assert torch.equal(partly_reset[0, 21:33], torch.full((12,), 9.0))
    assert torch.equal(partly_reset[1, 21:33], torch.full((12,), 5.0))


def test_height_dropout_and_depth_blackout_or_duplication() -> None:
    actor = torch.ones(1, 301)
    critic = torch.ones(1, 316)
    height_injector = ObservationFaultInjector(
        1,
        actor_obs_dim=301,
        device="cpu",
        seed=1,
        config=ObservationFaultConfig(height_dropout_probability=1.0),
    )
    assert torch.equal(height_injector.apply(actor, critic).actor_obs[:, 45:301], torch.zeros(1, 256))

    blackout = ObservationFaultInjector(
        1,
        actor_obs_dim=301,
        device="cpu",
        seed=1,
        config=ObservationFaultConfig(depth_blackout_probability=1.0),
    )
    depth = torch.ones(1, 4, 5)
    assert torch.equal(blackout.apply(actor, critic, depth=depth).depth, torch.zeros_like(depth))

    duplicate = ObservationFaultInjector(
        1,
        actor_obs_dim=301,
        device="cpu",
        seed=1,
        config=ObservationFaultConfig(depth_duplicate_probability=1.0),
    )
    assert torch.equal(duplicate.apply(actor, critic, depth=depth).depth, depth)
    newer_depth = torch.full_like(depth, 2.0)
    assert torch.equal(duplicate.apply(actor, critic, depth=newer_depth).depth, depth)


def test_invalid_observation_layout_fails_closed() -> None:
    with pytest.raises(ValueError, match="301"):
        ObservationFaultInjector(
            1,
            actor_obs_dim=45,
            device="cpu",
            seed=1,
            config=ObservationFaultConfig(height_dropout_probability=0.1),
        )


class _TerminationManager:
    def __init__(self) -> None:
        self.time_outs = torch.tensor([False, True])
        self._terms = {
            "goal_reached": torch.tensor([True, False]),
            "fell": torch.tensor([False, False]),
        }

    def get_term(self, name: str) -> torch.Tensor:
        return self._terms[name]


def test_environment_adapter_probes_known_contract_and_unknown_terms_fail_closed() -> None:
    env = SimpleNamespace(
        num_envs=2,
        device=torch.device("cpu"),
        termination_manager=_TerminationManager(),
    )
    adapter = RecoveryEnvAdapter(env)
    actor = torch.zeros(2, 301)
    critic = torch.zeros(2, 316)

    adapter.validate_observations(actor, critic)
    success, failure, timeout = adapter.termination_masks(
        success_term="goal_reached",
        failure_terms=("fell",),
    )
    assert success.tolist() == [True, False]
    assert failure.tolist() == [False, False]
    assert timeout.tolist() == [False, True]

    with pytest.raises(EnvironmentContractError, match="unknown_term"):
        adapter.termination_masks(success_term="unknown_term", failure_terms=("fell",))
    with pytest.raises(EnvironmentContractError, match="num_envs"):
        RecoveryEnvAdapter(SimpleNamespace()).probe()


def test_environment_adapter_rejects_undocumented_observation_shapes() -> None:
    env = SimpleNamespace(
        num_envs=2,
        device=torch.device("cpu"),
        termination_manager=_TerminationManager(),
    )
    adapter = RecoveryEnvAdapter(env)

    with pytest.raises(EnvironmentContractError, match="policy observation"):
        adapter.validate_observations(torch.zeros(2, 300), torch.zeros(2, 316))


def test_fault_injectors_expose_fixed_critic_only_markov_state() -> None:
    action = ActionFaultInjector(
        2,
        12,
        device="cpu",
        seed=3,
        config=ActionFaultConfig(delay_frames_range=(0, 2)),
    )
    observation = ObservationFaultInjector(
        2,
        actor_obs_dim=301,
        device="cpu",
        seed=4,
    )

    before_action = action.privileged_state()
    before_observation = observation.privileged_state()
    action.apply(torch.zeros(2, 12))
    after_action = action.privileged_state()

    assert before_action.shape == (2, ActionFaultInjector.privileged_state_dim)
    assert before_observation.shape == (
        2,
        ObservationFaultInjector.privileged_state_dim,
    )
    assert ActionFaultInjector.privileged_state_dim == 52
    assert ObservationFaultInjector.privileged_state_dim == 15
    assert torch.isfinite(after_action).all()
    assert not torch.equal(before_action, after_action)


def test_episode_activation_masks_keep_clean_environments_exactly_clean() -> None:
    action = ActionFaultInjector(
        2,
        12,
        device="cpu",
        seed=11,
        config=ActionFaultConfig(scale_range=(0.5, 0.5), bias_range=(0.2, 0.2)),
    )
    observation = ObservationFaultInjector(
        2,
        actor_obs_dim=301,
        device="cpu",
        seed=12,
        config=ObservationFaultConfig(joint_position_bias_range=(0.3, 0.3)),
    )
    mask = torch.tensor([False, True])
    action.set_enabled_mask(mask)
    observation.set_enabled_mask(mask)
    actions = torch.ones(2, 12)
    actor = torch.zeros(2, 301)
    critic = torch.zeros(2, 316)

    action_output = action.apply(actions)
    observation_output = observation.apply(actor, critic).actor_obs

    torch.testing.assert_close(action_output[0], actions[0], rtol=0, atol=0)
    assert not torch.equal(action_output[1], actions[1])
    torch.testing.assert_close(observation_output[0], actor[0], rtol=0, atol=0)
    assert not torch.equal(observation_output[1], actor[1])
    assert torch.count_nonzero(action.privileged_state()[0]) == 0
    assert torch.count_nonzero(observation.privileged_state()[0]) == 0
