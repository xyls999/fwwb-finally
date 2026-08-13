from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from agent_ppo.algorithm.algorithm_recovery_ppo import AlgorithmRecoveryPPO
from agent_ppo.model.recovery_actor_critic import RecoveryActorCritic
from agent_ppo.recovery.controller import RecoveryPolicyController
from agent_ppo.recovery.faults import (
    ActionFaultConfig,
    ActionFaultInjector,
    ObservationFaultInjector,
)
from agent_ppo.recovery.curriculum import RecoveryCurriculum
from agent_ppo.workflow.recovery_workflow import (
    CurriculumMetricWindow,
    _learn_recovery_stage,
    _sample_fault_family_masks,
    recovery_intervention_penalty,
    collect_recovery_rollout,
)


class GeometryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(256, 32)

    def forward(self, scan):
        return self.linear(scan)


class NominalActor(nn.Module):
    def forward(self, actor_input):
        return actor_input[..., 6:9].repeat_interleave(4, dim=-1)


class FakeEnvironment:
    def __init__(self, num_envs=2):
        self.num_envs = num_envs
        self.device = torch.device("cpu")
        self.actions = []
        self.step_index = 0

    def step(self, action):
        self.actions.append(action.detach().clone())
        self.step_index += 1
        obs = torch.zeros(self.num_envs, 301)
        obs[:, 6:9] = torch.tensor([0.6, -0.2, 0.1])
        obs[:, 33:45] = action
        critic = torch.zeros(self.num_envs, 316)
        rewards = torch.ones(self.num_envs)
        terminated = torch.tensor([self.step_index == 2, False])
        truncated = torch.zeros(self.num_envs, dtype=torch.bool)
        infos = {"time_outs": torch.zeros(self.num_envs)}
        return self.step_index, obs, rewards, terminated, truncated, (infos, critic)


class TimeoutEnvironment(FakeEnvironment):
    def __init__(self, *, include_final_critic=True):
        super().__init__()
        self.include_final_critic = include_final_critic

    def step(self, action):
        data = super().step(action)
        step, obs, rewards, _, _, (infos, critic) = data
        terminated = torch.zeros(self.num_envs, dtype=torch.bool)
        truncated = torch.tensor([step == 1, False])
        if self.include_final_critic and truncated.any():
            infos["final_critic_observation"] = torch.full((self.num_envs, 316), 0.5)
        return step, obs, rewards, terminated, truncated, (infos, critic)


def _agent(num_envs=2):
    model = RecoveryActorCritic(
        GeometryEncoder(),
        NominalActor(),
        num_critic_obs=383,
        init_noise_std=0.05,
    )
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-4
    )
    algorithm = AlgorithmRecoveryPPO(
        model,
        optimizer,
        device=torch.device("cpu"),
        num_mini_batches=1,
        num_learning_epochs=1,
    )
    algorithm.init_storage(
        num_envs,
        3,
        actor_obs_shape=(101,),
        critic_obs_shape=(383,),
        policy_action_shape=(16,),
    )
    controller = RecoveryPolicyController(
        model,
        residual_limit=0.2,
        action_bounds=(-1.0, 1.0),
    )
    return SimpleNamespace(
        device=torch.device("cpu"),
        num_envs=num_envs,
        num_steps_per_env=3,
        num_env_critic_obs=316,
        recovery_controller=controller,
        algorithm=algorithm,
    )


def _observations(num_envs=2):
    obs = torch.zeros(num_envs, 301)
    obs[:, 6:9] = torch.tensor([0.6, -0.2, 0.1])
    return obs, torch.zeros(num_envs, 316)


def test_collection_stores_raw16_and_steps_environment_with_faulted12():
    agent = _agent()
    env = FakeEnvironment()
    action_fault = ActionFaultInjector(2, 12, device="cpu", seed=1)
    observation_fault = ObservationFaultInjector(
        2, actor_obs_dim=301, device="cpu", seed=2
    )
    obs, critic = _observations()

    result = collect_recovery_rollout(
        env,
        agent,
        agent.algorithm.storage,
        obs,
        critic,
        action_fault=action_fault,
        observation_fault=observation_fault,
    )

    assert agent.algorithm.storage.actions.shape == (3, 2, 16)
    assert agent.algorithm.storage.observations.shape == (3, 2, 101)
    assert agent.algorithm.storage.privileged_observations.shape == (3, 2, 383)
    assert len(env.actions) == 3
    assert all(action.shape == (2, 12) for action in env.actions)
    assert result.executed_action.shape == (2, 12)
    assert torch.isfinite(agent.algorithm.storage.returns).all()
    assert result.completed_episodes == 1
    assert result.timeout_completions == 0
    assert result.completion_rate == 0.0


def test_clean_bypass_sends_exact_two_pass_nominal_action():
    agent = _agent()
    env = FakeEnvironment()
    obs, critic = _observations()

    collect_recovery_rollout(
        env,
        agent,
        agent.algorithm.storage,
        obs,
        critic,
        recovery_enabled=False,
    )

    expected = obs[:, 6:9].repeat_interleave(4, dim=-1)
    torch.testing.assert_close(env.actions[0], expected, rtol=0, atol=0)


def test_done_environment_resets_recurrent_state_before_next_action():
    agent = _agent()
    env = FakeEnvironment()
    obs, critic = _observations()

    collect_recovery_rollout(
        env, agent, agent.algorithm.storage, obs, critic, recovery_enabled=False
    )

    # Step 2 terminates env 0; the pre-action state stored for step 3 is reset.
    assert torch.count_nonzero(agent.algorithm.storage.actor_hidden_h[2, :, 0]) == 0
    assert torch.count_nonzero(agent.algorithm.storage.actor_hidden_c[2, :, 0]) == 0


def test_tracking_error_uses_previous_issued_action_not_hidden_fault_output():
    agent = _agent()
    env = FakeEnvironment()
    fault = ActionFaultInjector(
        2,
        12,
        device="cpu",
        seed=7,
        config=ActionFaultConfig(
            delay_frames_range=(0, 0),
            scale_range=(1.0, 1.0),
            bias_range=(0.1, 0.1),
            lowpass_alpha_range=(1.0, 1.0),
        ),
    )
    obs, critic = _observations()

    result = collect_recovery_rollout(
        env, agent, agent.algorithm.storage, obs, critic, action_fault=fault
    )

    # Recovery feature tail is tracking error.  The policy knows the issued
    # target, not the actuator-faulted value sent to the simulated plant.
    issued_first = env.actions[0] - 0.1
    torch.testing.assert_close(
        agent.algorithm.storage.observations[1, :, -12:],
        0.25 * issued_first,
        atol=1e-5,
        rtol=1e-5,
    )

    agent.algorithm.storage.clear()
    second = collect_recovery_rollout(
        env,
        agent,
        agent.algorithm.storage,
        result.observation,
        result.critic_observation,
        action_fault=fault,
        previous_issued_action=result.issued_action,
    )
    del second
    torch.testing.assert_close(
        agent.algorithm.storage.observations[0, :, -12:],
        0.25 * result.issued_action,
        atol=1e-5,
        rtol=1e-5,
    )


def test_faulted_action_is_clipped_again_at_environment_boundary():
    agent = _agent()
    env = FakeEnvironment()
    fault = ActionFaultInjector(
        2,
        12,
        device="cpu",
        seed=8,
        config=ActionFaultConfig(
            delay_frames_range=(0, 0),
            scale_range=(2.0, 2.0),
            bias_range=(0.8, 0.8),
            lowpass_alpha_range=(1.0, 1.0),
        ),
    )
    obs, critic = _observations()

    collect_recovery_rollout(
        env, agent, agent.algorithm.storage, obs, critic, action_fault=fault
    )

    assert all(torch.all(action <= 1.0) and torch.all(action >= -1.0) for action in env.actions)


def test_timeout_reward_bootstraps_from_final_critic_observation():
    agent = _agent()
    for parameter in agent.algorithm.actor_critic.critic.parameters():
        parameter.data.zero_()
    agent.algorithm.actor_critic.critic[-1].bias.data.fill_(2.0)
    env = TimeoutEnvironment(include_final_critic=True)
    obs, critic = _observations()

    collect_recovery_rollout(
        env, agent, agent.algorithm.storage, obs, critic, recovery_enabled=False
    )

    expected = 1.0 + agent.algorithm.gamma * 2.0
    torch.testing.assert_close(agent.algorithm.storage.rewards[0, 0, 0], torch.tensor(expected))


def test_timeout_without_final_critic_observation_fails_closed():
    agent = _agent()
    env = TimeoutEnvironment(include_final_critic=False)
    obs, critic = _observations()

    try:
        collect_recovery_rollout(env, agent, agent.algorithm.storage, obs, critic)
    except RuntimeError as exc:
        assert "final critic observation" in str(exc).lower()
    else:
        raise AssertionError("timeout silently used an auto-reset observation")


def test_r0_is_evaluation_anchor_and_does_not_update_ppo():
    calls = []
    fake_agent = SimpleNamespace(learn=lambda: calls.append(True))
    curriculum = RecoveryCurriculum()

    assert _learn_recovery_stage(fake_agent, curriculum) == {"anchor_only": True}
    assert calls == []

    curriculum.current_index = 1
    assert _learn_recovery_stage(fake_agent, curriculum) is None
    assert calls == [True]


def test_curriculum_metric_window_requires_enough_completed_episodes():
    window = CurriculumMetricWindow(min_episodes=4)
    window.add(completed=1, timeouts=1)
    assert window.completion_rate() is None
    window.add(completed=3, timeouts=2)
    assert window.completion_rate() == 0.75
    window.reset()
    assert window.completion_rate() is None


def test_fault_activation_probability_and_r1_family_limit_are_wired():
    curriculum = RecoveryCurriculum()
    generator = torch.Generator().manual_seed(123)
    action, observation = _sample_fault_family_masks(
        curriculum.stage, 128, device="cpu", generator=generator
    )
    assert not action.any() and not observation.any()

    stage = curriculum.stages[1]
    action, observation = _sample_fault_family_masks(
        stage, 4096, device="cpu", generator=generator
    )
    activated = action | observation
    assert 0.12 < activated.float().mean() < 0.18
    assert not (action & observation).any()


def test_recovery_intervention_penalty_makes_persistent_slowing_non_free():
    neutral = SimpleNamespace(
        execution=SimpleNamespace(
            action=SimpleNamespace(
                residual=torch.zeros(2, 12),
                gate=torch.zeros(2, 1),
                command_scale=torch.ones(2, 3),
            )
        )
    )
    intervening = SimpleNamespace(
        execution=SimpleNamespace(
            action=SimpleNamespace(
                residual=torch.full((2, 12), 0.2),
                gate=torch.ones(2, 1),
                command_scale=torch.zeros(2, 3),
            )
        )
    )

    torch.testing.assert_close(
        recovery_intervention_penalty(neutral), torch.zeros(2), rtol=0, atol=0
    )
    assert torch.all(recovery_intervention_penalty(intervening) > 0)
