from __future__ import annotations

import torch
from torch import nn
from torch.distributions import Normal

from agent_ppo.algorithm.algorithm_recovery_ppo import AlgorithmRecoveryPPO
from agent_ppo.feature.definition import RolloutStorage


class TinySequencePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.mean_parameter = nn.Parameter(torch.linspace(-0.2, 0.2, 16))
        self.log_std = nn.Parameter(torch.full((16,), -0.7))
        self.value_parameter = nn.Parameter(torch.tensor(0.1))
        self.last_actions = None

    def distribution_parameters(self, time_steps, batch_size):
        mean = self.mean_parameter.view(1, 1, 16).expand(time_steps, batch_size, 16)
        std = self.log_std.exp().view(1, 1, 16).expand_as(mean)
        return mean, std

    def evaluate_actions_sequence(
        self,
        observations,
        critic_observations,
        actions_u16,
        initial_hidden_state,
        episode_start,
    ):
        del critic_observations, episode_start
        time_steps, batch_size = observations.shape[:2]
        mean, std = self.distribution_parameters(time_steps, batch_size)
        distribution = Normal(mean, std)
        self.last_actions = actions_u16.detach().clone()
        values = self.value_parameter.expand(time_steps, batch_size, 1)
        return {
            "log_prob": distribution.log_prob(actions_u16).sum(-1, keepdim=True),
            "entropy": distribution.entropy().sum(-1, keepdim=True),
            "values": values,
            "mean": mean,
            "std": std,
            "final_hidden_state": initial_hidden_state,
        }


def _filled_algorithm(learning_rate=0.0):
    torch.manual_seed(4)
    model = TinySequencePolicy()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    algorithm = AlgorithmRecoveryPPO(
        model=model,
        optimizer=optimizer,
        device=torch.device("cpu"),
        learning_rate=learning_rate,
        num_mini_batches=1,
        num_learning_epochs=1,
        schedule="fixed",
        entropy_coef=0.0,
        normalize_value_loss=False,
    )
    algorithm.init_storage(
        num_envs=2,
        num_transitions_per_env=3,
        actor_obs_shape=(5,),
        critic_obs_shape=(7,),
        policy_action_shape=(16,),
    )
    storage = algorithm.storage
    for step in range(3):
        transition = RolloutStorage.Transition()
        transition.observations = torch.randn(2, 5)
        transition.critic_observations = torch.randn(2, 7)
        mean, std = model.distribution_parameters(1, 2)
        actions = (mean[0] + 0.3 * std[0] * torch.randn(2, 16)).detach()
        distribution = Normal(mean[0], std[0])
        transition.actions = actions
        transition.actions_log_prob = distribution.log_prob(actions).sum(-1).detach()
        transition.action_mean = mean[0].detach()
        transition.action_sigma = std[0].detach()
        transition.values = model.value_parameter.detach().expand(2, 1)
        transition.rewards = torch.zeros(2)
        transition.dones = torch.tensor([step == 1, False], dtype=torch.uint8)
        transition.actor_hidden_state = (
            torch.zeros(2, 2, 64),
            torch.zeros(2, 2, 64),
        )
        storage.add_transitions(transition)
    storage.returns.copy_(storage.values)
    storage.advantages.fill_(1.0)
    return algorithm, model


def test_unchanged_raw_policy_has_unit_probability_ratio():
    algorithm, _ = _filled_algorithm(learning_rate=0.0)

    algorithm.learn()

    assert abs(algorithm.last_metrics["ratio_mean"] - 1.0) < 1e-6


def test_ppo_replays_raw_16d_samples_not_environment_actions():
    algorithm, model = _filled_algorithm(learning_rate=0.0)
    expected = algorithm.storage.actions.clone()

    algorithm.learn()

    torch.testing.assert_close(model.last_actions, expected)
    assert model.last_actions.shape == (3, 2, 16)


def test_storage_rejects_transformed_12d_action_at_policy_boundary():
    algorithm, _ = _filled_algorithm(learning_rate=0.0)
    transition = RolloutStorage.Transition()
    transition.observations = torch.zeros(2, 5)
    transition.critic_observations = torch.zeros(2, 7)
    transition.actions = torch.zeros(2, 12)
    transition.actions_log_prob = torch.zeros(2)
    transition.action_mean = torch.zeros(2, 16)
    transition.action_sigma = torch.ones(2, 16)
    transition.values = torch.zeros(2, 1)
    transition.rewards = torch.zeros(2)
    transition.dones = torch.zeros(2, dtype=torch.uint8)
    transition.actor_hidden_state = (torch.zeros(2, 2, 64), torch.zeros(2, 2, 64))
    algorithm.storage.clear()

    try:
        algorithm.storage.add_transitions(transition)
    except RuntimeError as exc:
        assert "size" in str(exc).lower()
    else:
        raise AssertionError("12-D environment action entered 16-D PPO storage")


def test_loss_reductions_keep_time_and_batch_dimensions_for_singletons():
    log_prob = torch.tensor([[[0.0]]])
    old_log_prob = torch.tensor([[[0.0]]])
    advantage = torch.tensor([[[2.0]]])

    ratio, loss = AlgorithmRecoveryPPO.clipped_surrogate_loss(
        log_prob, old_log_prob, advantage, clip_param=0.2
    )

    assert ratio.shape == (1, 1, 1)
    assert loss.ndim == 0
    assert ratio.item() == 1.0
    assert loss.item() == -2.0


def test_optimizer_updates_recovery_parameters_with_finite_gradients():
    algorithm, model = _filled_algorithm(learning_rate=1e-2)
    before = model.mean_parameter.detach().clone()

    algorithm.learn()

    assert torch.isfinite(model.mean_parameter).all()
    assert not torch.allclose(model.mean_parameter, before)
