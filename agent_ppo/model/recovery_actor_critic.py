"""Recurrent residual-recovery actor with an independent privileged critic."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import chain
import math
from typing import Iterable

import torch
import torch.nn as nn
from torch.distributions import Normal


LSTMState = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class RecoverySequenceOutput:
    """Pure recurrent actor output for a time-major sequence."""

    mean: torch.Tensor
    std: torch.Tensor
    final_hidden_state: LSTMState


def _activation_factory(name: str) -> type[nn.Module]:
    activations: dict[str, type[nn.Module]] = {
        "elu": nn.ELU,
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "lrelu": nn.LeakyReLU,
    }
    try:
        return activations[name]
    except KeyError as exc:
        raise ValueError(f"Unknown activation {name!r}; choose from {sorted(activations)}") from exc


def _build_mlp(
    input_dim: int,
    hidden_dims: tuple[int, ...] | list[int],
    output_dim: int,
    activation: str,
) -> nn.Sequential:
    if not hidden_dims or any(int(dim) <= 0 for dim in hidden_dims):
        raise ValueError("hidden dimensions must be a non-empty sequence of positive integers")
    activation_type = _activation_factory(activation)
    layers: list[nn.Module] = []
    previous_dim = input_dim
    for hidden_dim in hidden_dims:
        layers.extend((nn.Linear(previous_dim, int(hidden_dim)), activation_type()))
        previous_dim = int(hidden_dim)
    layers.append(nn.Linear(previous_dim, output_dim))
    return nn.Sequential(*layers)


def _logit(probability: float) -> float:
    if not 0.0 < probability < 1.0:
        raise ValueError(f"probability must be in (0, 1), got {probability}")
    return math.log(probability / (1.0 - probability))


class RecoveryActorCritic(nn.Module):
    """Two-layer recurrent raw-action policy and feed-forward privileged critic.

    The nominal geometry encoder and actor are registered frozen modules.  Their
    parameters never receive gradients, but their forwards deliberately avoid
    ``torch.no_grad`` and ``detach`` so a future depth student can receive input
    gradients through the frozen nominal path.
    """

    is_recurrent = True

    def __init__(
        self,
        nominal_geometry_encoder: nn.Module,
        nominal_actor: nn.Module,
        num_critic_obs: int,
        *,
        num_proprio: int = 45,
        num_geometry_latent: int = 32,
        num_nominal_actions: int = 12,
        num_tracking_errors: int = 12,
        num_policy_actions: int = 16,
        lstm_hidden_size: int = 64,
        lstm_num_layers: int = 2,
        actor_hidden_dims: tuple[int, ...] | list[int] = (128, 64),
        critic_hidden_dims: tuple[int, ...] | list[int] = (256, 128),
        activation: str = "elu",
        init_noise_std: float = 1.0,
        max_initial_gate: float = 0.01,
        min_initial_command_scale: float = 0.99,
    ) -> None:
        super().__init__()
        dimensions = {
            "num_critic_obs": num_critic_obs,
            "num_proprio": num_proprio,
            "num_geometry_latent": num_geometry_latent,
            "num_nominal_actions": num_nominal_actions,
            "num_tracking_errors": num_tracking_errors,
            "num_policy_actions": num_policy_actions,
            "lstm_hidden_size": lstm_hidden_size,
            "lstm_num_layers": lstm_num_layers,
        }
        invalid = {name: value for name, value in dimensions.items() if int(value) <= 0}
        if invalid:
            raise ValueError(f"Recovery dimensions must be positive, got {invalid}")
        if num_policy_actions != num_nominal_actions + 4:
            raise ValueError(
                "raw recovery action must contain one residual per nominal action, "
                "one gate, and three command scales"
            )
        if not isinstance(init_noise_std, (float, int)) or init_noise_std <= 0:
            raise ValueError(f"init_noise_std must be positive, got {init_noise_std!r}")

        self.num_critic_obs = int(num_critic_obs)
        self.num_proprio = int(num_proprio)
        self.num_geometry_latent = int(num_geometry_latent)
        self.num_nominal_actions = int(num_nominal_actions)
        self.num_tracking_errors = int(num_tracking_errors)
        self.num_policy_actions = int(num_policy_actions)
        self.num_recovery_inputs = (
            self.num_proprio
            + self.num_geometry_latent
            + self.num_nominal_actions
            + self.num_tracking_errors
        )
        self.lstm_hidden_size = int(lstm_hidden_size)
        self.lstm_num_layers = int(lstm_num_layers)

        self.nominal_geometry_encoder = nominal_geometry_encoder
        self.nominal_actor = nominal_actor
        self._freeze_nominal_modules()

        self.recovery_lstm = nn.LSTM(
            input_size=self.num_recovery_inputs,
            hidden_size=self.lstm_hidden_size,
            num_layers=self.lstm_num_layers,
        )

        actor_dims = tuple(int(dim) for dim in actor_hidden_dims)
        activation_type = _activation_factory(activation)
        trunk_layers: list[nn.Module] = []
        previous_dim = self.lstm_hidden_size
        for hidden_dim in actor_dims:
            if hidden_dim <= 0:
                raise ValueError("actor hidden dimensions must be positive")
            trunk_layers.extend((nn.Linear(previous_dim, hidden_dim), activation_type()))
            previous_dim = hidden_dim
        if not trunk_layers:
            raise ValueError("actor_hidden_dims must not be empty")
        self.actor_trunk = nn.Sequential(*trunk_layers)
        self.actor_head = nn.Linear(previous_dim, self.num_policy_actions)

        nn.init.zeros_(self.actor_head.weight)
        nn.init.zeros_(self.actor_head.bias)
        with torch.no_grad():
            self.actor_head.bias[self.num_nominal_actions] = _logit(max_initial_gate)
            self.actor_head.bias[self.num_nominal_actions + 1 :] = _logit(
                min_initial_command_scale
            )

        self.log_std = nn.Parameter(
            torch.full((self.num_policy_actions,), math.log(float(init_noise_std)))
        )
        self.critic = _build_mlp(
            self.num_critic_obs,
            critic_hidden_dims,
            1,
            activation,
        )

        self._online_hidden_state: LSTMState | None = None
        self.distribution: Normal | None = None

    def _freeze_nominal_modules(self) -> None:
        for parameter in self.nominal_parameters():
            parameter.requires_grad_(False)
        self.nominal_geometry_encoder.eval()
        self.nominal_actor.eval()

    def nominal_parameters(self) -> Iterable[nn.Parameter]:
        return chain(
            self.nominal_geometry_encoder.parameters(),
            self.nominal_actor.parameters(),
        )

    def train(self, mode: bool = True) -> RecoveryActorCritic:
        super().train(mode)
        self.nominal_geometry_encoder.eval()
        self.nominal_actor.eval()
        return self

    @staticmethod
    def _validate_component(tensor: torch.Tensor, expected: int, name: str) -> None:
        if tensor.ndim == 0 or tensor.shape[-1] != expected:
            raise ValueError(f"{name} must have last dimension {expected}, got {tuple(tensor.shape)}")

    def build_recovery_features(
        self,
        proprio: torch.Tensor,
        geometry_latent: torch.Tensor,
        nominal_requested: torch.Tensor,
        tracking_error: torch.Tensor,
    ) -> torch.Tensor:
        components = (
            (proprio, self.num_proprio, "proprio"),
            (geometry_latent, self.num_geometry_latent, "geometry_latent"),
            (nominal_requested, self.num_nominal_actions, "nominal_requested"),
            (tracking_error, self.num_tracking_errors, "tracking_error"),
        )
        leading_shape = proprio.shape[:-1]
        for tensor, expected, name in components:
            self._validate_component(tensor, expected, name)
            if tensor.shape[:-1] != leading_shape:
                raise ValueError(
                    f"{name} leading dimensions {tensor.shape[:-1]} do not match {leading_shape}"
                )
        return torch.cat([component[0] for component in components], dim=-1)

    def encode_nominal_geometry(self, geometry_observation: torch.Tensor) -> torch.Tensor:
        return self.nominal_geometry_encoder(geometry_observation)

    def compute_nominal_requested(
        self,
        proprio: torch.Tensor,
        geometry_latent: torch.Tensor,
    ) -> torch.Tensor:
        self._validate_component(proprio, self.num_proprio, "proprio")
        self._validate_component(
            geometry_latent,
            self.num_geometry_latent,
            "geometry_latent",
        )
        if proprio.shape[:-1] != geometry_latent.shape[:-1]:
            raise ValueError("proprio and geometry_latent leading dimensions must match")
        return self.nominal_actor(torch.cat((proprio, geometry_latent), dim=-1))

    def initial_hidden_state(
        self,
        batch_size: int,
        reference: torch.Tensor,
    ) -> LSTMState:
        shape = (self.lstm_num_layers, int(batch_size), self.lstm_hidden_size)
        return reference.new_zeros(shape), reference.new_zeros(shape)

    def _validate_hidden_state(
        self,
        state: LSTMState,
        batch_size: int,
        reference: torch.Tensor,
    ) -> LSTMState:
        expected = (self.lstm_num_layers, batch_size, self.lstm_hidden_size)
        if len(state) != 2 or state[0].shape != expected or state[1].shape != expected:
            shapes = tuple(tuple(tensor.shape) for tensor in state)
            raise ValueError(f"LSTM state must contain h/c shaped {expected}, got {shapes}")
        return state[0].to(reference), state[1].to(reference)

    def _distribution_parameters(self, recurrent_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean = self.actor_head(self.actor_trunk(recurrent_output))
        std = torch.exp(self.log_std.clamp(min=-20.0, max=5.0)).expand_as(mean)
        return mean, std

    @staticmethod
    def _normalize_episode_starts(
        episode_starts: torch.Tensor | None,
        time_steps: int,
        batch_size: int,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        if episode_starts is None:
            return torch.zeros(time_steps, batch_size, dtype=torch.bool, device=reference.device)
        if episode_starts.shape == (time_steps, batch_size, 1):
            episode_starts = episode_starts.squeeze(-1)
        if episode_starts.shape != (time_steps, batch_size):
            raise ValueError(
                "episode_starts must be shaped "
                f"({time_steps}, {batch_size}) or ({time_steps}, {batch_size}, 1), "
                f"got {tuple(episode_starts.shape)}"
            )
        return episode_starts.to(device=reference.device, dtype=torch.bool)

    def forward_sequence(
        self,
        recovery_features: torch.Tensor,
        initial_hidden_state: LSTMState,
        episode_starts: torch.Tensor | None = None,
    ) -> RecoverySequenceOutput:
        """Replay ``[T,B,D]`` with BPTT without changing online state."""

        if recovery_features.ndim != 3:
            raise ValueError(
                f"recovery sequence must be [T,B,D], got {tuple(recovery_features.shape)}"
            )
        self._validate_component(
            recovery_features,
            self.num_recovery_inputs,
            "recovery_features",
        )
        time_steps, batch_size = recovery_features.shape[:2]
        state = self._validate_hidden_state(
            initial_hidden_state,
            batch_size,
            recovery_features,
        )
        starts = self._normalize_episode_starts(
            episode_starts,
            time_steps,
            batch_size,
            recovery_features,
        )

        outputs: list[torch.Tensor] = []
        for step in range(time_steps):
            keep = (~starts[step]).to(dtype=recovery_features.dtype).view(1, batch_size, 1)
            state = state[0] * keep, state[1] * keep
            recurrent_output, state = self.recovery_lstm(
                recovery_features[step : step + 1],
                state,
            )
            outputs.append(recurrent_output)
        recurrent_outputs = torch.cat(outputs, dim=0)
        mean, std = self._distribution_parameters(recurrent_outputs)
        return RecoverySequenceOutput(mean=mean, std=std, final_hidden_state=state)

    def evaluate_actions_sequence(
        self,
        observations: torch.Tensor,
        critic_observations: torch.Tensor,
        actions_u16: torch.Tensor,
        initial_hidden_state: LSTMState,
        episode_start: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | LSTMState]:
        """Evaluate a recurrent PPO batch without changing online hidden state."""

        self._validate_component(actions_u16, self.num_policy_actions, "actions_u16")
        self._validate_component(
            critic_observations,
            self.num_critic_obs,
            "critic_observations",
        )
        if actions_u16.shape[:-1] != observations.shape[:-1]:
            raise ValueError("actions_u16 and observations leading dimensions must match")
        if critic_observations.shape[:-1] != observations.shape[:-1]:
            raise ValueError(
                "critic_observations and observations leading dimensions must match"
            )
        output = self.forward_sequence(
            observations,
            initial_hidden_state,
            episode_start,
        )
        distribution = Normal(output.mean, output.std)
        return {
            "log_prob": distribution.log_prob(actions_u16).sum(dim=-1, keepdim=True),
            "entropy": distribution.entropy().sum(dim=-1, keepdim=True),
            "values": self.evaluate(critic_observations),
            "mean": output.mean,
            "std": output.std,
            "final_hidden_state": output.final_hidden_state,
        }

    def _online_distribution(
        self,
        recovery_features: torch.Tensor,
        episode_starts: torch.Tensor | None = None,
    ) -> Normal:
        if recovery_features.ndim != 2:
            raise ValueError(
                f"online recovery features must be [B,D], got {tuple(recovery_features.shape)}"
            )
        self._validate_component(
            recovery_features,
            self.num_recovery_inputs,
            "recovery_features",
        )
        batch_size = recovery_features.shape[0]
        if self._online_hidden_state is None:
            state = self.initial_hidden_state(batch_size, recovery_features)
        else:
            state = self._validate_hidden_state(
                self._online_hidden_state,
                batch_size,
                recovery_features,
            )
        if episode_starts is not None:
            starts = episode_starts
            if starts.shape == (batch_size, 1):
                starts = starts.squeeze(-1)
            if starts.shape != (batch_size,):
                raise ValueError(f"episode_starts must be shaped ({batch_size},)")
            keep = (~starts.bool()).to(recovery_features).view(1, batch_size, 1)
            state = state[0] * keep, state[1] * keep

        recurrent_output, next_state = self.recovery_lstm(
            recovery_features.unsqueeze(0),
            state,
        )
        self._online_hidden_state = (
            next_state[0].detach(),
            next_state[1].detach(),
        )
        mean, std = self._distribution_parameters(recurrent_output.squeeze(0))
        self.distribution = Normal(mean, std)
        return self.distribution

    def update_distribution(
        self,
        recovery_features: torch.Tensor,
        episode_starts: torch.Tensor | None = None,
    ) -> None:
        self._online_distribution(recovery_features, episode_starts)

    def act(self, recovery_features: torch.Tensor, **kwargs) -> torch.Tensor:
        distribution = self._online_distribution(
            recovery_features,
            kwargs.get("episode_starts"),
        )
        return distribution.sample()

    def act_inference(self, recovery_features: torch.Tensor, **kwargs) -> torch.Tensor:
        distribution = self._online_distribution(
            recovery_features,
            kwargs.get("episode_starts"),
        )
        return distribution.mean

    def evaluate(self, critic_observations: torch.Tensor, **kwargs) -> torch.Tensor:
        self._validate_component(
            critic_observations,
            self.num_critic_obs,
            "critic_observations",
        )
        return self.critic(critic_observations)

    def get_actions_log_prob(self, raw_actions: torch.Tensor) -> torch.Tensor:
        if self.distribution is None:
            raise RuntimeError("action distribution is unavailable; call act/update_distribution first")
        self._validate_component(raw_actions, self.num_policy_actions, "raw_actions")
        return self.distribution.log_prob(raw_actions).sum(dim=-1)

    @property
    def action_mean(self) -> torch.Tensor:
        if self.distribution is None:
            raise RuntimeError("action distribution is unavailable")
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        if self.distribution is None:
            raise RuntimeError("action distribution is unavailable")
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        if self.distribution is None:
            raise RuntimeError("action distribution is unavailable")
        return self.distribution.entropy().sum(dim=-1)

    def get_hidden_states(self) -> LSTMState | None:
        if self._online_hidden_state is None:
            return None
        return (
            self._online_hidden_state[0].detach().clone(),
            self._online_hidden_state[1].detach().clone(),
        )

    def reset(self, dones: torch.Tensor | None = None) -> None:
        if dones is None:
            self._online_hidden_state = None
            return
        if self._online_hidden_state is None:
            return
        batch_size = self._online_hidden_state[0].shape[1]
        if dones.shape == (batch_size, 1):
            dones = dones.squeeze(-1)
        if dones.shape != (batch_size,):
            raise ValueError(f"dones must be shaped ({batch_size},), got {tuple(dones.shape)}")
        keep = (~dones.bool()).to(self._online_hidden_state[0]).view(1, batch_size, 1)
        self._online_hidden_state = (
            self._online_hidden_state[0] * keep,
            self._online_hidden_state[1] * keep,
        )

    def forward(self, *args, **kwargs):
        raise NotImplementedError("Use act, forward_sequence, or evaluate explicitly")
