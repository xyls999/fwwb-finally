"""Deterministic, stateful action and observation fault injectors."""

from __future__ import annotations

from dataclasses import dataclass

import torch


_LEG_JOINTS = {
    "front_left": (0, 1, 2),
    "front_right": (3, 4, 5),
    "rear_left": (6, 7, 8),
    "rear_right": (9, 10, 11),
}


def leg_joint_indices(leg: str) -> tuple[int, int, int]:
    try:
        return _LEG_JOINTS[leg]
    except KeyError as exc:
        raise ValueError(f"unknown leg: {leg!r}") from exc


@dataclass(frozen=True)
class ActionFaultConfig:
    delay_frames_range: tuple[int, int] = (0, 0)
    scale_range: tuple[float, float] = (1.0, 1.0)
    bias_range: tuple[float, float] = (0.0, 0.0)
    lowpass_alpha_range: tuple[float, float] = (1.0, 1.0)
    release_frames: int = 0
    finite_clip: float = 1.0e6

    def validate(self) -> None:
        if (
            len(self.delay_frames_range) != 2
            or self.delay_frames_range[0] < 0
            or self.delay_frames_range[0] > self.delay_frames_range[1]
            or self.delay_frames_range[1] > 2
        ):
            raise ValueError("delay_frames_range must be ordered within [0, 2]")
        for name, value in (
            ("scale_range", self.scale_range),
            ("bias_range", self.bias_range),
            ("lowpass_alpha_range", self.lowpass_alpha_range),
        ):
            if len(value) != 2 or value[0] > value[1]:
                raise ValueError(f"{name} must be ordered")
        if self.scale_range[0] < 0.0:
            raise ValueError("scale_range must be non-negative")
        if not 0.0 <= self.lowpass_alpha_range[0] <= self.lowpass_alpha_range[1] <= 1.0:
            raise ValueError("lowpass_alpha_range must be within [0, 1]")
        if self.release_frames < 0:
            raise ValueError("release_frames must be non-negative")
        if self.finite_clip <= 0.0:
            raise ValueError("finite_clip must be positive")


class ActionFaultInjector:
    """Apply seeded action delay, affine distortion, filtering, and leg holds."""

    privileged_state_dim = 52

    def __init__(
        self,
        num_envs: int,
        num_actions: int,
        *,
        device: str | torch.device,
        seed: int,
        config: ActionFaultConfig | None = None,
    ) -> None:
        if num_envs <= 0 or num_actions <= 0:
            raise ValueError("num_envs and num_actions must be positive")
        self.num_envs = int(num_envs)
        self.num_actions = int(num_actions)
        self.device = torch.device(device)
        self.config = config or ActionFaultConfig()
        self.config.validate()
        generator_device = self.device if self.device.type == "cuda" else torch.device("cpu")
        self.generator = torch.Generator(device=generator_device).manual_seed(seed)
        self._generator_device = generator_device

        self._initialized = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._enabled = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._delay = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._scale = torch.ones(self.num_envs, self.num_actions, device=self.device)
        self._bias = torch.zeros(self.num_envs, self.num_actions, device=self.device)
        self._alpha = torch.ones(self.num_envs, 1, device=self.device)
        self._hold_remaining = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._release_remaining = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._hold_mask = torch.zeros(
            self.num_envs, self.num_actions, dtype=torch.bool, device=self.device
        )
        self._history: torch.Tensor | None = None
        self._previous: torch.Tensor | None = None
        self._held_action: torch.Tensor | None = None

    def apply(self, actions: torch.Tensor) -> torch.Tensor:
        self._validate_actions(actions)
        if not bool(self._enabled.any()):
            return actions
        self._ensure_storage(actions)
        assert self._history is not None
        assert self._previous is not None
        assert self._held_action is not None

        new_ids = torch.nonzero(~self._initialized, as_tuple=False).flatten()
        if new_ids.numel():
            self._reset_ids(new_ids, actions.index_select(0, new_ids))

        self._history[1:] = self._history[:-1].clone()
        self._history[0] = actions
        delayed = self._history.permute(1, 0, 2)[
            torch.arange(self.num_envs, device=self.device), self._delay
        ]

        scale = self._scale.to(dtype=actions.dtype)
        bias = self._bias.to(dtype=actions.dtype)
        alpha = self._alpha.to(dtype=actions.dtype)
        transformed = delayed * scale + bias
        filtered = alpha * transformed + (1.0 - alpha) * self._previous
        self._previous.copy_(filtered)
        output = filtered.clone()

        hold_env_ids = torch.nonzero(
            self._hold_mask.any(dim=-1), as_tuple=False
        ).squeeze(-1)
        for env_index in hold_env_ids.tolist():
            mask = self._hold_mask[env_index]
            if not bool(mask.any()):
                continue
            if self._hold_remaining[env_index] > 0:
                output[env_index, mask] = self._held_action[env_index, mask]
                self._hold_remaining[env_index] -= 1
                if self._hold_remaining[env_index] == 0:
                    self._release_remaining[env_index] = self.config.release_frames
            elif self._release_remaining[env_index] > 0:
                remaining = int(self._release_remaining[env_index].item())
                weight = (remaining - 1) / self.config.release_frames
                output[env_index, mask] = (
                    weight * self._held_action[env_index, mask]
                    + (1.0 - weight) * output[env_index, mask]
                )
                self._release_remaining[env_index] -= 1
                if self._release_remaining[env_index] == 0:
                    self._hold_mask[env_index].zero_()
            else:
                self._hold_mask[env_index].zero_()

        output = torch.nan_to_num(
            output,
            nan=0.0,
            posinf=self.config.finite_clip,
            neginf=-self.config.finite_clip,
        ).clamp(-self.config.finite_clip, self.config.finite_clip)
        return torch.where(self._enabled[:, None], output, actions)

    def privileged_state(self) -> torch.Tensor:
        """Return a fixed privileged fault summary for the critic only."""
        dtype = self._scale.dtype
        history_delta = torch.zeros(
            self.num_envs, self.num_actions, dtype=dtype, device=self.device
        )
        if self._history is not None:
            history_delta = self._history[0] - self._history[-1]
        state = torch.cat(
            (
                self._delay.to(dtype).unsqueeze(-1),
                self._scale.to(dtype),
                self._bias.to(dtype),
                self._alpha.to(dtype),
                self._hold_remaining.to(dtype).unsqueeze(-1),
                self._release_remaining.to(dtype).unsqueeze(-1),
                self._hold_mask.to(dtype),
                history_delta.to(dtype),
            ),
            dim=-1,
        )
        if state.shape[-1] != self.privileged_state_dim:
            raise RuntimeError("action fault privileged-state contract changed")
        return state * self._enabled.to(dtype).unsqueeze(-1)

    def hold_active_mask(self) -> torch.Tensor:
        """Return environments whose leg-hold or smooth release is active."""
        return self._enabled & (
            (self._hold_remaining > 0) | (self._release_remaining > 0)
        )

    def set_enabled_mask(self, enabled: torch.Tensor) -> None:
        enabled = torch.as_tensor(enabled, device=self.device)
        if enabled.shape != (self.num_envs,) or enabled.dtype != torch.bool:
            raise ValueError(f"enabled mask must be bool shape ({self.num_envs},)")
        self._enabled.copy_(enabled)

    def reset(
        self,
        env_ids: torch.Tensor | None = None,
        *,
        initial_action: torch.Tensor | None = None,
    ) -> None:
        ids = self._normalize_ids(env_ids)
        if initial_action is None:
            self._initialized[ids] = False
            self._hold_remaining[ids] = 0
            self._release_remaining[ids] = 0
            self._hold_mask[ids] = False
            return
        if initial_action.ndim != 2 or initial_action.shape != (ids.numel(), self.num_actions):
            raise ValueError(
                f"initial_action must have shape ({ids.numel()}, {self.num_actions})"
            )
        if initial_action.device != self.device:
            raise ValueError(f"initial_action must be on {self.device}")
        self._ensure_storage(initial_action)
        self._reset_ids(ids, initial_action)

    def start_leg_hold(
        self,
        env_ids: torch.Tensor,
        *,
        leg: str,
        frames: int,
        action: torch.Tensor | None = None,
    ) -> None:
        if frames <= 0:
            raise ValueError("frames must be positive")
        ids = self._normalize_ids(env_ids)
        indices = leg_joint_indices(leg)
        if action is not None:
            if action.shape != (ids.numel(), self.num_actions) or action.device != self.device:
                raise ValueError("action has an invalid shape or device")
            self._ensure_storage(action)
            held = action
        else:
            if self._previous is None:
                raise RuntimeError("an action is required before the first apply call")
            held = self._previous.index_select(0, ids)
        assert self._held_action is not None
        self._held_action[ids] = held
        self._hold_mask[ids] = False
        self._hold_mask[ids[:, None], torch.tensor(indices, device=self.device)] = True
        self._hold_remaining[ids] = frames
        self._release_remaining[ids] = 0

    def _reset_ids(self, ids: torch.Tensor, initial_action: torch.Tensor) -> None:
        assert self._history is not None
        assert self._previous is not None
        assert self._held_action is not None
        for history_index in range(self._history.shape[0]):
            self._history[history_index, ids] = initial_action
        self._previous[ids] = initial_action
        self._held_action[ids] = initial_action
        self._delay[ids] = self._randint(
            self.config.delay_frames_range[0],
            self.config.delay_frames_range[1] + 1,
            (ids.numel(),),
        )
        self._scale[ids] = self._uniform(self.config.scale_range, (ids.numel(), self.num_actions))
        self._bias[ids] = self._uniform(self.config.bias_range, (ids.numel(), self.num_actions))
        self._alpha[ids] = self._uniform(self.config.lowpass_alpha_range, (ids.numel(), 1))
        self._hold_remaining[ids] = 0
        self._release_remaining[ids] = 0
        self._hold_mask[ids] = False
        self._initialized[ids] = True

    def _ensure_storage(self, actions: torch.Tensor) -> None:
        if self._history is None:
            history_length = self.config.delay_frames_range[1] + 1
            self._history = torch.empty(
                history_length,
                self.num_envs,
                self.num_actions,
                dtype=actions.dtype,
                device=self.device,
            )
            self._previous = torch.empty_like(actions)
            self._held_action = torch.empty_like(actions)
        elif self._history.dtype != actions.dtype:
            raise ValueError("action dtype changed after injector initialization")

    def _validate_actions(self, actions: torch.Tensor) -> None:
        if actions.ndim != 2 or actions.shape != (self.num_envs, self.num_actions):
            raise ValueError(f"actions must have shape ({self.num_envs}, {self.num_actions})")
        if actions.device != self.device:
            raise ValueError(f"actions must be on {self.device}")
        if not actions.is_floating_point():
            raise ValueError("actions must use a floating-point dtype")

    def _normalize_ids(self, env_ids: torch.Tensor | None) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device)
        ids = env_ids.to(device=self.device, dtype=torch.long).flatten()
        if ids.numel() == 0:
            return ids
        if torch.any(ids < 0) or torch.any(ids >= self.num_envs) or ids.unique().numel() != ids.numel():
            raise ValueError("env_ids contain invalid or duplicate indices")
        return ids

    def _uniform(self, limits: tuple[float, float], shape: tuple[int, ...]) -> torch.Tensor:
        low, high = limits
        if low == high:
            return torch.full(shape, low, device=self.device)
        values = torch.rand(shape, generator=self.generator, device=self._generator_device)
        return (low + (high - low) * values).to(self.device)

    def _randint(self, low: int, high: int, shape: tuple[int, ...]) -> torch.Tensor:
        if low + 1 == high:
            return torch.full(shape, low, dtype=torch.long, device=self.device)
        return torch.randint(
            low,
            high,
            shape,
            generator=self.generator,
            device=self._generator_device,
        ).to(self.device)


@dataclass(frozen=True)
class ObservationFaultConfig:
    gravity_rotation_radians: tuple[float, float] = (0.0, 0.0)
    joint_position_bias_range: tuple[float, float] = (0.0, 0.0)
    height_dropout_probability: float = 0.0
    depth_blackout_probability: float = 0.0
    depth_duplicate_probability: float = 0.0
    finite_clip: float = 1.0e6

    def validate(self) -> None:
        for name, value in (
            ("gravity_rotation_radians", self.gravity_rotation_radians),
            ("joint_position_bias_range", self.joint_position_bias_range),
        ):
            if len(value) != 2 or value[0] > value[1]:
                raise ValueError(f"{name} must be ordered")
        for name in (
            "height_dropout_probability",
            "depth_blackout_probability",
            "depth_duplicate_probability",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.finite_clip <= 0.0:
            raise ValueError("finite_clip must be positive")


@dataclass(frozen=True)
class ObservationFaultResult:
    actor_obs: torch.Tensor
    critic_obs: torch.Tensor
    depth: torch.Tensor | None = None


class ObservationFaultInjector:
    """Corrupt actor-visible observations while preserving clean critic input."""

    privileged_state_dim = 15

    def __init__(
        self,
        num_envs: int,
        *,
        actor_obs_dim: int,
        device: str | torch.device,
        seed: int,
        config: ObservationFaultConfig | None = None,
    ) -> None:
        if num_envs <= 0 or actor_obs_dim < 45:
            raise ValueError("num_envs must be positive and actor_obs_dim must be at least 45")
        self.num_envs = int(num_envs)
        self.actor_obs_dim = int(actor_obs_dim)
        self.device = torch.device(device)
        self.config = config or ObservationFaultConfig()
        self.config.validate()
        if self.config.height_dropout_probability > 0.0 and actor_obs_dim < 301:
            raise ValueError("height scan dropout requires the documented 301-D actor layout")
        generator_device = self.device if self.device.type == "cuda" else torch.device("cpu")
        self.generator = torch.Generator(device=generator_device).manual_seed(seed)
        self._generator_device = generator_device
        self._gravity_angle = torch.zeros(self.num_envs, device=self.device)
        self._enabled = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._joint_bias = torch.zeros(self.num_envs, 12, device=self.device)
        self._freeze_remaining = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._frozen_velocity: torch.Tensor | None = None
        self._last_depth: torch.Tensor | None = None
        self._depth_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._sample_episode_faults(torch.arange(self.num_envs, device=self.device))

    def apply(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
        *,
        depth: torch.Tensor | None = None,
    ) -> ObservationFaultResult:
        self._validate_observations(actor_obs, critic_obs)
        if not bool(self._enabled.any()):
            return ObservationFaultResult(
                actor_obs=actor_obs.clone(),
                critic_obs=critic_obs.clone(),
                depth=depth.clone() if depth is not None else None,
            )
        actor = actor_obs.clone()
        critic = critic_obs.clone()
        self._apply_gravity_rotation(actor)
        actor[:, 9:21] += self._joint_bias.to(dtype=actor.dtype)
        if self._frozen_velocity is not None:
            for env_index in range(self.num_envs):
                if self._freeze_remaining[env_index] > 0:
                    actor[env_index, 21:33] = self._frozen_velocity[env_index]
                    self._freeze_remaining[env_index] -= 1

        probability = self.config.height_dropout_probability
        if probability > 0.0:
            scan = actor[:, 45:301]
            dropout = self._bernoulli(probability, scan.shape)
            scan.masked_fill_(dropout, 0.0)

        actor = torch.nan_to_num(
            actor,
            nan=0.0,
            posinf=self.config.finite_clip,
            neginf=-self.config.finite_clip,
        ).clamp(-self.config.finite_clip, self.config.finite_clip)
        actor = torch.where(self._enabled[:, None], actor, actor_obs)
        corrupted_depth = self._apply_depth(depth) if depth is not None else None
        if corrupted_depth is not None:
            view_shape = (self.num_envs,) + (1,) * (corrupted_depth.ndim - 1)
            corrupted_depth = torch.where(
                self._enabled.reshape(view_shape), corrupted_depth, depth
            )
        return ObservationFaultResult(actor_obs=actor, critic_obs=critic, depth=corrupted_depth)

    def privileged_state(self) -> torch.Tensor:
        """Return a fixed privileged fault summary for the critic only."""
        dtype = self._joint_bias.dtype
        state = torch.cat(
            (
                self._gravity_angle.to(dtype).unsqueeze(-1),
                self._joint_bias.to(dtype),
                self._freeze_remaining.to(dtype).unsqueeze(-1),
                self._depth_valid.to(dtype).unsqueeze(-1),
            ),
            dim=-1,
        )
        if state.shape[-1] != self.privileged_state_dim:
            raise RuntimeError("observation fault privileged-state contract changed")
        return state * self._enabled.to(dtype).unsqueeze(-1)

    def set_enabled_mask(self, enabled: torch.Tensor) -> None:
        enabled = torch.as_tensor(enabled, device=self.device)
        if enabled.shape != (self.num_envs,) or enabled.dtype != torch.bool:
            raise ValueError(f"enabled mask must be bool shape ({self.num_envs},)")
        self._enabled.copy_(enabled)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        ids = self._normalize_ids(env_ids)
        self._freeze_remaining[ids] = 0
        self._depth_valid[ids] = False
        self._sample_episode_faults(ids)

    def start_velocity_freeze(
        self,
        env_ids: torch.Tensor,
        *,
        frames: int,
        actor_obs: torch.Tensor,
    ) -> None:
        if frames <= 0:
            raise ValueError("frames must be positive")
        ids = self._normalize_ids(env_ids)
        if actor_obs.shape != (self.num_envs, self.actor_obs_dim) or actor_obs.device != self.device:
            raise ValueError("actor_obs has an invalid shape or device")
        if self._frozen_velocity is None or self._frozen_velocity.dtype != actor_obs.dtype:
            self._frozen_velocity = torch.zeros(
                self.num_envs, 12, dtype=actor_obs.dtype, device=self.device
            )
        self._frozen_velocity[ids] = actor_obs[ids, 21:33]
        self._freeze_remaining[ids] = frames

    def _apply_gravity_rotation(self, actor: torch.Tensor) -> None:
        angle = self._gravity_angle.to(dtype=actor.dtype)
        cosine = torch.cos(angle)
        sine = torch.sin(angle)
        gravity_y = actor[:, 4].clone()
        gravity_z = actor[:, 5].clone()
        actor[:, 4] = cosine * gravity_y - sine * gravity_z
        actor[:, 5] = sine * gravity_y + cosine * gravity_z

    def _apply_depth(self, depth: torch.Tensor) -> torch.Tensor:
        if depth.ndim < 2 or depth.shape[0] != self.num_envs or depth.device != self.device:
            raise ValueError("depth has an invalid shape or device")
        if not depth.is_floating_point():
            raise ValueError("depth must use a floating-point dtype")
        if self._last_depth is None:
            self._last_depth = torch.zeros_like(depth)
        elif self._last_depth.shape != depth.shape or self._last_depth.dtype != depth.dtype:
            raise ValueError("depth shape or dtype changed after injector initialization")

        output = depth.clone()
        duplicate = self._bernoulli(
            self.config.depth_duplicate_probability,
            (self.num_envs,),
        ) & self._depth_valid
        output[duplicate] = self._last_depth[duplicate]
        blackout = self._bernoulli(self.config.depth_blackout_probability, (self.num_envs,))
        output[blackout] = 0.0
        fresh = ~duplicate
        self._last_depth[fresh] = depth[fresh]
        self._depth_valid[:] = True
        return torch.nan_to_num(
            output,
            nan=0.0,
            posinf=self.config.finite_clip,
            neginf=0.0,
        ).clamp(0.0, self.config.finite_clip)

    def _sample_episode_faults(self, ids: torch.Tensor) -> None:
        self._gravity_angle[ids] = self._uniform(
            self.config.gravity_rotation_radians,
            (ids.numel(),),
        )
        self._joint_bias[ids] = self._uniform(
            self.config.joint_position_bias_range,
            (ids.numel(), 12),
        )

    def _validate_observations(
        self,
        actor_obs: torch.Tensor,
        critic_obs: torch.Tensor,
    ) -> None:
        if actor_obs.shape != (self.num_envs, self.actor_obs_dim):
            raise ValueError(
                f"actor_obs must have shape ({self.num_envs}, {self.actor_obs_dim})"
            )
        if critic_obs.ndim != 2 or critic_obs.shape[0] != self.num_envs:
            raise ValueError("critic_obs must be a two-dimensional per-environment tensor")
        if actor_obs.device != self.device or critic_obs.device != self.device:
            raise ValueError(f"observations must be on {self.device}")
        if not actor_obs.is_floating_point() or not critic_obs.is_floating_point():
            raise ValueError("observations must use floating-point dtypes")

    def _normalize_ids(self, env_ids: torch.Tensor | None) -> torch.Tensor:
        if env_ids is None:
            return torch.arange(self.num_envs, device=self.device)
        ids = env_ids.to(device=self.device, dtype=torch.long).flatten()
        if ids.numel() and (
            torch.any(ids < 0)
            or torch.any(ids >= self.num_envs)
            or ids.unique().numel() != ids.numel()
        ):
            raise ValueError("env_ids contain invalid or duplicate indices")
        return ids

    def _uniform(self, limits: tuple[float, float], shape: tuple[int, ...]) -> torch.Tensor:
        low, high = limits
        if low == high:
            return torch.full(shape, low, device=self.device)
        values = torch.rand(shape, generator=self.generator, device=self._generator_device)
        return (low + (high - low) * values).to(self.device)

    def _bernoulli(self, probability: float, shape: torch.Size | tuple[int, ...]) -> torch.Tensor:
        if probability <= 0.0:
            return torch.zeros(shape, dtype=torch.bool, device=self.device)
        if probability >= 1.0:
            return torch.ones(shape, dtype=torch.bool, device=self.device)
        values = torch.rand(shape, generator=self.generator, device=self._generator_device)
        return (values < probability).to(self.device)
