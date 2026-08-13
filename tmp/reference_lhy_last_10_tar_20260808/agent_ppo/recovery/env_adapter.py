"""Strict, fail-closed access to simulator environment fields."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


DOCUMENTED_POLICY_OBS_DIM = 301
DOCUMENTED_CRITIC_OBS_DIM = 316


class EnvironmentContractError(RuntimeError):
    """Raised when the runtime environment does not match the documented API."""


@dataclass(frozen=True)
class RecoveryEnvProbe:
    num_envs: int
    device: torch.device


class RecoveryEnvAdapter:
    """Validate platform-dependent fields before recovery code consumes them."""

    def __init__(self, env: Any) -> None:
        self.env = env

    def probe(self) -> RecoveryEnvProbe:
        if not hasattr(self.env, "num_envs"):
            raise EnvironmentContractError("environment has no num_envs field")
        num_envs = self.env.num_envs
        if not isinstance(num_envs, int) or isinstance(num_envs, bool) or num_envs <= 0:
            raise EnvironmentContractError("environment num_envs must be a positive integer")
        if not hasattr(self.env, "device"):
            raise EnvironmentContractError("environment has no device field")
        try:
            device = torch.device(self.env.device)
        except (TypeError, RuntimeError) as exc:
            raise EnvironmentContractError("environment device is invalid") from exc
        if not hasattr(self.env, "termination_manager"):
            raise EnvironmentContractError("environment has no termination_manager field")
        return RecoveryEnvProbe(num_envs=num_envs, device=device)

    def validate_observations(
        self,
        policy_obs: torch.Tensor,
        critic_obs: torch.Tensor,
    ) -> None:
        probe = self.probe()
        self._validate_observation(
            policy_obs,
            name="policy observation",
            expected_dim=DOCUMENTED_POLICY_OBS_DIM,
            probe=probe,
        )
        self._validate_observation(
            critic_obs,
            name="critic observation",
            expected_dim=DOCUMENTED_CRITIC_OBS_DIM,
            probe=probe,
        )

    def base_forward_velocity(self) -> torch.Tensor:
        """Read simulator-owned body-frame forward velocity for event labels."""
        probe = self.probe()
        try:
            robot = self.env.scene["robot"]
            velocity = robot.data.root_lin_vel_b
        except (AttributeError, KeyError, TypeError) as exc:
            raise EnvironmentContractError(
                "recovery event labels require scene['robot'].data.root_lin_vel_b"
            ) from exc
        if not isinstance(velocity, torch.Tensor) or velocity.shape != (probe.num_envs, 3):
            raise EnvironmentContractError(
                f"root_lin_vel_b must have shape ({probe.num_envs}, 3)"
            )
        if velocity.device != probe.device:
            raise EnvironmentContractError(
                f"root_lin_vel_b is on {velocity.device}, expected {probe.device}"
            )
        return velocity[:, 0].clone()

    def termination_masks(
        self,
        *,
        success_term: str,
        failure_terms: tuple[str, ...],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        probe = self.probe()
        manager = self.env.termination_manager
        getter = getattr(manager, "get_term", None)
        if not callable(getter):
            raise EnvironmentContractError("termination_manager has no callable get_term")
        success = self._get_term(getter, success_term, probe)
        failure = torch.zeros(probe.num_envs, dtype=torch.bool, device=probe.device)
        for name in failure_terms:
            failure |= self._get_term(getter, name, probe)
        if not hasattr(manager, "time_outs"):
            raise EnvironmentContractError("termination_manager has no time_outs field")
        timeout = self._validate_mask(manager.time_outs, "time_outs", probe)
        if torch.any(success & failure):
            raise EnvironmentContractError("success and failure termination masks overlap")
        return success.clone(), failure, timeout.clone()

    @staticmethod
    def _validate_observation(
        tensor: torch.Tensor,
        *,
        name: str,
        expected_dim: int,
        probe: RecoveryEnvProbe,
    ) -> None:
        if not isinstance(tensor, torch.Tensor):
            raise EnvironmentContractError(f"{name} must be a tensor")
        if tensor.ndim != 2 or tensor.shape != (probe.num_envs, expected_dim):
            raise EnvironmentContractError(
                f"{name} must have shape ({probe.num_envs}, {expected_dim}), got {tuple(tensor.shape)}"
            )
        if tensor.device != probe.device:
            raise EnvironmentContractError(
                f"{name} is on {tensor.device}, expected {probe.device}"
            )

    @classmethod
    def _get_term(
        cls,
        getter: Any,
        name: str,
        probe: RecoveryEnvProbe,
    ) -> torch.Tensor:
        if not name:
            raise EnvironmentContractError("termination term name must not be empty")
        try:
            value = getter(name)
        except (KeyError, AttributeError, LookupError) as exc:
            raise EnvironmentContractError(f"unknown termination term: {name}") from exc
        return cls._validate_mask(value, name, probe)

    @staticmethod
    def _validate_mask(
        value: Any,
        name: str,
        probe: RecoveryEnvProbe,
    ) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            raise EnvironmentContractError(f"termination term {name} must be a tensor")
        if value.dtype != torch.bool or value.shape != (probe.num_envs,):
            raise EnvironmentContractError(
                f"termination term {name} must be bool[{probe.num_envs}]"
            )
        if value.device != probe.device:
            raise EnvironmentContractError(
                f"termination term {name} is on {value.device}, expected {probe.device}"
            )
        return value
