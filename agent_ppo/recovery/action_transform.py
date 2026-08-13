"""Deterministic bounded transform from PPO samples to robot commands.

PPO must store and evaluate the raw 16-D Gaussian sample.  This module converts
that sample into a 12-D joint target only at the environment/deployment boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from agent_ppo.recovery.contracts import DEFAULT_RECOVERY_CONTRACT


@dataclass(frozen=True)
class RecoveryAction:
    """Both stochastic-policy and deterministic execution representations."""

    raw_policy_action: torch.Tensor
    env_action: torch.Tensor
    attenuated_command: torch.Tensor
    residual: torch.Tensor
    gate: torch.Tensor
    command_scale: torch.Tensor

    @property
    def safe_command(self) -> torch.Tensor:
        """Compatibility alias; final hardware safety belongs to the runtime guard."""
        return self.attenuated_command


@dataclass(frozen=True)
class RecoveryProposal:
    """Recovery output before the second frozen nominal-actor pass."""

    raw_policy_action: torch.Tensor
    requested_command: torch.Tensor
    attenuated_command: torch.Tensor
    residual: torch.Tensor
    gate: torch.Tensor
    command_scale: torch.Tensor


def _validate_last_dim(tensor: torch.Tensor, expected: int, name: str) -> None:
    if tensor.ndim == 0 or tensor.shape[-1] != expected:
        got = tuple(tensor.shape)
        raise ValueError(f"{name} must have last dimension {expected}, got {got}")


def _validate_tensor_group(named_tensors: dict[str, torch.Tensor]) -> None:
    tensors = list(named_tensors.values())
    for name, tensor in named_tensors.items():
        if not torch.is_floating_point(tensor):
            raise TypeError(f"{name} must use a floating dtype, got {tensor.dtype}")
        if not torch.isfinite(tensor).all().item():
            raise ValueError(f"{name} must contain only finite values")
    reference = tensors[0]
    for name, tensor in list(named_tensors.items())[1:]:
        if tensor.dtype != reference.dtype:
            raise TypeError(
                f"All recovery tensors must have the same dtype; {name} has {tensor.dtype}, "
                f"expected {reference.dtype}"
            )
        if tensor.device != reference.device:
            raise ValueError(
                f"All recovery tensors must use the same device; {name} is on {tensor.device}, "
                f"expected {reference.device}"
            )


def _coerce_residual_limit(reference: torch.Tensor, residual_limit) -> torch.Tensor:
    contract = DEFAULT_RECOVERY_CONTRACT
    if isinstance(residual_limit, bool):
        raise TypeError("residual_limit must not be boolean")
    if isinstance(residual_limit, (float, int)):
        if not math.isfinite(float(residual_limit)) or float(residual_limit) <= 0:
            raise ValueError(f"residual_limit must be positive and finite, got {residual_limit!r}")
        return reference.new_full((contract.num_env_actions,), float(residual_limit))
    if not isinstance(residual_limit, torch.Tensor):
        raise TypeError("residual_limit must be a scalar or a 12-D tensor")
    _validate_last_dim(residual_limit, contract.num_env_actions, "residual_limit")
    if residual_limit.ndim != 1:
        raise ValueError("residual_limit tensor must be one-dimensional")
    if residual_limit.dtype != reference.dtype or residual_limit.device != reference.device:
        raise TypeError("residual_limit tensor must match action dtype and device")
    if not torch.isfinite(residual_limit).all().item() or not torch.all(residual_limit > 0).item():
        raise ValueError("residual_limit must contain only positive finite values")
    return residual_limit


def split_raw_recovery_action(
    raw_action: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split `[..., 16]` into residual logits, gate logit, and scale logits."""

    contract = DEFAULT_RECOVERY_CONTRACT
    _validate_last_dim(raw_action, contract.num_policy_actions, "raw recovery action")
    residual_end = contract.num_env_actions
    gate_end = residual_end + 1
    return (
        raw_action[..., :residual_end],
        raw_action[..., residual_end:gate_end],
        raw_action[..., gate_end:],
    )


def propose_recovery(
    requested_command: torch.Tensor,
    raw_action: torch.Tensor,
    residual_limit,
) -> RecoveryProposal:
    """Create attenuation and residual proposal before the second nominal pass."""

    contract = DEFAULT_RECOVERY_CONTRACT
    _validate_last_dim(requested_command, contract.num_commands, "requested command")
    _validate_last_dim(raw_action, contract.num_policy_actions, "raw recovery action")
    if requested_command.shape[:-1] != raw_action.shape[:-1]:
        raise ValueError("requested command and raw action must have identical leading dimensions")
    _validate_tensor_group({"requested command": requested_command, "raw action": raw_action})
    limit = _coerce_residual_limit(raw_action, residual_limit)

    residual_logits, gate_logit, scale_logits = split_raw_recovery_action(raw_action)
    gate = torch.sigmoid(gate_logit)
    command_scale = torch.sigmoid(scale_logits)
    residual = limit * gate * torch.tanh(residual_logits)
    attenuated_command = requested_command * command_scale
    return RecoveryProposal(
        raw_policy_action=raw_action,
        requested_command=requested_command,
        attenuated_command=attenuated_command,
        residual=residual,
        gate=gate,
        command_scale=command_scale,
    )


def replace_proprio_command(
    proprio: torch.Tensor, command: torch.Tensor
) -> torch.Tensor:
    """Clone proprio and replace its v_x/v_y/yaw command slice."""

    contract = DEFAULT_RECOVERY_CONTRACT
    _validate_last_dim(proprio, contract.num_proprio, "proprio")
    _validate_last_dim(command, contract.num_commands, "command")
    if proprio.shape[:-1] != command.shape[:-1]:
        raise ValueError("proprio and command must have identical leading dimensions")
    _validate_tensor_group({"proprio": proprio, "command": command})
    updated = proprio.clone()
    updated[..., contract.proprio_command_slice] = command
    return updated


def _apply_action_bounds(action: torch.Tensor, action_bounds) -> torch.Tensor:
    if action_bounds is None:
        return action
    if not isinstance(action_bounds, tuple) or len(action_bounds) != 2:
        raise TypeError("action_bounds must be a (minimum, maximum) tuple or None")
    lower, upper = action_bounds
    lower_t = torch.as_tensor(lower, dtype=action.dtype, device=action.device)
    upper_t = torch.as_tensor(upper, dtype=action.dtype, device=action.device)
    if lower_t.ndim > 1 or upper_t.ndim > 1:
        raise ValueError("action bounds must be scalar or one-dimensional")
    if lower_t.ndim == 1:
        _validate_last_dim(lower_t, action.shape[-1], "lower action bound")
    if upper_t.ndim == 1:
        _validate_last_dim(upper_t, action.shape[-1], "upper action bound")
    if not torch.isfinite(lower_t).all().item() or not torch.isfinite(upper_t).all().item():
        raise ValueError("action bounds must be finite")
    if not torch.all(lower_t < upper_t).item():
        raise ValueError("every lower action bound must be smaller than its upper bound")
    return torch.maximum(torch.minimum(action, upper_t), lower_t)


def compose_recovery_execution(
    nominal_safe_action: torch.Tensor,
    proposal: RecoveryProposal,
    *,
    action_bounds=None,
    recovery_enabled: bool = True,
) -> RecoveryAction:
    """Compose execution after nominal actor has consumed attenuated command."""

    contract = DEFAULT_RECOVERY_CONTRACT
    _validate_last_dim(nominal_safe_action, contract.num_env_actions, "nominal safe action")
    if nominal_safe_action.shape[:-1] != proposal.raw_policy_action.shape[:-1]:
        raise ValueError("nominal safe action and recovery proposal leading dimensions differ")
    _validate_tensor_group(
        {
            "nominal safe action": nominal_safe_action,
            "requested command": proposal.requested_command,
            "raw action": proposal.raw_policy_action,
        }
    )
    if not isinstance(recovery_enabled, bool):
        raise TypeError("recovery_enabled must be boolean")

    if recovery_enabled:
        env_action = _apply_action_bounds(nominal_safe_action + proposal.residual, action_bounds)
        attenuated_command = proposal.attenuated_command
        residual = proposal.residual
        gate = proposal.gate
        command_scale = proposal.command_scale
    else:
        # Exact clean-anchor bypass: no new clamp or attenuation is allowed.
        env_action = nominal_safe_action
        attenuated_command = proposal.requested_command
        residual = torch.zeros_like(proposal.residual)
        gate = torch.zeros_like(proposal.gate)
        command_scale = torch.ones_like(proposal.command_scale)

    return RecoveryAction(
        raw_policy_action=proposal.raw_policy_action,
        env_action=env_action,
        attenuated_command=attenuated_command,
        residual=residual,
        gate=gate,
        command_scale=command_scale,
    )


def compose_recovery_action(
    nominal_safe_action: torch.Tensor,
    requested_command: torch.Tensor,
    raw_action: torch.Tensor,
    residual_limit,
    *,
    action_bounds=None,
    recovery_enabled: bool = True,
) -> RecoveryAction:
    """Convenience wrapper when the caller already has second-pass nominal action.

    Args:
        nominal_safe_action: Frozen nominal output after command attenuation.
        requested_command: Requested `(vx, vy, yaw_rate)` shaped `[..., 3]`.
        raw_action: Raw sample from the recovery Gaussian shaped `[..., 16]`.
        residual_limit: Positive scalar or 12-D per-joint normalized limit.
        action_bounds: Adapter-probed normalized action bounds, or None for no new clamp.
        recovery_enabled: False is an exact clean-anchor legacy bypass.
    """
    proposal = propose_recovery(requested_command, raw_action, residual_limit)
    return compose_recovery_execution(
        nominal_safe_action,
        proposal,
        action_bounds=action_bounds,
        recovery_enabled=recovery_enabled,
    )


def _logit(probability: float) -> float:
    if not 0.0 < probability < 1.0:
        raise ValueError(f"Probability must be strictly between zero and one, got {probability}")
    value = torch.tensor(float(probability), dtype=torch.float64)
    return float(torch.logit(value).item())


def warm_start_recovery_bias(
    max_initial_gate: float = 0.01,
    min_initial_command_scale: float = 0.99,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return a near-neutral mean bias; this is not the exact clean bypass."""

    contract = DEFAULT_RECOVERY_CONTRACT
    if not torch.empty((), dtype=dtype).is_floating_point():
        raise TypeError(f"warm-start bias requires a floating dtype, got {dtype}")
    bias = torch.zeros(contract.num_policy_actions, dtype=dtype, device=device)
    bias[contract.num_env_actions] = _logit(max_initial_gate)
    bias[contract.num_env_actions + 1 :] = _logit(min_initial_command_scale)
    return bias


def initial_recovery_bias(*args, **kwargs) -> torch.Tensor:
    """Backward-compatible alias for :func:`warm_start_recovery_bias`."""

    return warm_start_recovery_bias(*args, **kwargs)
