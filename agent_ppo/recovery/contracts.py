"""Dimension and state contracts shared by recovery training and deployment."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Real


@dataclass(frozen=True)
class RecoveryContract:
    """Static tensor dimensions for the first robust-recovery policy version."""

    contract_name: str = "robust_loco"
    contract_version: int = 1
    num_proprio: int = 45
    num_geometry_latent: int = 32
    num_nominal_actions: int = 12
    num_tracking_errors: int = 12
    num_policy_actions: int = 16
    num_env_actions: int = 12
    num_commands: int = 3
    lstm_layers: int = 2
    lstm_hidden_size: int = 64
    proprio_command_start: int = 6
    proprio_command_end: int = 9
    deploy_batch_size: int = 1
    deploy_dtype: str = "float32"
    normalized_action_scale: float = 0.25
    joint_order: tuple[str, ...] = (
        "FL_hip",
        "FL_thigh",
        "FL_calf",
        "FR_hip",
        "FR_thigh",
        "FR_calf",
        "RL_hip",
        "RL_thigh",
        "RL_calf",
        "RR_hip",
        "RR_thigh",
        "RR_calf",
    )
    tracking_error_semantics: str = (
        "target_q_from_policy_issued_action[t-1]-measured_q[t]"
    )

    @property
    def num_recovery_inputs(self) -> int:
        return (
            self.num_proprio
            + self.num_geometry_latent
            + self.num_nominal_actions
            + self.num_tracking_errors
        )

    @property
    def proprio_command_slice(self) -> slice:
        return slice(self.proprio_command_start, self.proprio_command_end)

    def recovery_state_shape(self, batch_size: int) -> tuple[int, int, int]:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
        return (self.lstm_layers, batch_size, self.lstm_hidden_size)

    def canonical_dict(self) -> dict:
        """Return the stable semantic payload used in checkpoint fingerprints."""
        return {
            "contract_name": self.contract_name,
            "contract_version": self.contract_version,
            "num_proprio": self.num_proprio,
            "num_geometry_latent": self.num_geometry_latent,
            "num_nominal_actions": self.num_nominal_actions,
            "num_tracking_errors": self.num_tracking_errors,
            "num_recovery_inputs": self.num_recovery_inputs,
            "num_policy_actions": self.num_policy_actions,
            "num_env_actions": self.num_env_actions,
            "num_commands": self.num_commands,
            "lstm_layers": self.lstm_layers,
            "lstm_hidden_size": self.lstm_hidden_size,
            "proprio_command_start": self.proprio_command_start,
            "proprio_command_end": self.proprio_command_end,
            "deploy_batch_size": self.deploy_batch_size,
            "deploy_dtype": self.deploy_dtype,
            "normalized_action_scale": self.normalized_action_scale,
            "joint_order": list(self.joint_order),
            "tracking_error_semantics": self.tracking_error_semantics,
        }

    def fingerprint(self) -> str:
        payload = json.dumps(
            self.canonical_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def validate(self) -> None:
        fields = {
            "num_proprio": self.num_proprio,
            "num_geometry_latent": self.num_geometry_latent,
            "num_nominal_actions": self.num_nominal_actions,
            "num_tracking_errors": self.num_tracking_errors,
            "num_policy_actions": self.num_policy_actions,
            "num_env_actions": self.num_env_actions,
            "num_commands": self.num_commands,
            "lstm_layers": self.lstm_layers,
            "lstm_hidden_size": self.lstm_hidden_size,
        }
        invalid_types = {
            name: value
            for name, value in fields.items()
            if isinstance(value, bool) or not isinstance(value, int)
        }
        if invalid_types:
            raise TypeError(f"Recovery dimensions must be integers, got {invalid_types}")
        invalid = {name: value for name, value in fields.items() if value <= 0}
        if invalid:
            raise ValueError(f"Recovery dimensions must be positive, got {invalid}")
        if self.num_policy_actions != self.num_env_actions + 1 + self.num_commands:
            raise ValueError(
                "Recovery policy action must contain env residuals, one gate, "
                "and one scale per command"
            )
        if self.num_nominal_actions != self.num_env_actions:
            raise ValueError("Nominal and environment action dimensions must match")
        if self.num_tracking_errors != self.num_env_actions:
            raise ValueError("Tracking-error and environment action dimensions must match")
        if self.num_commands != 3:
            raise ValueError("Robust locomotion v1 requires exactly three command channels")
        if self.num_recovery_inputs != 101:
            raise ValueError("Robust locomotion v1 recovery input must be 101-D")
        if self.proprio_command_end - self.proprio_command_start != self.num_commands:
            raise ValueError("Proprio command slice does not match command dimension")
        if not 0 <= self.proprio_command_start < self.proprio_command_end <= self.num_proprio:
            raise ValueError("Proprio command slice is outside the proprio observation")
        if len(self.joint_order) != self.num_env_actions:
            raise ValueError("Joint order length must match environment action dimension")
        if len(set(self.joint_order)) != len(self.joint_order):
            raise ValueError("Joint order entries must be unique")
        if (
            isinstance(self.normalized_action_scale, bool)
            or not isinstance(self.normalized_action_scale, Real)
            or not math.isfinite(float(self.normalized_action_scale))
            or float(self.normalized_action_scale) <= 0.0
        ):
            raise ValueError("normalized_action_scale must be finite and positive")
        if self.deploy_dtype != "float32" or self.deploy_batch_size != 1:
            raise ValueError("Robust locomotion v1 deployment ABI is fixed float32 batch one")


DEFAULT_RECOVERY_CONTRACT = RecoveryContract()
DEFAULT_RECOVERY_CONTRACT.validate()
