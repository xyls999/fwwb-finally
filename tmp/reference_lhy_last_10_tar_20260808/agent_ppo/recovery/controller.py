"""Pure orchestration for the two-pass nominal/recovery causal graph."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from agent_ppo.model.recovery_actor_critic import LSTMState, RecoveryActorCritic
from agent_ppo.recovery.action_transform import (
    RecoveryAction,
    compose_recovery_execution,
    propose_recovery,
    replace_proprio_command,
)
from agent_ppo.recovery.contracts import DEFAULT_RECOVERY_CONTRACT


@dataclass(frozen=True)
class PreparedRecovery:
    proprio: torch.Tensor
    geometry_latent: torch.Tensor
    requested_command: torch.Tensor
    nominal_requested: torch.Tensor
    tracking_error: torch.Tensor
    recovery_features: torch.Tensor


@dataclass(frozen=True)
class RecoveryExecution:
    action: RecoveryAction
    nominal_safe: torch.Tensor


@dataclass(frozen=True)
class RecoveryPrediction:
    policy_sample_u16: torch.Tensor
    policy_action12: torch.Tensor
    executed_command: torch.Tensor
    value: torch.Tensor
    log_prob: torch.Tensor
    action_mean: torch.Tensor
    action_std: torch.Tensor
    pre_action_hidden_state: LSTMState
    prepared: PreparedRecovery
    execution: RecoveryExecution


class RecoveryPolicyController:
    """Execute recovery inference without leaking transformed actions into PPO."""

    def __init__(
        self,
        model: RecoveryActorCritic,
        *,
        residual_limit,
        action_bounds=None,
        action_scale: float = 0.25,
    ) -> None:
        if not isinstance(model, RecoveryActorCritic):
            raise TypeError("model must be a RecoveryActorCritic")
        if isinstance(action_scale, bool) or not isinstance(action_scale, (float, int)):
            raise TypeError("action_scale must be a positive scalar")
        if float(action_scale) <= 0:
            raise ValueError("action_scale must be positive")
        self.model = model
        self.residual_limit = residual_limit
        self.action_bounds = action_bounds
        self.action_scale = float(action_scale)
        self.contract = DEFAULT_RECOVERY_CONTRACT

    def tracking_error(
        self,
        proprio: torch.Tensor,
        previous_issued_action: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.model._validate_component(proprio, self.contract.num_proprio, "proprio")
        measured_joint_position = proprio[..., 9:21]
        if previous_issued_action is None:
            previous_issued_action = proprio[..., 33:45]
        self.model._validate_component(
            previous_issued_action,
            self.contract.num_env_actions,
            "previous_issued_action",
        )
        if previous_issued_action.shape[:-1] != proprio.shape[:-1]:
            raise ValueError("previous issued action and proprio leading dimensions differ")
        return self.action_scale * previous_issued_action - measured_joint_position

    def prepare(
        self,
        proprio: torch.Tensor,
        geometry_observation: torch.Tensor,
        *,
        previous_issued_action: torch.Tensor | None = None,
    ) -> PreparedRecovery:
        geometry_latent = self.model.encode_nominal_geometry(geometry_observation)
        requested_command = proprio[..., self.contract.proprio_command_slice]
        nominal_requested = self.model.compute_nominal_requested(proprio, geometry_latent)
        tracking_error = self.tracking_error(proprio, previous_issued_action)
        recovery_features = self.model.build_recovery_features(
            proprio,
            geometry_latent,
            nominal_requested,
            tracking_error,
        )
        return PreparedRecovery(
            proprio=proprio,
            geometry_latent=geometry_latent,
            requested_command=requested_command,
            nominal_requested=nominal_requested,
            tracking_error=tracking_error,
            recovery_features=recovery_features,
        )

    def execute(
        self,
        prepared: PreparedRecovery,
        policy_sample_u16: torch.Tensor,
        *,
        recovery_enabled: bool = True,
    ) -> RecoveryExecution:
        proposal = propose_recovery(
            prepared.requested_command,
            policy_sample_u16,
            self.residual_limit,
        )
        command_for_nominal = (
            proposal.attenuated_command
            if recovery_enabled
            else prepared.requested_command
        )
        safe_proprio = replace_proprio_command(prepared.proprio, command_for_nominal)
        nominal_safe = self.model.compute_nominal_requested(
            safe_proprio, prepared.geometry_latent
        )
        action = compose_recovery_execution(
            nominal_safe,
            proposal,
            action_bounds=self.action_bounds,
            recovery_enabled=recovery_enabled,
        )
        return RecoveryExecution(action=action, nominal_safe=nominal_safe)

    def predict(
        self,
        proprio: torch.Tensor,
        geometry_observation: torch.Tensor,
        critic_observation: torch.Tensor,
        *,
        previous_issued_action: torch.Tensor | None = None,
        deterministic: bool = False,
        recovery_enabled: bool = True,
    ) -> RecoveryPrediction:
        prepared = self.prepare(
            proprio,
            geometry_observation,
            previous_issued_action=previous_issued_action,
        )
        pre_state = self.model.get_hidden_states()
        if pre_state is None:
            pre_state = self.model.initial_hidden_state(
                prepared.recovery_features.shape[0], prepared.recovery_features
            )
        if deterministic:
            policy_sample_u16 = self.model.act_inference(prepared.recovery_features)
        else:
            policy_sample_u16 = self.model.act(prepared.recovery_features)
        execution = self.execute(
            prepared,
            policy_sample_u16,
            recovery_enabled=recovery_enabled,
        )
        log_prob = self.model.get_actions_log_prob(policy_sample_u16).unsqueeze(-1)
        value = self.model.evaluate(critic_observation)
        return RecoveryPrediction(
            policy_sample_u16=policy_sample_u16,
            policy_action12=execution.action.env_action,
            executed_command=execution.action.attenuated_command,
            value=value,
            log_prob=log_prob,
            action_mean=self.model.action_mean.detach(),
            action_std=self.model.action_std.detach(),
            pre_action_hidden_state=(pre_state[0].detach(), pre_state[1].detach()),
            prepared=prepared,
            execution=execution,
        )

    def reset(self, dones: torch.Tensor | None = None) -> None:
        self.model.reset(dones)
