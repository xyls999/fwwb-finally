"""Versioned experimental eight-I/O wrapper for robust locomotion.

This is **not** the legacy ABI: cmd/clearance/nav state semantics change and a
matching C++ runtime is required.  Export it as `policy_robust_v1.onnx` only.
"""

from __future__ import annotations

import math
import torch
from torch import nn

from agent_ppo.model.recovery_actor_critic import RecoveryActorCritic
from agent_ppo.model.vision_encoder import VisionEncoder
from agent_ppo.recovery.action_transform import (
    compose_recovery_execution,
    propose_recovery,
    replace_proprio_command,
)
from agent_ppo.recovery.contracts import DEFAULT_RECOVERY_CONTRACT


INPUT_NAMES = (
    "depth",
    "proprio",
    "goal",
    "loco_h",
    "loco_c",
    "nav_h",
    "nav_c",
    "cmd_override",
)
OUTPUT_NAMES = (
    "cmd",
    "cmd_raw",
    "clearance",
    "joint",
    "loco_h_out",
    "loco_c_out",
    "nav_h_out",
    "nav_c_out",
)


class RobustLocoV1Wrapper(nn.Module):
    contract_version = "robust_loco_v1"

    def __init__(
        self,
        vision_encoder: VisionEncoder,
        recovery_model: RecoveryActorCritic,
        *,
        residual_limit: float = 0.2,
        action_scale: float = 0.25,
        action_min: float = -1.0,
        action_max: float = 1.0,
    ) -> None:
        super().__init__()
        if not vision_encoder.use_lstm:
            raise ValueError("robust deployment requires recurrent VisionEncoder")
        if vision_encoder.rnn_output_dim != recovery_model.num_geometry_latent:
            raise ValueError("vision and recovery geometry latent dimensions differ")
        values = {
            "residual_limit": residual_limit,
            "action_scale": action_scale,
            "action_min": action_min,
            "action_max": action_max,
        }
        if any(
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isfinite(float(value))
            for value in values.values()
        ):
            raise ValueError("deployment control constants must be finite scalars")
        if float(residual_limit) <= 0.0:
            raise ValueError("residual_limit must be positive")
        if float(action_scale) != DEFAULT_RECOVERY_CONTRACT.normalized_action_scale:
            raise ValueError("action_scale does not match robust-loco-v1 contract")
        if float(action_min) >= float(action_max):
            raise ValueError("action_min must be smaller than action_max")
        self.vision_encoder = vision_encoder
        self.recovery_model = recovery_model
        self.residual_limit = float(residual_limit)
        self.action_scale = float(action_scale)
        self.action_min = float(action_min)
        self.action_max = float(action_max)
        self.eval()

    def forward(
        self,
        depth: torch.Tensor,
        proprio: torch.Tensor,
        goal: torch.Tensor,
        loco_h: torch.Tensor,
        loco_c: torch.Tensor,
        nav_h: torch.Tensor,
        nav_c: torch.Tensor,
        cmd_override: torch.Tensor,
    ):
        # Tensor operations are deliberately inside the exported graph.  The
        # Python-side validation in shared training helpers is trace-time only.
        depth = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        proprio = torch.nan_to_num(proprio, nan=0.0, posinf=0.0, neginf=0.0)
        goal = torch.nan_to_num(goal, nan=0.0, posinf=0.0, neginf=0.0)
        loco_h = torch.nan_to_num(loco_h, nan=0.0, posinf=0.0, neginf=0.0)
        loco_c = torch.nan_to_num(loco_c, nan=0.0, posinf=0.0, neginf=0.0)
        nav_h = torch.nan_to_num(nav_h, nan=0.0, posinf=0.0, neginf=0.0)
        nav_c = torch.nan_to_num(nav_c, nan=0.0, posinf=0.0, neginf=0.0)
        cmd_override = torch.nan_to_num(
            cmd_override, nan=0.0, posinf=0.0, neginf=0.0
        )
        requested_command = cmd_override[:, :3]
        requested_proprio = replace_proprio_command(proprio, requested_command)
        geometry_latent, loco_h_out, loco_c_out = self.vision_encoder.forward_with_state(
            depth, requested_proprio, loco_h, loco_c
        )
        nominal_requested = self.recovery_model.compute_nominal_requested(
            requested_proprio, geometry_latent
        )
        tracking_error = (
            self.action_scale * requested_proprio[:, 33:45]
            - requested_proprio[:, 9:21]
        )
        recovery_features = self.recovery_model.build_recovery_features(
            requested_proprio,
            geometry_latent,
            nominal_requested,
            tracking_error,
        )
        sequence = self.recovery_model.forward_sequence(
            recovery_features.unsqueeze(0),
            (nav_h, nav_c),
            episode_starts=None,
        )
        raw_mean = sequence.mean.squeeze(0)
        proposal = propose_recovery(
            requested_command, raw_mean, self.residual_limit
        )
        attenuated_proprio = replace_proprio_command(
            requested_proprio, proposal.attenuated_command
        )
        nominal_safe = self.recovery_model.compute_nominal_requested(
            attenuated_proprio, geometry_latent
        )
        execution = compose_recovery_execution(
            nominal_safe,
            proposal,
            action_bounds=(self.action_min, self.action_max),
            recovery_enabled=True,
        )
        risk = torch.clamp(
            tracking_error.abs().amax(dim=-1, keepdim=True) / 0.5,
            min=0.0,
            max=1.0,
        )
        clearance = torch.cat(
            (
                risk,
                execution.gate,
                execution.command_scale.amin(dim=-1, keepdim=True),
            ),
            dim=-1,
        )
        # Keep goal in the graph without assigning it control semantics in loco.
        cmd_raw = requested_command + goal[:, :1] * 0.0
        outputs = (
            execution.attenuated_command,
            cmd_raw,
            clearance,
            execution.env_action,
            loco_h_out,
            loco_c_out,
            sequence.final_hidden_state[0],
            sequence.final_hidden_state[1],
        )
        return tuple(
            torch.nan_to_num(output, nan=0.0, posinf=0.0, neginf=0.0)
            for output in outputs
        )
