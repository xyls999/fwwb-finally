# -*- coding: UTF-8 -*-
"""UWB goal guidance and arrival-stop gating for Track velocity commands.

The Track policy receives the goal in its last three public observations as
``[local_x / 10m, local_y / 10m, distance / 20m]``.  This module keeps the
velocity command consistent with those features: turn toward the goal, slow
down near it, and latch a full stop inside the arrival radius.
"""

from __future__ import annotations

import torch


DEFAULT_GOAL_START = 301


def _goal_geometry_from_obs(obs, goal_start: int):
    if obs is None or not hasattr(obs, "shape") or obs.shape[-1] < goal_start + 3:
        return None
    local_xy = obs[:, goal_start:goal_start + 2] * 10.0
    distance = torch.clamp(obs[:, goal_start + 2] * 20.0, min=0.0)
    finite = torch.isfinite(local_xy).all(dim=1) & torch.isfinite(distance)
    local_xy = torch.nan_to_num(local_xy, nan=0.0, posinf=0.0, neginf=0.0)
    distance = torch.nan_to_num(distance, nan=0.0, posinf=0.0, neginf=0.0)
    bearing = torch.atan2(local_xy[:, 1], local_xy[:, 0])
    # An all-zero feature is also the observation fallback when no UWB goal is
    # available.  Do not interpret that initial fallback as an arrived goal.
    nonzero = (distance > 1.0e-4) | (torch.linalg.norm(local_xy, dim=1) > 1.0e-4)
    return distance, bearing, finite & nonzero


def apply_goal_command_gate(
    command,
    obs,
    rl_nav_conf: dict | None = None,
    *,
    state: dict | None = None,
    update_state: bool = True,
    goal_start: int = DEFAULT_GOAL_START,
):
    """Apply goal-facing yaw and a hysteretic arrival stop to ``command``.

    The defaults deliberately match the official TrackNav 0.6 m completion
    radius and the real UWB outer controller's 0.4 rad/s yaw limit.  Optional
    ``rl_navigation`` keys may override them without making configuration a
    requirement.
    """
    conf = rl_nav_conf or {}
    goal_start = int(conf.get("goal_start", goal_start))
    geometry = _goal_geometry_from_obs(obs, goal_start)
    if geometry is None or command is None or command.shape[-1] < 3:
        return command, {}

    distance, bearing, valid = geometry
    command = command.clone()
    enter_distance = max(float(conf.get("goal_stop_distance", 0.60)), 0.0)
    exit_distance = max(
        float(conf.get("goal_stop_exit_distance", enter_distance + 0.20)),
        enter_distance,
    )
    slow_distance = max(
        float(conf.get("goal_slow_distance", 1.40)),
        enter_distance + 1.0e-6,
    )
    yaw_gain = max(float(conf.get("goal_command_yaw_gain", 0.80)), 0.0)
    yaw_limit = max(float(conf.get("goal_command_yaw_limit", 0.40)), 0.0)
    yaw_deadband = max(float(conf.get("goal_command_yaw_deadband", 0.08)), 0.0)
    turn_in_place_angle = max(
        float(conf.get("goal_command_turn_in_place_angle", 1.0472)),
        yaw_deadband,
    )

    previous = None
    if state is not None:
        candidate = state.get("goal_reached")
        if (
            torch.is_tensor(candidate)
            and candidate.shape == distance.shape
            and candidate.device == distance.device
        ):
            previous = candidate.bool()
    if previous is None:
        previous = torch.zeros_like(valid)

    reached_now = valid & (distance <= enter_distance)
    reached = reached_now | (previous & ((~valid) | (distance < exit_distance)))
    if state is not None and update_state:
        state["goal_reached"] = reached.detach().clone()

    active = valid & (~reached)
    distance_scale = torch.clamp(
        (distance - enter_distance) / (slow_distance - enter_distance),
        min=0.0,
        max=1.0,
    )
    heading_scale = torch.clamp(torch.cos(bearing), min=0.0, max=1.0)
    can_advance = bearing.abs() < turn_in_place_angle
    guided_vx = command[:, 0] * distance_scale * heading_scale
    command[:, 0] = torch.where(active & can_advance, guided_vx, torch.zeros_like(guided_vx))
    command[:, 1] = 0.0

    yaw = torch.clamp(yaw_gain * bearing, min=-yaw_limit, max=yaw_limit)
    yaw = torch.where(bearing.abs() <= yaw_deadband, torch.zeros_like(yaw), yaw)
    command[:, 2] = torch.where(active, yaw, torch.zeros_like(yaw))

    return command, {
        "rl_goal_distance": distance.detach(),
        "rl_goal_bearing": bearing.detach(),
        "rl_goal_reached_ratio": reached.float().detach(),
        "rl_goal_command_vx": command[:, 0].detach(),
        "rl_goal_command_wz": command[:, 2].detach(),
    }


def reset_goal_command_state(state: dict | None, dones):
    """Clear arrival latches for completed/reset vector environments."""
    if state is None or dones is None or "goal_reached" not in state:
        return
    done_mask = dones.bool().view(-1)
    reached = state["goal_reached"]
    if reached.shape == done_mask.shape:
        reached[done_mask] = False
