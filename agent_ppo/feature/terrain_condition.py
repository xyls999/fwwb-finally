# -*- coding: UTF-8 -*-
"""Terrain-conditioning observation features for Track navigation."""

import torch


TERRAIN_CONDITION_DIM = 18
_BASE_PROPRIO_DIM = 45
_BASE_SCAN_DIM = 256
_TRACK_SEGMENTS = 5
_LEVEL_COUNT = 10


def _zeros(env, feature_dim: int) -> torch.Tensor:
    return torch.zeros(env.num_envs, feature_dim, device=env.device)


def _safe_long_tensor(value, env) -> torch.Tensor | None:
    if value is None or not hasattr(value, "shape"):
        return None
    if value.shape[0] != env.num_envs:
        return None
    return value.to(device=env.device).long()


def _terrain_level(env) -> torch.Tensor:
    """Return a best-effort L0-L9 difficulty label for each env."""
    terrain = getattr(getattr(env, "scene", None), "terrain", None)
    levels = _safe_long_tensor(getattr(terrain, "terrain_levels", None), env)
    types = _safe_long_tensor(getattr(terrain, "terrain_types", None), env)

    # In standard terrain, terrain_levels is the difficulty row.  In Track mode
    # some generators encode difficulty in terrain_types/columns instead, while
    # terrain_levels can stay all zero.  Prefer the tensor that actually varies.
    if levels is not None:
        level_has_signal = bool((levels.max() > 0).item()) if levels.numel() else False
        if level_has_signal or types is None:
            return torch.clamp(levels, 0, _LEVEL_COUNT - 1)
    if types is not None:
        return torch.clamp(types, 0, _LEVEL_COUNT - 1)
    if levels is not None:
        return torch.clamp(levels, 0, _LEVEL_COUNT - 1)
    return torch.zeros(env.num_envs, dtype=torch.long, device=env.device)


def _track_segment(env) -> torch.Tensor:
    """Estimate which of the five track segments the robot is currently in."""
    try:
        robot = env.scene["robot"]
        root_x = robot.data.root_pos_w[:, 0]
    except Exception:
        return torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    goal_positions = getattr(env, "goal_positions", None)
    if goal_positions is None or not hasattr(goal_positions, "shape") or goal_positions.shape[0] != env.num_envs:
        return torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    final_x = goal_positions[:, 0].to(device=env.device, dtype=root_x.dtype)
    denom = torch.clamp(torch.abs(final_x), min=1.0)
    progress = torch.clamp(root_x / denom, 0.0, 0.999)
    return torch.clamp((progress * _TRACK_SEGMENTS).long(), 0, _TRACK_SEGMENTS - 1)


def _scan_roughness(base_obs: torch.Tensor, env) -> torch.Tensor:
    """Summarize the 16x16 height scan as roughness and local height change."""
    if base_obs is None or not hasattr(base_obs, "shape"):
        return torch.zeros(env.num_envs, 2, device=env.device)
    scan_end = _BASE_PROPRIO_DIM + _BASE_SCAN_DIM
    if base_obs.shape[-1] < scan_end:
        return torch.zeros(env.num_envs, 2, device=base_obs.device)

    scan = base_obs[:, _BASE_PROPRIO_DIM:scan_end]
    scan = torch.nan_to_num(scan, nan=0.0, posinf=0.0, neginf=0.0)
    scan = scan.reshape(scan.shape[0], 16, 16)

    height_magnitude = torch.clamp(scan.abs().mean(dim=(1, 2)) / 1.0, 0.0, 1.0)
    dx = torch.abs(scan[:, :, 1:] - scan[:, :, :-1]).mean(dim=(1, 2))
    dy = torch.abs(scan[:, 1:, :] - scan[:, :-1, :]).mean(dim=(1, 2))
    local_change = torch.clamp((dx + dy) / 0.70, 0.0, 1.0)
    return torch.stack((height_magnitude, local_change), dim=1)


def terrain_condition_features(env, base_obs: torch.Tensor, feature_dim: int) -> torch.Tensor | None:
    """Build terrain context features appended to policy and critic observations.

    Layout for ``TERRAIN_CONDITION_DIM=18``:
      0      : normalized difficulty level, L / 9
      1..10  : L0-L9 one-hot
      11..15 : estimated track segment one-hot
      16..17 : height-scan roughness summary
    """
    if feature_dim <= 0:
        return None
    if feature_dim != TERRAIN_CONDITION_DIM:
        return _zeros(env, feature_dim)

    level = _terrain_level(env)
    level_norm = level.float().unsqueeze(1) / float(_LEVEL_COUNT - 1)
    level_onehot = torch.nn.functional.one_hot(level, num_classes=_LEVEL_COUNT).float()

    segment = _track_segment(env)
    segment_onehot = torch.nn.functional.one_hot(segment, num_classes=_TRACK_SEGMENTS).float()

    roughness = _scan_roughness(base_obs, env).to(device=env.device)
    return torch.cat((level_norm, level_onehot, segment_onehot, roughness), dim=1)
