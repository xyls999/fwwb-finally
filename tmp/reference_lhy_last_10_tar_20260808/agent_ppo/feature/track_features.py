"""Compact public-state features for robust Track navigation."""

import torch


def _zeros(env, feature_dim):
    return torch.zeros(env.num_envs, feature_dim, device=env.device)


def _sensor_grid(env, name):
    """Return a finite [N, lateral, forward] relative-height ray grid."""
    try:
        sensor = env.scene.sensors.get(name)
        data = sensor.data
        scan = data.pos_w[:, 2:3] - data.ray_hits_w[..., 2]
    except Exception:
        return None
    scan = torch.nan_to_num(scan, nan=0.0, posinf=0.0, neginf=0.0)
    rays = int(scan.shape[-1])
    if rays == 256:
        rows, cols = 16, 16
    elif rays == 143:
        rows, cols = 13, 11
    else:
        side = int(rays**0.5)
        if side * side != rays:
            return None
        rows, cols = side, side
    return (-scan).reshape(scan.shape[0], rows, cols)


def _goal_features(env):
    goal_positions = getattr(env, "goal_positions", None)
    if goal_positions is None:
        return torch.zeros(env.num_envs, 3, device=env.device)
    try:
        robot = env.scene["robot"]
        root_pos = robot.data.root_pos_w
        quat = robot.data.root_quat_w
    except Exception:
        return torch.zeros(env.num_envs, 3, device=env.device)

    delta_w = goal_positions[:, :2] - root_pos[:, :2]
    qw, qx, qy, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    yaw = torch.atan2(
        2.0 * (qw * qz + qx * qy),
        1.0 - 2.0 * (qy * qy + qz * qz),
    )
    cos_yaw = torch.cos(yaw)
    sin_yaw = torch.sin(yaw)
    local_x = cos_yaw * delta_w[:, 0] + sin_yaw * delta_w[:, 1]
    local_y = -sin_yaw * delta_w[:, 0] + cos_yaw * delta_w[:, 1]
    distance = torch.linalg.norm(delta_w, dim=1)
    return torch.stack(
        (
            torch.clamp(local_x / 10.0, -1.0, 1.0),
            torch.clamp(local_y / 10.0, -1.0, 1.0),
            torch.clamp(distance / 20.0, 0.0, 1.0),
        ),
        dim=1,
    )


def _obstacle_features(env):
    grid = _sensor_grid(env, "nav_scanner")
    if grid is None:
        grid = _sensor_grid(env, "height_scanner")
    if grid is None:
        return torch.zeros(env.num_envs, 3, device=env.device)

    floor = torch.quantile(grid.flatten(1), 0.20, dim=1).view(-1, 1, 1)
    relative = grid - floor
    rows, cols = relative.shape[1], relative.shape[2]
    front_cols = max(1, min(6, cols))
    side_width = max(1, rows // 4)
    center = rows // 2
    body_start = max(0, center - side_width)
    body_end = min(rows, center + side_width)

    def wall_score(sector):
        return torch.sigmoid((sector - 0.24) / 0.08).mean(dim=(1, 2))

    front = wall_score(relative[:, body_start:body_end, :front_cols])
    left = wall_score(relative[:, :side_width, :front_cols])
    right = wall_score(relative[:, -side_width:, :front_cols])
    return torch.stack((front, left, right), dim=1)


def _roughness_feature(env):
    grid = _sensor_grid(env, "height_scanner")
    if grid is None:
        return torch.zeros(env.num_envs, 1, device=env.device)
    dx = torch.abs(grid[:, :, 1:] - grid[:, :, :-1]).flatten(1)
    dy = torch.abs(grid[:, 1:, :] - grid[:, :-1, :]).flatten(1)
    edges = torch.cat((dx, dy), dim=1)
    roughness = torch.quantile(edges, 0.85, dim=1)
    return torch.clamp(roughness / 0.20, 0.0, 1.0).unsqueeze(1)


def build_track_features(env, feature_dim):
    """Build [goal xyz, front/left/right obstacle, roughness] features."""
    if feature_dim <= 0:
        return None
    if feature_dim != 7:
        return _zeros(env, feature_dim)
    return torch.cat(
        (_goal_features(env), _obstacle_features(env), _roughness_feature(env)),
        dim=1,
    )
