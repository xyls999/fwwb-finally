"""Deployable UWB-goal to velocity-command adapter for Track LBC."""

from __future__ import annotations

import torch


def episode_reset_mask_from_proprio(
    proprio: torch.Tensor, atol: float = 1.0e-7
) -> torch.Tensor:
    """Detect Isaac auto-reset frames from documented proprio fields.

    The platform ``exploit`` contract does not include ``done``.  Isaac resets
    both ``joint_vel_rel[21:33]`` and ``last_action[33:45]`` to exact zeros, so
    their conjunction is a conservative per-environment reset marker.
    """
    if proprio.ndim != 2 or proprio.shape[1] < 45:
        raise ValueError(
            f"proprio must have shape [B,D>=45], got {tuple(proprio.shape)}"
        )
    joint_velocity = proprio[:, 21:33]
    last_action = proprio[:, 33:45]
    finite = torch.isfinite(joint_velocity).all(dim=1) & torch.isfinite(
        last_action
    ).all(dim=1)
    quiet = (joint_velocity.abs().amax(dim=1) <= float(atol)) & (
        last_action.abs().amax(dim=1) <= float(atol)
    )
    return finite & quiet


class GoalCommandAdapter:
    """Convert public three-value goal features into stable body commands.

    The input convention is ``[local_x/10m, local_y/10m, distance/20m]``.
    Only information available in simulation evaluation and on the real robot
    is used; in particular, this adapter must never read ``height_scan``.
    """

    def __init__(self, conf: dict | None, num_envs: int, device):
        conf = conf or {}
        self.enabled = bool(conf.get("enabled", True))
        self.max_vx = max(0.0, float(conf.get("max_vx", 0.55)))
        self.max_vy = max(0.0, float(conf.get("max_vy", 0.0)))
        self.max_wz = max(0.0, float(conf.get("max_wz", 0.40)))
        self.yaw_kp = max(0.0, float(conf.get("yaw_kp", 0.80)))
        self.yaw_deadband = max(0.0, float(conf.get("yaw_deadband_rad", 0.06)))
        self.yaw_ema_alpha = min(
            1.0, max(0.0, float(conf.get("yaw_ema_alpha", 0.22)))
        )
        self.stop_distance = max(0.0, float(conf.get("stop_distance", 0.20)))
        self.stop_exit_distance = max(
            self.stop_distance + 0.05,
            float(conf.get("stop_exit_distance", 0.50)),
        )
        self.slow_distance = max(
            self.stop_distance + 0.05,
            float(conf.get("slow_distance", 1.20)),
        )
        self.heading_slow_angle = max(
            1.0e-3, float(conf.get("heading_slow_angle_rad", 0.90))
        )
        self.min_heading_scale = min(
            1.0, max(0.0, float(conf.get("min_heading_scale", 0.15)))
        )
        self.maze_goal_distance = max(
            0.0, float(conf.get("maze_goal_distance_m", 20.0))
        )
        self.maze_max_vx = min(
            self.max_vx, max(0.0, float(conf.get("maze_max_vx", 0.22)))
        )
        self._goal_hold = torch.zeros(
            int(num_envs), dtype=torch.bool, device=torch.device(device)
        )
        self._yaw_command = torch.zeros(
            int(num_envs), dtype=torch.float32, device=torch.device(device)
        )

    def _ensure_state(self, goal: torch.Tensor) -> None:
        if (
            self._goal_hold.shape[0] != goal.shape[0]
            or self._goal_hold.device != goal.device
        ):
            self._goal_hold = torch.zeros(
                goal.shape[0], dtype=torch.bool, device=goal.device
            )
            self._yaw_command = torch.zeros(
                goal.shape[0], dtype=torch.float32, device=goal.device
            )

    def contract(self) -> dict:
        """Return the resolved deployable command projection parameters."""
        return {
            "enabled": self.enabled,
            "max_vx": self.max_vx,
            "max_vy": self.max_vy,
            "max_wz": self.max_wz,
            "yaw_kp": self.yaw_kp,
            "yaw_deadband_rad": self.yaw_deadband,
            "yaw_ema_alpha": self.yaw_ema_alpha,
            "stop_distance": self.stop_distance,
            "stop_exit_distance": self.stop_exit_distance,
            "slow_distance": self.slow_distance,
            "heading_slow_angle_rad": self.heading_slow_angle,
            "min_heading_scale": self.min_heading_scale,
            "maze_goal_distance_m": self.maze_goal_distance,
            "maze_max_vx": self.maze_max_vx,
        }

    def reset(self, dones: torch.Tensor | None = None) -> None:
        if dones is None:
            self._goal_hold.zero_()
            self._yaw_command.zero_()
            return
        mask = dones.to(device=self._goal_hold.device).bool().view(-1)
        if mask.numel() != self._goal_hold.numel():
            raise ValueError(
                f"goal-command reset has {mask.numel()} envs, "
                f"expected {self._goal_hold.numel()}"
            )
        self._goal_hold.masked_fill_(mask, False)
        self._yaw_command.masked_fill_(mask, 0.0)

    def __call__(
        self,
        goal: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if goal.ndim != 2 or goal.shape[1] != 3:
            raise ValueError(f"Track goal must have shape [B,3], got {tuple(goal.shape)}")
        self._ensure_state(goal)

        finite = torch.isfinite(goal).all(dim=1)
        if valid is None:
            valid = finite
        else:
            valid = valid.to(device=goal.device).bool().view(-1) & finite
            if valid.numel() != goal.shape[0]:
                raise ValueError("goal validity mask does not match batch size")

        safe_goal = torch.where(finite.unsqueeze(1), goal, torch.zeros_like(goal))
        xy_m = safe_goal[:, :2] * 10.0
        bearing = torch.atan2(xy_m[:, 1], xy_m[:, 0])
        distance = torch.clamp(safe_goal[:, 2] * 20.0, min=0.0)

        next_hold = torch.where(
            distance <= self.stop_distance,
            torch.ones_like(self._goal_hold),
            torch.where(
                distance >= self.stop_exit_distance,
                torch.zeros_like(self._goal_hold),
                self._goal_hold,
            ),
        )
        self._goal_hold = torch.where(valid, next_hold, self._goal_hold)

        distance_scale = torch.clamp(
            (distance - self.stop_distance)
            / (self.slow_distance - self.stop_distance),
            0.0,
            1.0,
        )
        heading_scale = torch.clamp(
            1.0 - bearing.abs() / self.heading_slow_angle,
            min=self.min_heading_scale,
            max=1.0,
        )
        moving = valid & (~self._goal_hold)

        speed_limit = torch.where(
            distance < self.maze_goal_distance,
            torch.full_like(distance, self.maze_max_vx),
            torch.full_like(distance, self.max_vx),
        )
        vx = speed_limit * distance_scale * heading_scale
        vx = torch.where(moving, vx, torch.zeros_like(vx))
        vy = torch.clamp(
            self.max_vy * torch.sin(bearing), -self.max_vy, self.max_vy
        )
        vy = torch.where(moving, vy, torch.zeros_like(vy))
        yaw_target = torch.clamp(self.yaw_kp * bearing, -self.max_wz, self.max_wz)
        yaw_target = torch.where(
            bearing.abs() <= self.yaw_deadband,
            torch.zeros_like(yaw_target),
            yaw_target,
        )
        wz = self._yaw_command + self.yaw_ema_alpha * (
            yaw_target - self._yaw_command
        )
        self._yaw_command = torch.where(valid, wz.detach(), self._yaw_command)
        wz = torch.where(moving, wz, torch.zeros_like(wz))
        return torch.stack((vx, vy, wz), dim=1).to(dtype=goal.dtype)
