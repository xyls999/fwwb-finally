"""Stateful sensor-domain augmentation for Track LBC distillation.

The real robot receives temporally correlated depth failures and UWB updates.
Frame-independent noise alone does not reproduce those failure modes, so this
module keeps per-environment burst, stale-frame, and jump state.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch

from agent_ppo.feature.lbc_command_adapter import GoalCommandAdapter


def _clamp_probability(value, default: float) -> float:
    return max(0.0, min(1.0, float(value if value is not None else default)))


class LBCSensorAugmenter:
    """Apply temporally correlated depth/UWB perturbations to flat LBC obs."""

    def __init__(self, conf: dict, stage, num_envs: int, device):
        conf = conf or {}
        # Evaluation configs do not contain this section; keep eval deterministic.
        self.enabled = bool(conf.get("enabled", False))
        self.num_envs = int(num_envs)
        self.device = torch.device(device)

        self.proprio_dim = int(getattr(stage, "proprio_dim", 45))
        self.scan_dim = int(getattr(stage, "scan_dim", 256))
        self.goal_dim = int(getattr(stage, "num_goal_obs", 0))
        self.depth_height = int(getattr(stage, "depth_height", 180))
        self.depth_width = int(getattr(stage, "depth_width", 320))
        self.depth_channels = int(getattr(stage, "depth_channels", 1))
        self.depth_dim = self.depth_height * self.depth_width * self.depth_channels

        depth = conf.get("depth", {})
        self.depth_pixel_dropout = _clamp_probability(
            depth.get("pixel_dropout_prob"), 0.02
        )
        self.depth_noise_scale = max(
            0.0, float(depth.get("gaussian_noise_scale", 0.01))
        )
        self.depth_block_prob = _clamp_probability(
            depth.get("block_occlusion_prob"), 0.05
        )
        self.depth_block_height = tuple(depth.get("block_height", [12, 48]))
        self.depth_block_width = tuple(depth.get("block_width", [20, 96]))
        self.depth_stale_prob = _clamp_probability(
            depth.get("stale_burst_start_prob"), 0.008
        )
        self.depth_stale_steps = tuple(depth.get("stale_burst_steps", [2, 8]))
        self.depth_zero_prob = _clamp_probability(
            depth.get("zero_burst_start_prob"), 0.001
        )
        self.depth_zero_steps = tuple(depth.get("zero_burst_steps", [2, 6]))

        uwb = conf.get("uwb", {})
        self.uwb_bearing_noise_std = max(
            0.0, float(uwb.get("bearing_noise_std_rad", 0.035))
        )
        self.uwb_distance_noise_std = max(
            0.0, float(uwb.get("distance_noise_std_m", 0.08))
        )
        self.uwb_stale_prob = _clamp_probability(
            uwb.get("stale_burst_start_prob"), 0.006
        )
        self.uwb_stale_steps = tuple(uwb.get("stale_burst_steps", [2, 10]))
        self.uwb_jump_prob = _clamp_probability(
            uwb.get("jump_burst_start_prob"), 0.002
        )
        self.uwb_jump_steps = tuple(uwb.get("jump_burst_steps", [3, 15]))
        self.uwb_jump_bearing = abs(float(uwb.get("jump_bearing_max_rad", 0.8)))
        self.uwb_jump_distance = abs(float(uwb.get("jump_distance_max_m", 0.8)))
        self.uwb_dropout_prob = _clamp_probability(
            uwb.get("dropout_burst_start_prob"), 0.001
        )
        self.uwb_dropout_steps = tuple(uwb.get("dropout_burst_steps", [2, 8]))
        self.uwb_update_steps = tuple(uwb.get("update_interval_steps", [8, 12]))

        command = conf.get("uwb_command", {})
        self.command_enabled = bool(command.get("enabled", self.goal_dim == 3))
        self.command_adapter = GoalCommandAdapter(
            command, self.num_envs, self.device
        )

        self._initialized = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._previous_depth = torch.zeros(
            self.num_envs, self.depth_dim, device=self.device
        )
        self._previous_goal = torch.zeros(
            self.num_envs, max(1, self.goal_dim), device=self.device
        )
        self._depth_stale_remaining = self._long_state()
        self._depth_zero_remaining = self._long_state()
        self._goal_stale_remaining = self._long_state()
        self._goal_jump_remaining = self._long_state()
        self._goal_dropout_remaining = self._long_state()
        self._goal_update_remaining = self._long_state()
        self._goal_jump_bearing = self._float_state()
        self._goal_jump_distance = self._float_state()

    def _long_state(self):
        return torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def _float_state(self):
        return torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

    def _sample_steps(self, bounds: Tuple[int, int], count: int) -> torch.Tensor:
        low, high = int(bounds[0]), int(bounds[1])
        low = max(1, low)
        high = max(low, high)
        return torch.randint(low, high + 1, (count,), device=self.device)

    def reset(self, dones: torch.Tensor | None = None) -> None:
        if dones is None:
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        else:
            mask = dones.bool().view(-1)
            if mask.numel() != self.num_envs:
                raise ValueError(
                    f"augmentation reset mask has {mask.numel()} envs, "
                    f"expected {self.num_envs}"
                )
        if not mask.any():
            return
        self._initialized[mask] = False
        self.command_adapter.reset(mask)
        for state in (
            self._depth_stale_remaining,
            self._depth_zero_remaining,
            self._goal_stale_remaining,
            self._goal_jump_remaining,
            self._goal_dropout_remaining,
            self._goal_update_remaining,
        ):
            state[mask] = 0
        self._goal_jump_bearing[mask] = 0.0
        self._goal_jump_distance[mask] = 0.0

    def _start_bursts(
        self, remaining: torch.Tensor, probability: float, steps: Tuple[int, int]
    ) -> torch.Tensor:
        start = (remaining <= 0) & (
            torch.rand(self.num_envs, device=self.device) < probability
        )
        count = int(start.sum().item())
        if count:
            remaining[start] = self._sample_steps(steps, count)
        active = remaining > 0
        remaining[active] -= 1
        return active

    def _augment_depth(self, depth: torch.Tensor) -> tuple[torch.Tensor, Dict[str, float]]:
        depth = depth.clone()
        fresh = ~self._initialized
        if fresh.any():
            self._previous_depth[fresh] = depth[fresh]

        stale = self._start_bursts(
            self._depth_stale_remaining,
            self.depth_stale_prob,
            self.depth_stale_steps,
        )
        zero = self._start_bursts(
            self._depth_zero_remaining,
            self.depth_zero_prob,
            self.depth_zero_steps,
        )
        if stale.any():
            depth[stale] = self._previous_depth[stale]

        if self.depth_pixel_dropout > 0.0:
            keep = torch.rand_like(depth) >= self.depth_pixel_dropout
            depth.mul_(keep)
        if self.depth_noise_scale > 0.0:
            depth.add_(torch.randn_like(depth) * self.depth_noise_scale * depth)

        block = torch.rand(self.num_envs, device=self.device) < self.depth_block_prob
        image = depth.view(
            self.num_envs,
            self.depth_height,
            self.depth_width,
            self.depth_channels,
        )
        for env_id in block.nonzero(as_tuple=False).flatten().tolist():
            bh = int(self._sample_steps(self.depth_block_height, 1).item())
            bw = int(self._sample_steps(self.depth_block_width, 1).item())
            bh = min(bh, self.depth_height)
            bw = min(bw, self.depth_width)
            y0 = int(torch.randint(0, self.depth_height - bh + 1, (1,), device=self.device).item())
            x0 = int(torch.randint(0, self.depth_width - bw + 1, (1,), device=self.device).item())
            image[env_id, y0 : y0 + bh, x0 : x0 + bw, :] = 0.0
        depth = image.reshape(self.num_envs, self.depth_dim)
        if zero.any():
            depth[zero] = 0.0
        depth.clamp_(0.0, 1.0)

        self._previous_depth.copy_(depth)
        return depth, {
            "depth_stale_ratio": stale.float().mean().item(),
            "depth_zero_ratio": zero.float().mean().item(),
            "depth_block_ratio": block.float().mean().item(),
            "depth_invalid_ratio": (depth <= 0.0).float().mean().item(),
        }

    def _augment_goal(self, goal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        goal = goal.clone()
        fresh = ~self._initialized
        if fresh.any():
            self._previous_goal[fresh, : self.goal_dim] = goal[fresh]

        xy_m = goal[:, :2] * 10.0
        bearing = torch.atan2(xy_m[:, 1], xy_m[:, 0])
        distance = torch.clamp(goal[:, 2] * 20.0, min=0.0, max=20.0)
        bearing.add_(torch.randn_like(bearing) * self.uwb_bearing_noise_std)
        distance.add_(torch.randn_like(distance) * self.uwb_distance_noise_std)

        jump = self._start_bursts(
            self._goal_jump_remaining,
            self.uwb_jump_prob,
            self.uwb_jump_steps,
        )
        # Sample offsets whenever a newly active jump has no existing offset.
        need_jump = jump & (self._goal_jump_bearing == 0.0) & (self._goal_jump_distance == 0.0)
        if need_jump.any():
            count = int(need_jump.sum().item())
            self._goal_jump_bearing[need_jump] = (
                torch.rand(count, device=self.device) * 2.0 - 1.0
            ) * self.uwb_jump_bearing
            self._goal_jump_distance[need_jump] = (
                torch.rand(count, device=self.device) * 2.0 - 1.0
            ) * self.uwb_jump_distance
        bearing.add_(self._goal_jump_bearing * jump.float())
        distance.add_(self._goal_jump_distance * jump.float())
        ended_jump = ~jump
        self._goal_jump_bearing[ended_jump] = 0.0
        self._goal_jump_distance[ended_jump] = 0.0

        distance.clamp_(0.0, 20.0)
        goal[:, 0] = torch.clamp(distance * torch.cos(bearing) / 10.0, -1.0, 1.0)
        goal[:, 1] = torch.clamp(distance * torch.sin(bearing) / 10.0, -1.0, 1.0)
        goal[:, 2] = distance / 20.0

        # Real UWB is substantially slower than the 50 Hz policy loop. Hold the
        # last accepted sample for 8-12 policy steps (roughly 4-6 Hz) so the
        # recurrent student learns to keep a stable heading between updates.
        hold = self._goal_update_remaining > 0
        if hold.any():
            goal[hold] = self._previous_goal[hold, : self.goal_dim]
            self._goal_update_remaining[hold] -= 1
        refresh = ~hold
        if refresh.any():
            count = int(refresh.sum().item())
            self._goal_update_remaining[refresh] = self._sample_steps(
                self.uwb_update_steps, count
            ) - 1

        stale = self._start_bursts(
            self._goal_stale_remaining,
            self.uwb_stale_prob,
            self.uwb_stale_steps,
        )
        if stale.any():
            goal[stale] = self._previous_goal[stale, : self.goal_dim]

        dropout = self._start_bursts(
            self._goal_dropout_remaining,
            self.uwb_dropout_prob,
            self.uwb_dropout_steps,
        )
        if dropout.any():
            goal[dropout] = 0.0

        accepted = ~(stale | dropout)
        if accepted.any():
            self._previous_goal[accepted, : self.goal_dim] = goal[accepted]
        valid = ~dropout
        return goal, valid, {
            "uwb_stale_ratio": stale.float().mean().item(),
            "uwb_jump_ratio": jump.float().mean().item(),
            "uwb_dropout_ratio": dropout.float().mean().item(),
            "uwb_hold_ratio": hold.float().mean().item(),
        }

    def apply(self, obs: torch.Tensor) -> tuple[torch.Tensor, Dict[str, float]]:
        if not self.enabled:
            return obs, {}
        if obs.ndim != 2 or obs.shape[0] != self.num_envs:
            raise ValueError(
                f"LBC augmentation expected [{self.num_envs}, D], got {tuple(obs.shape)}"
            )

        expected = self.proprio_dim + self.scan_dim + self.goal_dim + self.depth_dim
        if obs.shape[1] != expected:
            raise ValueError(
                f"LBC augmentation expected obs dim {expected}, got {obs.shape[1]}"
            )

        out = obs.clone()
        goal_start = self.proprio_dim + self.scan_dim
        depth_start = goal_start + self.goal_dim
        metrics: Dict[str, float] = {}

        depth, depth_metrics = self._augment_depth(out[:, depth_start:])
        out[:, depth_start:] = depth
        metrics.update(depth_metrics)

        if self.goal_dim == 3:
            goal, goal_valid, goal_metrics = self._augment_goal(
                out[:, goal_start:depth_start]
            )
            out[:, goal_start:depth_start] = goal
            metrics.update(goal_metrics)
            if self.command_enabled:
                # This command is also used by platform LBC inference and only
                # depends on public UWB goal features. Simulator-only scan data
                # must never be converted into a student-visible command.
                command = self.command_adapter(goal, goal_valid)
                out[:, 6:9] = command
                metrics["uwb_cmd_vx"] = command[:, 0].mean().item()
                metrics["uwb_cmd_abs_wz"] = command[:, 2].abs().mean().item()

        self._initialized.fill_(True)
        return out, metrics
