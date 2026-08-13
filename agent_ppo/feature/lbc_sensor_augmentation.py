"""Stateful sensor-domain augmentation for Track LBC distillation.

The real robot receives temporally correlated depth failures and UWB updates.
Frame-independent noise alone does not reproduce those failure modes, so this
module keeps per-environment burst, stale-frame, and jump state.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch

from agent_ppo.feature.lbc_command_adapter import GoalCommandAdapter
from agent_ppo.feature.uwb_packet_process import UwbPacketProcess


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
        self.clean_iterations = max(0, int(conf.get("clean_iterations", 0)))
        self.ramp_iterations = max(1, int(conf.get("ramp_iterations", 1)))
        self.strength = 0.0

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
        self.depth_force_near_prob = _clamp_probability(
            depth.get("force_near_burst_start_prob"), 0.0
        )
        self.depth_force_near_steps = tuple(
            depth.get("force_near_burst_steps", [8, 30])
        )
        self.depth_force_near_value = max(
            0.0, min(float(depth.get("force_near_depth_m", 0.10)) / 5.0, 1.0)
        )

        uwb = conf.get("uwb", {})
        self.uwb_packet_process = UwbPacketProcess(
            uwb,
            self.num_envs,
            self.device,
            step_dt=float(uwb.get("control_dt", 0.02)),
        )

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
        self._depth_stale_remaining = self._long_state()
        self._depth_zero_remaining = self._long_state()
        self._depth_force_near_remaining = self._long_state()

    def _long_state(self):
        return torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

    def set_iteration(self, iteration: int) -> float:
        """Advance the clean-to-real sensor curriculum."""
        if not self.enabled or iteration <= self.clean_iterations:
            self.strength = 0.0
        else:
            self.strength = min(
                1.0,
                (int(iteration) - self.clean_iterations) / self.ramp_iterations,
            )
        self.uwb_packet_process.set_strength(self.strength)
        return self.strength

    @property
    def uwb_dropout_prob(self) -> float:
        """Compatibility alias used by diagnostics and older tests."""
        return self.uwb_packet_process.dropout_probability

    @uwb_dropout_prob.setter
    def uwb_dropout_prob(self, value: float) -> None:
        self.uwb_packet_process.dropout_probability = _clamp_probability(value, 0.0)

    def _scaled_probability(self, probability: float) -> float:
        return probability * self.strength

    def _sample_steps(self, bounds: Tuple[int, int], count: int) -> torch.Tensor:
        low, high = int(bounds[0]), int(bounds[1])
        low = max(1, low)
        high = max(low, high)
        return torch.randint(low, high + 1, (count,), device=self.device)

    def reset(self, dones: torch.Tensor | None = None) -> None:
        if dones is None:
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        else:
            mask = dones.to(device=self.device).bool().view(-1)
            if mask.numel() != self.num_envs:
                raise ValueError(
                    f"augmentation reset mask has {mask.numel()} envs, "
                    f"expected {self.num_envs}"
                )
        self._initialized.logical_and_(~mask)
        self.command_adapter.reset(mask)
        for state in (
            self._depth_stale_remaining,
            self._depth_zero_remaining,
            self._depth_force_near_remaining,
        ):
            state.masked_fill_(mask, 0)
        self.uwb_packet_process.reset(mask)

    def _start_bursts(
        self, remaining: torch.Tensor, probability: float, steps: Tuple[int, int]
    ) -> torch.Tensor:
        start = (remaining <= 0) & (
            torch.rand(self.num_envs, device=self.device) < probability
        )
        sampled_steps = self._sample_steps(steps, self.num_envs)
        remaining.copy_(torch.where(start, sampled_steps, remaining))
        active = remaining > 0
        remaining.copy_(torch.where(active, remaining - 1, remaining))
        return active

    def _augment_depth(
        self, depth: torch.Tensor
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        depth = depth.clone()
        fresh = ~self._initialized
        self._previous_depth.copy_(
            torch.where(fresh.unsqueeze(1), depth, self._previous_depth)
        )

        stale = self._start_bursts(
            self._depth_stale_remaining,
            self._scaled_probability(self.depth_stale_prob),
            self.depth_stale_steps,
        )
        zero = self._start_bursts(
            self._depth_zero_remaining,
            self._scaled_probability(self.depth_zero_prob),
            self.depth_zero_steps,
        )
        force_near = self._start_bursts(
            self._depth_force_near_remaining,
            self._scaled_probability(self.depth_force_near_prob),
            self.depth_force_near_steps,
        )
        depth = torch.where(stale.unsqueeze(1), self._previous_depth, depth)

        pixel_dropout = self._scaled_probability(self.depth_pixel_dropout)
        if pixel_dropout > 0.0:
            keep = torch.rand_like(depth) >= pixel_dropout
            depth.mul_(keep)
        noise_scale = self.depth_noise_scale * self.strength
        if noise_scale > 0.0:
            depth.add_(torch.randn_like(depth) * noise_scale * depth)

        block = torch.rand(self.num_envs, device=self.device) < (
            self.depth_block_prob * self.strength
        )
        image = depth.view(
            self.num_envs,
            self.depth_height,
            self.depth_width,
            self.depth_channels,
        )
        block_height = torch.clamp(
            self._sample_steps(self.depth_block_height, self.num_envs),
            max=self.depth_height,
        )
        block_width = torch.clamp(
            self._sample_steps(self.depth_block_width, self.num_envs),
            max=self.depth_width,
        )
        y_span = self.depth_height - block_height + 1
        x_span = self.depth_width - block_width + 1
        y0 = torch.floor(
            torch.rand(self.num_envs, device=self.device) * y_span.float()
        ).long()
        x0 = torch.floor(
            torch.rand(self.num_envs, device=self.device) * x_span.float()
        ).long()
        rows = torch.arange(self.depth_height, device=self.device).view(1, -1, 1)
        cols = torch.arange(self.depth_width, device=self.device).view(1, 1, -1)
        rectangle = (
            (rows >= y0.view(-1, 1, 1))
            & (rows < (y0 + block_height).view(-1, 1, 1))
            & (cols >= x0.view(-1, 1, 1))
            & (cols < (x0 + block_width).view(-1, 1, 1))
            & block.view(-1, 1, 1)
        )
        image.masked_fill_(rectangle.unsqueeze(-1), 0.0)
        depth = image.reshape(self.num_envs, self.depth_dim)
        depth = torch.where(zero.unsqueeze(1), torch.zeros_like(depth), depth)
        # The robot currently replaces severely invalid frames with an all-near
        # 0.10 m image.  This is different from missing depth and must be
        # represented explicitly so the recurrent student learns that a
        # perfectly uniform near frame is a sensor fallback, not a newly
        # appeared physical wall.  The clean teacher target and LSTM history
        # then preserve conservative motion until depth recovers.
        depth = torch.where(
            force_near.unsqueeze(1),
            torch.full_like(depth, self.depth_force_near_value),
            depth,
        )
        depth.clamp_(0.0, 1.0)

        self._previous_depth.copy_(depth)
        return depth, {
            "depth_stale_ratio": stale.float().mean(),
            "depth_zero_ratio": zero.float().mean(),
            "depth_force_near_ratio": force_near.float().mean(),
            "depth_block_ratio": block.float().mean(),
            "depth_invalid_ratio": (depth <= 0.0).float().mean(),
        }

    def _augment_goal(
        self, goal: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        processed, valid, raw_metrics = self.uwb_packet_process.apply(goal)
        return processed, valid, raw_metrics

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
        metrics: Dict[str, float | torch.Tensor] = {}
        metrics["sensor_augmentation_strength"] = out.new_tensor(self.strength)

        depth, depth_metrics = self._augment_depth(out[:, depth_start:])
        out[:, depth_start:] = depth
        metrics.update(depth_metrics)

        if self.goal_dim == 3:
            goal, goal_valid, goal_metrics = self._augment_goal(
                out[:, goal_start:depth_start]
            )
            out[:, goal_start:depth_start] = goal
            metrics.update(goal_metrics)
            if self.command_enabled and self.proprio_dim >= 9:
                # This command is also used by platform LBC inference and only
                # depends on public UWB goal features. Simulator-only scan data
                # must never be converted into a student-visible command.
                command = self.command_adapter(goal, goal_valid)
                out[:, 6:9] = command
                metrics["uwb_cmd_vx"] = command[:, 0].mean()
                metrics["uwb_cmd_abs_wz"] = command[:, 2].abs().mean()

        self._initialized.fill_(True)
        # One device transfer for all diagnostics avoids a dozen scalar
        # synchronizations in every 50 Hz distillation step.
        metric_names = list(metrics)
        metric_values = torch.stack(
            [
                torch.as_tensor(
                    metrics[name], device=self.device, dtype=torch.float32
                ).reshape(())
                for name in metric_names
            ]
        ).detach().cpu().tolist()
        return out, dict(zip(metric_names, metric_values))
