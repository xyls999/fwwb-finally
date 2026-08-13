"""Stateful real-UWB packet and filtering model shared by PPO and LBC.

The policy loop runs at 50 Hz while the Go2 UWB callback is much slower and
irregular.  This module samples noisy geometry only when a packet is due,
holds the last accepted sample between callbacks, and mirrors the planar
low-pass/Kalman filter used by the current robot deployment.
"""

from __future__ import annotations

import math
from typing import Dict

import torch


def _bounds(value, default: tuple[int, int]) -> tuple[int, int]:
    if value is None:
        low, high = default
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        low, high = value
    else:
        low = high = value
    low = max(1, int(low))
    return low, max(low, int(high))


class UwbPacketProcess:
    """Convert clean 3-D goal features into held, filtered UWB samples.

    Input and output use
    ``[local_subgoal_x / 10m, local_subgoal_y / 10m, final_distance / 20m]``.
    The local subgoal radius and final-goal distance are intentionally
    independent; track planning can place a nearby subgoal while the finish is
    still many metres away.
    Packet timing and the nominal deployment filter stay active at zero
    augmentation strength; noise, jumps, stale bursts, and dropouts ramp in.
    """

    def __init__(
        self,
        conf: dict | None,
        num_envs: int,
        device,
        *,
        step_dt: float = 0.02,
    ) -> None:
        conf = dict(conf or {})
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.step_dt = max(float(step_dt), 1.0e-4)
        self.enabled = bool(conf.get("packet_process_enabled", True))
        self.filter_enabled = bool(conf.get("position_filter_enabled", True))

        self.update_steps = _bounds(
            conf.get("update_interval_steps"), (4, 12)
        )
        self.tail_steps = _bounds(
            conf.get("tail_interval_steps"), (13, 25)
        )
        self.extreme_steps = _bounds(
            conf.get("extreme_interval_steps"), (26, 35)
        )
        self.tail_probability = min(
            1.0, max(0.0, float(conf.get("tail_interval_probability", 0.15)))
        )
        self.extreme_probability = min(
            1.0,
            max(0.0, float(conf.get("extreme_interval_probability", 0.04))),
        )
        if self.tail_probability + self.extreme_probability > 1.0:
            raise ValueError("UWB interval mixture probabilities exceed 1")

        self.bearing_bias_max = abs(
            float(
                conf.get(
                    "bearing_bias_max_rad",
                    conf.get("uwb_bearing_bias_rad", 0.08),
                )
            )
        )
        self.distance_scale_error = abs(
            float(
                conf.get(
                    "distance_scale_error",
                    conf.get("uwb_distance_scale_error", 0.06),
                )
            )
        )
        self.bearing_noise_std = max(
            0.0, float(conf.get("bearing_noise_std_rad", 0.025))
        )
        self.distance_noise_std = max(
            0.0, float(conf.get("distance_noise_std_m", 0.05))
        )

        self.stale_probability = min(
            1.0,
            max(
                0.0,
                float(
                    conf.get(
                        "stale_burst_start_prob",
                        conf.get("uwb_stale_probability", 0.001),
                    )
                ),
            ),
        )
        self.stale_steps = _bounds(
            conf.get(
                "stale_burst_steps", conf.get("uwb_stale_duration_steps")
            ),
            (3, 15),
        )
        self.dropout_probability = min(
            1.0,
            max(
                0.0,
                float(
                    conf.get(
                        "dropout_burst_start_prob",
                        conf.get("uwb_dropout_probability", 0.0002),
                    )
                ),
            ),
        )
        self.dropout_steps = _bounds(
            conf.get(
                "dropout_burst_steps",
                conf.get("uwb_dropout_duration_steps"),
            ),
            (3, 20),
        )
        self.jump_probability = min(
            1.0,
            max(0.0, float(conf.get("jump_burst_start_prob", 0.0003))),
        )
        self.jump_steps = _bounds(conf.get("jump_burst_steps"), (2, 5))
        self.jump_bearing_max = abs(
            float(conf.get("jump_bearing_max_rad", 0.45))
        )
        self.jump_distance_max = abs(
            float(conf.get("jump_distance_max_m", 0.65))
        )

        self.strength = 0.0
        self._initialized = self._bool_state()
        self._packet_remaining = self._long_state()
        self._packet_age_steps = self._long_state()
        self._stale_remaining = self._long_state()
        self._dropout_remaining = self._long_state()
        self._jump_remaining = self._long_state()
        self._bearing_bias = self._float_state()
        self._distance_scale = torch.ones(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._jump_bearing = self._float_state()
        self._jump_distance = self._float_state()
        self._last_goal = torch.zeros(
            self.num_envs, 3, dtype=torch.float32, device=self.device
        )
        self._final_distance_lp = self._float_state()

        # Deployment UwbPositionFilter state for front/left planar axes.
        self._filter_ready = self._bool_state()
        self._lp = torch.zeros(
            self.num_envs, 2, dtype=torch.float32, device=self.device
        )
        self._last_raw = torch.zeros_like(self._lp)
        self._kf_x = torch.zeros_like(self._lp)
        self._kf_v = torch.zeros_like(self._lp)
        self._p00 = torch.ones_like(self._lp)
        self._p01 = torch.zeros_like(self._lp)
        self._p10 = torch.zeros_like(self._lp)
        self._p11 = torch.ones_like(self._lp)
        self.reset()

    def _bool_state(self) -> torch.Tensor:
        return torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )

    def _long_state(self) -> torch.Tensor:
        return torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )

    def _float_state(self) -> torch.Tensor:
        return torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )

    def set_strength(self, strength: float) -> None:
        self.strength = min(1.0, max(0.0, float(strength)))

    def _sample_steps(
        self, bounds: tuple[int, int], count: int
    ) -> torch.Tensor:
        return torch.randint(
            bounds[0],
            bounds[1] + 1,
            (count,),
            dtype=torch.long,
            device=self.device,
        )

    def _sample_packet_interval(self, count: int) -> torch.Tensor:
        base = self._sample_steps(self.update_steps, count)
        selector = torch.rand(count, device=self.device)
        extreme = selector < self.extreme_probability
        tail = (
            selector >= self.extreme_probability
        ) & (
            selector
            < self.extreme_probability + self.tail_probability
        )
        tail_sample = self._sample_steps(self.tail_steps, count)
        extreme_sample = self._sample_steps(self.extreme_steps, count)
        return torch.where(extreme, extreme_sample, torch.where(tail, tail_sample, base))

    def reset(self, dones: torch.Tensor | None = None) -> None:
        with torch.inference_mode(False), torch.no_grad():
            if dones is None:
                mask = torch.ones(
                    self.num_envs, dtype=torch.bool, device=self.device
                )
            else:
                mask = dones.to(device=self.device).bool().view(-1)
                if mask.numel() != self.num_envs:
                    raise ValueError("UWB reset mask does not match num_envs")
            vector_mask = mask.unsqueeze(1)
            self._initialized.logical_and_(~mask)
            self._filter_ready.logical_and_(~mask)
            for state in (
                self._packet_remaining,
                self._packet_age_steps,
                self._stale_remaining,
                self._dropout_remaining,
                self._jump_remaining,
            ):
                state.masked_fill_(mask, 0)
            self._jump_bearing.masked_fill_(mask, 0.0)
            self._jump_distance.masked_fill_(mask, 0.0)
            self._final_distance_lp.masked_fill_(mask, 0.0)
            for state in (
                self._last_goal,
                self._lp,
                self._last_raw,
                self._kf_x,
                self._kf_v,
                self._p01,
                self._p10,
            ):
                state.masked_fill_(vector_mask, 0.0)
            self._p00.copy_(
                torch.where(vector_mask, torch.ones_like(self._p00), self._p00)
            )
            self._p11.copy_(
                torch.where(vector_mask, torch.ones_like(self._p11), self._p11)
            )

            bias_limit = self.bearing_bias_max * self.strength
            scale_error = self.distance_scale_error * self.strength
            sampled_bias = (
                torch.rand(self.num_envs, device=self.device) * 2.0 - 1.0
            ) * bias_limit
            sampled_scale = 1.0 + (
                torch.rand(self.num_envs, device=self.device) * 2.0 - 1.0
            ) * scale_error
            self._bearing_bias.copy_(
                torch.where(mask, sampled_bias, self._bearing_bias)
            )
            self._distance_scale.copy_(
                torch.where(mask, sampled_scale, self._distance_scale)
            )

    def _start_burst(
        self,
        remaining: torch.Tensor,
        probability: float,
        bounds: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        start = (remaining <= 0) & self._initialized & (
            torch.rand(self.num_envs, device=self.device)
            < probability * self.strength
        )
        sampled_steps = self._sample_steps(bounds, self.num_envs)
        remaining.copy_(torch.where(start, sampled_steps, remaining))
        active = remaining > 0
        remaining.copy_(torch.where(active, remaining - 1, remaining))
        return active, start

    def _filter_packets(
        self,
        accept: torch.Tensor,
        raw_xy: torch.Tensor,
        planar_distance: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the deployment planar LPF + constant-velocity Kalman update."""
        filtered = raw_xy.clone()
        residual = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        if not self.filter_enabled:
            return filtered, residual

        ready = self._filter_ready
        age = self._packet_age_steps.float() + 1.0
        dt = torch.clamp(age * self.step_dt, 0.04, 0.8).unsqueeze(1)
        raw_jump = torch.linalg.norm(raw_xy - self._last_raw, dim=1)
        dynamic_gate = torch.clamp(
            0.20 * planar_distance + 0.35, 0.65, 2.20
        )
        spike = ready & (raw_jump > dynamic_gate) & (dt[:, 0] < 0.65)
        new_packet = accept & ~ready
        tracked_packet = accept & ready
        new_mask = new_packet.unsqueeze(1)
        tracked_mask = tracked_packet.unsqueeze(1)

        alpha = torch.clamp(1.0 - torch.exp(-dt / 0.45), 0.10, 0.38)
        alpha = torch.where(spike.unsqueeze(1), alpha * 0.25, alpha)
        lp_update = self._lp + alpha * (raw_xy - self._lp)
        lp_next = torch.where(
            new_mask,
            raw_xy,
            torch.where(tracked_mask, lp_update, self._lp),
        )

        process_var = 1.6
        measurement_var = torch.where(
            spike.unsqueeze(1),
            torch.full_like(dt, 1.25),
            torch.full_like(dt, 0.10),
        )
        x = self._kf_x
        v = self._kf_v
        p00 = self._p00
        p01 = self._p01
        p10 = self._p10
        p11 = self._p11
        x_pred = x + v * dt
        p00_pred = (
            p00
            + dt * (p10 + p01)
            + dt.square() * p11
            + process_var * dt.pow(4) / 4.0
        )
        p01_pred = p01 + dt * p11 + process_var * dt.pow(3) / 2.0
        p10_pred = p10 + dt * p11 + process_var * dt.pow(3) / 2.0
        p11_pred = p11 + process_var * dt.square()
        innovation = lp_next - x_pred
        innovation_var = p00_pred + torch.clamp(measurement_var, min=0.01)
        k0 = p00_pred / innovation_var
        k1 = p10_pred / innovation_var
        x_update = x_pred + k0 * innovation
        v_update = v + k1 * innovation

        self._lp.copy_(lp_next)
        self._kf_x.copy_(
            torch.where(new_mask, raw_xy, torch.where(tracked_mask, x_update, x))
        )
        self._kf_v.copy_(
            torch.where(new_mask, torch.zeros_like(v), torch.where(tracked_mask, v_update, v))
        )
        self._p00.copy_(
            torch.where(
                new_mask,
                torch.ones_like(p00),
                torch.where(tracked_mask, (1.0 - k0) * p00_pred, p00),
            )
        )
        self._p01.copy_(
            torch.where(
                new_mask,
                torch.zeros_like(p01),
                torch.where(tracked_mask, (1.0 - k0) * p01_pred, p01),
            )
        )
        self._p10.copy_(
            torch.where(
                new_mask,
                torch.zeros_like(p10),
                torch.where(tracked_mask, p10_pred - k1 * p00_pred, p10),
            )
        )
        self._p11.copy_(
            torch.where(
                new_mask,
                torch.ones_like(p11),
                torch.where(tracked_mask, p11_pred - k1 * p01_pred, p11),
            )
        )
        self._last_raw.copy_(
            torch.where(accept.unsqueeze(1), raw_xy, self._last_raw)
        )
        self._filter_ready.logical_or_(accept)
        filtered = torch.where(accept.unsqueeze(1), self._kf_x, raw_xy)
        residual = torch.where(
            accept,
            torch.linalg.norm(raw_xy - filtered, dim=1),
            residual,
        )
        return filtered, residual

    def _filter_final_distance(
        self,
        accept: torch.Tensor,
        raw_distance: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Filter final-goal distance without changing local-subgoal radius."""
        residual = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        if not self.filter_enabled:
            return raw_distance, residual

        ready = self._filter_ready
        age = self._packet_age_steps.float() + 1.0
        dt = torch.clamp(age * self.step_dt, 0.04, 0.8)
        alpha = torch.clamp(1.0 - torch.exp(-dt / 0.45), 0.10, 0.38)
        new_packet = accept & ~ready
        tracked_packet = accept & ready
        filtered_update = self._final_distance_lp + alpha * (
            raw_distance - self._final_distance_lp
        )
        filtered = torch.where(
            new_packet,
            raw_distance,
            torch.where(tracked_packet, filtered_update, self._final_distance_lp),
        )
        self._final_distance_lp.copy_(
            torch.where(accept, filtered, self._final_distance_lp)
        )
        residual = torch.where(
            accept,
            torch.abs(raw_distance - filtered),
            residual,
        )
        return filtered, residual

    def apply(
        self, goal: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if goal.ndim != 2 or goal.shape != (self.num_envs, 3):
            raise ValueError(
                f"UWB goal must have shape [{self.num_envs},3], "
                f"got {tuple(goal.shape)}"
            )
        if not self.enabled:
            valid = torch.isfinite(goal).all(dim=1)
            zero = goal.new_tensor(0.0)
            return goal, valid, {
                "uwb_stale_ratio": zero,
                "uwb_dropout_ratio": zero,
                "uwb_jump_ratio": zero,
                "uwb_hold_ratio": zero,
                "uwb_packet_refresh_ratio": zero,
                "uwb_packet_age_steps": zero,
                "uwb_filter_residual_m": zero,
                "uwb_distance_filter_residual_m": zero,
            }

        with torch.inference_mode(False), torch.no_grad():
            raw_goal = goal.detach().to(
                device=self.device, dtype=torch.float32
            )
            finite = torch.isfinite(raw_goal).all(dim=1)
            safe_goal = torch.nan_to_num(
                raw_goal,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            due = self._packet_remaining <= 0
            due |= ~self._initialized
            sampled_intervals = self._sample_packet_interval(self.num_envs)
            self._packet_remaining.copy_(
                torch.where(
                    due,
                    sampled_intervals - 1,
                    torch.clamp(self._packet_remaining - 1, min=0),
                )
            )

            stale, _ = self._start_burst(
                self._stale_remaining,
                self.stale_probability,
                self.stale_steps,
            )
            dropout, _ = self._start_burst(
                self._dropout_remaining,
                self.dropout_probability,
                self.dropout_steps,
            )
            jump, jump_start = self._start_burst(
                self._jump_remaining,
                self.jump_probability,
                self.jump_steps,
            )
            sampled_jump_bearing = (
                torch.rand(self.num_envs, device=self.device) * 2.0 - 1.0
            ) * self.jump_bearing_max * self.strength
            sampled_jump_distance = (
                torch.rand(self.num_envs, device=self.device) * 2.0 - 1.0
            ) * self.jump_distance_max * self.strength
            self._jump_bearing.copy_(
                torch.where(
                    jump,
                    torch.where(jump_start, sampled_jump_bearing, self._jump_bearing),
                    torch.zeros_like(self._jump_bearing),
                )
            )
            self._jump_distance.copy_(
                torch.where(
                    jump,
                    torch.where(jump_start, sampled_jump_distance, self._jump_distance),
                    torch.zeros_like(self._jump_distance),
                )
            )

            # The first finite sample must initialize control instead of being
            # lost to a randomly-started synthetic burst.
            first = (~self._initialized) & finite
            stale = stale & ~first
            dropout = dropout & ~first
            accept = due & finite & ~stale & ~dropout

            local_xy = safe_goal[:, :2] * 10.0
            local_distance = torch.linalg.norm(local_xy, dim=1)
            final_distance = torch.clamp(
                safe_goal[:, 2] * 20.0,
                0.0,
                20.0,
            )
            bearing = torch.atan2(local_xy[:, 1], local_xy[:, 0])
            bearing = bearing + self._bearing_bias
            bearing = bearing + torch.randn_like(bearing) * (
                self.bearing_noise_std * self.strength
            )
            local_distance = local_distance * self._distance_scale
            local_distance = local_distance + torch.randn_like(local_distance) * (
                self.distance_noise_std * self.strength
            )
            final_distance = final_distance * self._distance_scale
            final_distance = final_distance + torch.randn_like(final_distance) * (
                self.distance_noise_std * self.strength
            )
            bearing = bearing + self._jump_bearing * jump.float()
            local_distance = torch.clamp(
                local_distance + self._jump_distance * jump.float(), 0.0, 10.0
            )
            final_distance = torch.clamp(
                final_distance + self._jump_distance * jump.float(), 0.0, 20.0
            )
            raw_xy = torch.stack(
                (
                    local_distance * torch.cos(bearing),
                    local_distance * torch.sin(bearing),
                ),
                dim=1,
            )
            filtered_final_distance, distance_residual = self._filter_final_distance(
                accept,
                final_distance,
            )
            filtered_xy, residual = self._filter_packets(
                accept,
                raw_xy,
                local_distance,
            )
            next_goal = torch.stack(
                (
                    torch.clamp(filtered_xy[:, 0] / 10.0, -1.0, 1.0),
                    torch.clamp(filtered_xy[:, 1] / 10.0, -1.0, 1.0),
                    torch.clamp(filtered_final_distance / 20.0, 0.0, 1.0),
                ),
                dim=1,
            )
            self._last_goal.copy_(
                torch.where(accept.unsqueeze(1), next_goal, self._last_goal)
            )
            self._initialized |= accept
            self._packet_age_steps = torch.where(
                accept,
                torch.zeros_like(self._packet_age_steps),
                torch.where(
                    self._initialized,
                    self._packet_age_steps + 1,
                    self._packet_age_steps,
                ),
            )
            # Return a snapshot, not a view of persistent packet state.  A view
            # would be mutated by the next callback and could silently rewrite
            # an observation already stored by rollout or sequence replay.
            output = self._last_goal.to(dtype=goal.dtype).clone()
            valid = self._initialized & torch.isfinite(output).all(dim=1)
            hold = valid & ~accept
            accepted_count = torch.clamp(accept.float().sum(), min=1.0)
            metrics = {
                "uwb_stale_ratio": stale.float().mean(),
                "uwb_dropout_ratio": dropout.float().mean(),
                "uwb_jump_ratio": jump.float().mean(),
                "uwb_hold_ratio": hold.float().mean(),
                "uwb_packet_refresh_ratio": accept.float().mean(),
                "uwb_packet_age_steps": self._packet_age_steps.float().mean(),
                "uwb_filter_residual_m": residual.sum() / accepted_count,
                "uwb_distance_filter_residual_m": (
                    distance_residual.sum() / accepted_count
                ),
            }
            return output, valid, metrics
