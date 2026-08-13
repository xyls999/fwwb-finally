"""Training-only sensor and actuator randomization for TrackNav.

The augmenter deliberately keeps the observation layout unchanged:
45 proprioception + 256 height scan + 3-D UWB goal.  Only the actor sees
corrupted observations; the asymmetric critic can continue to use clean data.
"""

from __future__ import annotations

import math
from typing import Dict

import torch


class TrackSim2RealAugmenter:
    """Progressively expose a policy to realistic sensing/control errors.

    This class does not keep a reference to EnvWrapper.  The caller supplies
    dimensions explicitly, which also makes it usable with the platform's thin
    wrappers that do not expose ``num_envs``.
    """

    PROPRIO_DIM = 45
    SCAN_START = 45
    SCAN_END = 301
    GOAL_START = 301
    GOAL_END = 304

    def __init__(self, num_envs: int, num_actions: int, device, config: dict | None = None, logger=None):
        self.num_envs = int(num_envs)
        self.num_actions = int(num_actions)
        self.device = torch.device(device)
        self.config = dict(config or {})
        self.logger = logger
        self.enabled = bool(self.config.get("enabled", True))
        self.clean_updates = max(0, int(self.config.get("clean_updates", 25)))
        self.ramp_updates = max(1, int(self.config.get("ramp_updates", 400)))
        self.max_strength = max(0.0, min(float(self.config.get("max_strength", 1.0)), 1.0))
        self.plateau_strength = max(
            0.0,
            min(float(self.config.get("plateau_strength", self.max_strength)), self.max_strength),
        )
        self.plateau_updates = max(0, int(self.config.get("plateau_updates", 0)))
        self.tail_ramp_updates = max(1, int(self.config.get("tail_ramp_updates", self.ramp_updates)))
        self.cyclic_disturbance = bool(self.config.get("cyclic_disturbance", True))
        self.cycle_base_strength = max(
            0.0,
            min(float(self.config.get("cycle_base_strength", self.plateau_strength)), self.max_strength),
        )
        self.cycle_peak_strength = max(
            self.cycle_base_strength,
            min(float(self.config.get("cycle_peak_strength", self.max_strength)), self.max_strength),
        )
        self.cycle_period_updates = max(4, int(self.config.get("cycle_period_updates", 1200)))
        self.cycle_active_fraction = max(
            0.1,
            min(float(self.config.get("cycle_active_fraction", 0.5)), 0.9),
        )
        self.strength = 0.0
        self.cycle_phase = 0.0
        self.cycle_pulse = 0.0
        self.update = 0

        # Every persistent tensor is created outside the rollout inference-mode.
        self.goal_yaw_bias = torch.zeros(self.num_envs, device=self.device)
        self.goal_scale = torch.ones(self.num_envs, device=self.device)
        self.proprio_bias = torch.zeros(self.num_envs, self.PROPRIO_DIM, device=self.device)
        self.action_gain = torch.ones(self.num_envs, self.num_actions, device=self.device)
        self.action_bias = torch.zeros(self.num_envs, self.num_actions, device=self.device)
        # Real-robot diagnostics show different command-to-joint delays for the
        # three Go2 joint groups (hip/thigh/calf).  Keep a per-joint delay and a
        # deep enough history for the measured 40--80 ms range at 50 Hz.
        self.action_delay_max_steps = max(
            1, int(self.config.get("action_delay_history_steps", 4))
        )
        self.action_delay = torch.zeros(
            self.num_envs, self.num_actions, dtype=torch.long, device=self.device
        )
        self.response_alpha = torch.zeros(
            self.num_envs, self.num_actions, device=self.device
        )
        self.action_history = torch.zeros(
            self.action_delay_max_steps + 1,
            self.num_envs,
            self.num_actions,
            device=self.device,
        )
        self.previous_executed_action = torch.zeros(self.num_envs, self.num_actions, device=self.device)
        self.last_goal = torch.zeros(self.num_envs, 3, device=self.device)
        self.last_scan = torch.zeros(self.num_envs, self.SCAN_END - self.SCAN_START, device=self.device)
        self.goal_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.scan_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.goal_stale_left = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.goal_dropout_left = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.proprio_delay_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.previous_proprio = torch.zeros(self.num_envs, self.PROPRIO_DIM, device=self.device)
        self.proprio_valid = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.reset_all()

    def set_update(self, update: int) -> None:
        self.update = max(0, int(update))
        self.cycle_phase = 0.0
        self.cycle_pulse = 0.0
        if not self.enabled or self.update < self.clean_updates:
            self.strength = 0.0
        elif self.cyclic_disturbance:
            # Start the breathing curriculum immediately after warm-up.  During
            # the active part, smoothly load then unload the disturbance; keep
            # the remainder of every cycle completely clean so recovery is
            # trained explicitly instead of merely reducing to a noisy floor.
            cycle_update = self.update - self.clean_updates
            self.cycle_phase = float(
                (cycle_update % self.cycle_period_updates) / self.cycle_period_updates
            )
            if self.cycle_phase < self.cycle_active_fraction:
                active_phase = self.cycle_phase / self.cycle_active_fraction
                self.cycle_pulse = float(
                    0.5 - 0.5 * math.cos(2.0 * math.pi * active_phase)
                )
            else:
                self.cycle_pulse = 0.0
            self.strength = self.cycle_peak_strength * self.cycle_pulse
        elif self.update < self.clean_updates + self.ramp_updates:
            progress = (self.update - self.clean_updates + 1) / float(self.ramp_updates)
            # First learn the useful low-noise solution.  Evaluation showed that
            # stair swing had already converged here, while a continuously rising
            # curriculum subsequently increased failures and reference-policy KL.
            progress = max(0.0, min(progress, 1.0))
            self.strength = self.plateau_strength * 0.5 * (1.0 - math.cos(math.pi * progress))
        elif self.update < self.clean_updates + self.ramp_updates + self.plateau_updates:
            # Give PPO a long stationary window instead of moving the target on
            # every update.  This protects the newly acquired stair gait.
            self.strength = self.plateau_strength
        else:
            tail_update = self.update - self.clean_updates - self.ramp_updates - self.plateau_updates
            progress = max(
                0.0,
                min((tail_update + 1) / float(self.tail_ramp_updates), 1.0),
            )
            smooth = 0.5 * (1.0 - math.cos(math.pi * progress))
            self.strength = self.plateau_strength + (
                self.max_strength - self.plateau_strength
            ) * smooth

    def _uniform(self, shape, low: float, high: float, dtype=torch.float32):
        value = torch.rand(shape, device=self.device, dtype=dtype)
        return value * (high - low) + low

    def reset_all(self) -> None:
        self.reset(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))

    def reset(self, dones: torch.Tensor) -> None:
        """Resample episode-constant calibration errors for finished envs."""
        with torch.inference_mode(False), torch.no_grad():
            mask = dones.reshape(-1).to(device=self.device, dtype=torch.bool)
            if mask.numel() != self.num_envs or not bool(mask.any()):
                return
            ids = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            count = int(ids.numel())
            s = max(self.strength, 0.05 if self.update == 0 else 0.0)
            actuator_scale = max(
                0.0,
                min(float(self.config.get("actuator_strength_scale", 0.55)), 1.0),
            )
            curriculum_ratio = min(s / max(self.max_strength, 1.0e-6), 1.0)
            # Actuator latency is much more destructive to a learned gait than
            # comparable sensor noise.  Introduce it later in the curriculum
            # while still reaching the configured endpoint for sim-to-real.
            actuator_ramp_power = max(
                1.0, float(self.config.get("actuator_ramp_power", 2.0))
            )
            actuator_s = (curriculum_ratio**actuator_ramp_power) * actuator_scale

            yaw_max = float(self.config.get("uwb_bearing_bias_rad", 0.05)) * s
            scale_max = float(self.config.get("uwb_distance_scale_error", 0.04)) * s
            self.goal_yaw_bias[ids] = self._uniform((count,), -yaw_max, yaw_max)
            self.goal_scale[ids] = self._uniform((count,), 1.0 - scale_max, 1.0 + scale_max)

            self.proprio_bias[ids] = 0.0
            self.proprio_bias[ids, 0:3] = torch.randn(count, 3, device=self.device) * (0.015 * s)
            self.proprio_bias[ids, 3:6] = torch.randn(count, 3, device=self.device) * (0.005 * s)
            self.proprio_bias[ids, 9:21] = torch.randn(count, 12, device=self.device) * (0.004 * s)
            self.proprio_bias[ids, 21:33] = torch.randn(count, 12, device=self.device) * (0.035 * s)

            # Actuator uncertainty is episode-constant, matching calibration and
            # bus latency better than frame-to-frame jitter.  It has a separate
            # scale because one full control-frame delay is much more damaging
            # to a gait than the same nominal amount of sensor noise.
            global_gain = self._uniform(
                (count, 1), 1.0 - 0.04 * actuator_s, 1.0 + 0.04 * actuator_s
            )
            group_gain_error = self._joint_group_values(
                self.config.get("action_gain_error_by_group", [0.06, 0.08, 0.12]),
                fallback=0.08,
            )
            joint_gain = 1.0 + self._uniform(
                (count, self.num_actions), -1.0, 1.0
            ) * group_gain_error.unsqueeze(0) * actuator_s
            self.action_gain[ids] = global_gain * joint_gain
            group_bias = self._joint_group_values(
                self.config.get("action_bias_abs_by_group", [0.015, 0.020, 0.030]),
                fallback=0.02,
            )
            self.action_bias[ids] = self._uniform(
                (count, self.num_actions), -1.0, 1.0
            ) * group_bias.unsqueeze(0) * actuator_s
            delay_probability = min(float(self.config.get("action_delay_probability", 0.35)) * actuator_s, 0.90)
            group_max_delay = self._joint_group_values(
                self.config.get("action_delay_max_steps_by_group", [3, 2, 4]),
                fallback=float(self.action_delay_max_steps),
            ).round().long().clamp_(0, self.action_delay_max_steps)
            sampled_delay = 1 + torch.floor(
                torch.rand(count, self.num_actions, device=self.device)
                * group_max_delay.clamp(min=1).unsqueeze(0).float()
            ).long()
            if self.num_actions == 12:
                # One actuator bus/leg tends to lag together; share the gate
                # within each leg while retaining hip/thigh/calf delay lengths.
                use_delay = (
                    torch.rand(count, 4, 1, device=self.device) < delay_probability
                ).expand(-1, -1, 3).reshape(count, 12)
            else:
                use_delay = torch.rand(count, self.num_actions, device=self.device) < delay_probability
            self.action_delay[ids] = torch.where(
                use_delay, sampled_delay, torch.zeros_like(sampled_delay)
            )
            group_response = self._joint_group_values(
                self.config.get("response_alpha_max_by_group", [0.14, 0.12, 0.22]),
                fallback=float(self.config.get("response_alpha_max", 0.12)),
            )
            self.response_alpha[ids] = self._uniform(
                (count, self.num_actions), 0.0, 1.0
            ) * group_response.unsqueeze(0) * actuator_s
            proprio_delay_probability = min(float(self.config.get("proprio_delay_probability", 0.10)) * s, 0.30)
            self.proprio_delay_mask[ids] = torch.rand(count, device=self.device) < proprio_delay_probability

            self.action_history[:, ids] = 0.0
            self.previous_executed_action[ids] = 0.0
            self.goal_valid[ids] = False
            self.scan_valid[ids] = False
            self.proprio_valid[ids] = False
            self.goal_stale_left[ids] = 0
            self.goal_dropout_left[ids] = 0

    def apply_observation(self, observation: torch.Tensor) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if not self.enabled or self.strength <= 0.0:
            zero = observation.new_tensor(0.0)
            return observation, {
                "sim2real_strength": zero,
                "sim2real_cycle_phase": zero,
                "sim2real_cycle_pulse": zero,
                "sim2real_uwb_stale_ratio": zero,
                "sim2real_uwb_dropout_ratio": zero,
                "sim2real_proprio_delay_ratio": zero,
            }
        if observation.ndim != 2 or observation.shape[0] != self.num_envs:
            raise ValueError(f"Unexpected TrackNav observation shape: {tuple(observation.shape)}")
        if observation.shape[1] < self.GOAL_END:
            raise ValueError(
                f"TrackNav Sim2Real requires at least {self.GOAL_END} raw observations, "
                f"got {observation.shape[1]}."
            )

        with torch.inference_mode(False), torch.no_grad():
            obs = observation.detach().clone()
            s = float(self.strength)

            proprio = obs[:, : self.PROPRIO_DIM]
            delayed = self.proprio_delay_mask & self.proprio_valid
            proprio = torch.where(delayed.unsqueeze(1), self.previous_proprio, proprio)
            self.previous_proprio.copy_(obs[:, : self.PROPRIO_DIM])
            self.proprio_valid.fill_(True)
            proprio = proprio + self.proprio_bias
            proprio[:, 0:3] += torch.randn_like(proprio[:, 0:3]) * (0.03 * s)
            proprio[:, 3:6] += torch.randn_like(proprio[:, 3:6]) * (0.01 * s)
            proprio[:, 9:21] += torch.randn_like(proprio[:, 9:21]) * (0.008 * s)
            proprio[:, 21:33] += torch.randn_like(proprio[:, 21:33]) * (0.08 * s)
            obs[:, : self.PROPRIO_DIM] = proprio

            scan = obs[:, self.SCAN_START : self.SCAN_END]
            scan_noise = float(self.config.get("height_scan_noise_std", 0.012)) * s
            scan = scan + torch.randn_like(scan) * scan_noise
            scan_hold_probability = min(float(self.config.get("height_scan_stale_probability", 0.015)) * s, 0.10)
            hold_scan = (torch.rand(self.num_envs, device=self.device) < scan_hold_probability) & self.scan_valid
            scan = torch.where(hold_scan.unsqueeze(1), self.last_scan, scan)
            self.last_scan.copy_(scan)
            self.scan_valid.fill_(True)
            obs[:, self.SCAN_START : self.SCAN_END] = scan

            goal = obs[:, self.GOAL_START : self.GOAL_END]
            xy = goal[:, :2]
            angle = self.goal_yaw_bias + torch.randn(self.num_envs, device=self.device) * (0.02 * s)
            c, sn = torch.cos(angle), torch.sin(angle)
            rotated = torch.stack((c * xy[:, 0] - sn * xy[:, 1], sn * xy[:, 0] + c * xy[:, 1]), dim=1)
            goal = goal.clone()
            goal[:, :2] = rotated * self.goal_scale.unsqueeze(1)
            goal[:, :2] += torch.randn_like(goal[:, :2]) * (0.05 * s)
            goal[:, 2:3] += torch.randn_like(goal[:, 2:3]) * (0.025 * s)

            start_stale = torch.rand(self.num_envs, device=self.device) < min(
                float(self.config.get("uwb_stale_probability", 0.003)) * s, 0.03
            )
            stale_duration = torch.randint(2, 7, (self.num_envs,), device=self.device)
            self.goal_stale_left.copy_(torch.where(start_stale, stale_duration, self.goal_stale_left))
            stale = (self.goal_stale_left > 0) & self.goal_valid
            self.goal_stale_left.copy_(torch.clamp(self.goal_stale_left - 1, min=0))

            start_dropout = torch.rand(self.num_envs, device=self.device) < min(
                float(self.config.get("uwb_dropout_probability", 0.0005)) * s, 0.01
            )
            dropout_duration = torch.randint(1, 4, (self.num_envs,), device=self.device)
            self.goal_dropout_left.copy_(torch.where(start_dropout, dropout_duration, self.goal_dropout_left))
            dropout = (self.goal_dropout_left > 0) & self.goal_valid
            self.goal_dropout_left.copy_(torch.clamp(self.goal_dropout_left - 1, min=0))

            hold_goal = stale | dropout
            output_goal = torch.where(hold_goal.unsqueeze(1), self.last_goal, goal)
            update_goal = ~hold_goal
            self.last_goal.copy_(torch.where(update_goal.unsqueeze(1), goal, self.last_goal))
            self.goal_valid.fill_(True)
            obs[:, self.GOAL_START : self.GOAL_END] = output_goal

            metrics = {
                "sim2real_strength": obs.new_tensor(s),
                "sim2real_cycle_phase": obs.new_tensor(self.cycle_phase),
                "sim2real_cycle_pulse": obs.new_tensor(self.cycle_pulse),
                "sim2real_uwb_stale_ratio": stale.float().mean(),
                "sim2real_uwb_dropout_ratio": dropout.float().mean(),
                "sim2real_proprio_delay_ratio": delayed.float().mean(),
                "sim2real_scan_stale_ratio": hold_scan.float().mean(),
            }
            return obs, metrics

    def _joint_group_values(self, values, fallback: float) -> torch.Tensor:
        """Expand hip/thigh/calf settings to the policy action dimension."""
        if not isinstance(values, (list, tuple)) or len(values) != 3:
            values = [fallback, fallback, fallback]
        groups = torch.tensor(values, device=self.device, dtype=torch.float32)
        if self.num_actions == 12:
            # Isaac/Go2 policy order is per-leg: hip, thigh, calf.  This is also
            # consistent with reward joint indices hip=[0,3,6,9].
            return groups.repeat(4)
        # Keep the augmenter usable for non-Go2 action spaces.
        boundaries = torch.div(
            torch.arange(self.num_actions, device=self.device) * 3,
            max(self.num_actions, 1),
            rounding_mode="floor",
        ).clamp_(max=2)
        return groups[boundaries]

    def apply_action(self, action: torch.Tensor) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if not self.enabled or self.strength <= 0.0:
            zero = action.new_tensor(0.0)
            return action, {
                "sim2real_action_delay_ratio": zero,
                "sim2real_action_delay_mean_frames": zero,
                "sim2real_action_delay_nonzero_ratio": zero,
                "sim2real_action_gain_error": zero,
            }
        with torch.inference_mode(False), torch.no_grad():
            target = action.detach().clone() * self.action_gain + self.action_bias
            self.action_history[1:].copy_(self.action_history[:-1].clone())
            self.action_history[0].copy_(target)
            env_ids = torch.arange(self.num_envs, device=self.device).unsqueeze(1)
            action_ids = torch.arange(self.num_actions, device=self.device).unsqueeze(0)
            delayed_target = self.action_history[
                self.action_delay, env_ids, action_ids
            ]
            executed = (1.0 - self.response_alpha) * delayed_target + self.response_alpha * self.previous_executed_action
            self.previous_executed_action.copy_(executed)
            metrics = {
                # Preserve the historic ratio name for dashboard compatibility.
                "sim2real_action_delay_ratio": (self.action_delay > 0).float().mean(),
                "sim2real_action_delay_mean_frames": self.action_delay.float().mean(),
                "sim2real_action_delay_nonzero_ratio": (self.action_delay > 0).float().mean(),
                "sim2real_action_gain_error": torch.abs(self.action_gain - 1.0).mean(),
                "sim2real_action_response_lag": self.response_alpha.mean(),
                "sim2real_actuator_strength": action.new_tensor(
                    min(float(self.strength) / max(float(self.max_strength), 1.0e-6), 1.0)
                    * max(0.0, min(float(self.config.get("actuator_strength_scale", 0.55)), 1.0))
                ),
            }
            return executed, metrics

