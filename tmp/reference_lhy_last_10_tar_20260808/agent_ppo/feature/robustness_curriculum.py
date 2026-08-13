#!/usr/bin/env python3
"""Training-only sensor/actuator robustness curriculum for Track PPO.

The simulator remains the source of clean critic observations.  Only actor
goal features and actions sent to the environment are perturbed; PPO stores
the action sampled by the policy, not the perturbed actuator command.
"""

import torch


class RobustnessCurriculum:
    TIER_NAMES = ("clean", "mild", "medium", "hard")

    def __init__(self, usr_conf, num_envs, num_actions, device):
        cfg = usr_conf.get("robustness", {})
        self.enabled = bool(cfg.get("enabled", True))
        self.num_envs = int(num_envs)
        self.num_actions = int(num_actions)
        self.device = torch.device(device)
        self.goal_dims = int(cfg.get("goal_dims", 3))
        self.phase_updates = tuple(int(v) for v in cfg.get("phase_updates", [25, 100, 250]))
        self.phase = -1
        self.tier = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.goal_bias = torch.zeros(self.num_envs, device=self.device)
        self.distance_scale = torch.ones(self.num_envs, device=self.device)
        self.action_gain = torch.ones(self.num_envs, self.num_actions, device=self.device)
        self.delay_enabled = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.previous_action = torch.zeros(self.num_envs, self.num_actions, device=self.device)
        # Keep persistent buffers created outside torch.inference_mode().  The
        # rollout loop only copies values into them; replacing them with
        # `tensor.clone()` inside inference mode would turn them into inference
        # tensors that cannot be updated by the next curriculum phase.
        self.previous_goal = torch.zeros(self.num_envs, self.goal_dims, device=self.device)
        self._last_stats = {}
        self.set_update(0, force=True)

    def _phase_for_update(self, update):
        if update < self.phase_updates[0]:
            return 0
        if update < self.phase_updates[1]:
            return 1
        if update < self.phase_updates[2]:
            return 2
        return 3

    @staticmethod
    def _ratios(phase):
        return (
            (1.00, 0.00, 0.00, 0.00),
            (0.70, 0.30, 0.00, 0.00),
            (0.40, 0.45, 0.15, 0.00),
            (0.20, 0.45, 0.30, 0.05),
        )[phase]

    def set_update(self, update, force=False):
        phase = self._phase_for_update(int(update)) if self.enabled else 0
        if not force and phase == self.phase:
            return
        self.phase = phase
        ratios = torch.tensor(self._ratios(phase), device=self.device)
        self.tier = torch.multinomial(ratios, self.num_envs, replacement=True)
        self._resample(torch.ones(self.num_envs, dtype=torch.bool, device=self.device), preserve_tier=True)

    def _resample(self, mask, preserve_tier=False):
        ids = mask.nonzero(as_tuple=False).squeeze(-1)
        if ids.numel() == 0:
            return
        if not preserve_tier:
            ratios = torch.tensor(self._ratios(self.phase), device=self.device)
            self.tier[ids] = torch.multinomial(ratios, ids.numel(), replacement=True)

        tier = self.tier[ids]
        bearing_bias = torch.tensor((0.0, 0.02, 0.05, 0.10), device=self.device)[tier]
        distance_scale = torch.tensor((0.0, 0.01, 0.03, 0.07), device=self.device)[tier]
        gain = torch.tensor((0.0, 0.02, 0.05, 0.10), device=self.device)[tier]
        delay_p = torch.tensor((0.0, 0.10, 0.30, 0.50), device=self.device)[tier]

        self.goal_bias[ids] = (2.0 * torch.rand(ids.numel(), device=self.device) - 1.0) * bearing_bias
        self.distance_scale[ids] = 1.0 + (
            2.0 * torch.rand(ids.numel(), device=self.device) - 1.0
        ) * distance_scale
        self.action_gain[ids] = 1.0 + (
            2.0 * torch.rand(ids.numel(), self.num_actions, device=self.device) - 1.0
        ) * gain.unsqueeze(1)
        self.delay_enabled[ids] = torch.rand(ids.numel(), device=self.device) < delay_p
        self.previous_action[ids] = 0.0

    def reset(self, dones):
        mask = dones.to(self.device).bool().reshape(-1)
        self._resample(mask)
        self.previous_goal[mask] = 0.0

    def augment_observation(self, obs):
        if not self.enabled or obs.shape[1] < self.goal_dims:
            return obs
        out = obs.clone()
        start = out.shape[1] - 7
        goal = out[:, start : start + self.goal_dims]
        if self.previous_goal.shape != goal.shape:
            raise RuntimeError(
                f"Robustness goal buffer shape {tuple(self.previous_goal.shape)} "
                f"does not match actor goal shape {tuple(goal.shape)}"
            )

        # Feature contract: local x/10, local y/10, distance/20.
        x, y = goal[:, 0] * 10.0, goal[:, 1] * 10.0
        distance = torch.sqrt(torch.square(x) + torch.square(y)).clamp_min(1.0e-5)
        bearing = torch.atan2(y, x)
        tier = self.tier
        bearing_std = torch.tensor((0.0, 0.015, 0.035, 0.060), device=self.device)[tier]
        distance_std = torch.tensor((0.0, 0.030, 0.080, 0.150), device=self.device)[tier]
        stale_p = torch.tensor((0.0, 0.001, 0.004, 0.008), device=self.device)[tier]

        bearing = bearing + self.goal_bias + torch.randn_like(bearing) * bearing_std
        distance = torch.clamp(
            distance * self.distance_scale + torch.randn_like(distance) * distance_std,
            min=0.0,
        )
        noisy = torch.stack(
            (distance * torch.cos(bearing) / 10.0, distance * torch.sin(bearing) / 10.0, distance / 20.0),
            dim=1,
        )
        stale = torch.rand(self.num_envs, device=self.device) < stale_p
        noisy = torch.where(stale.unsqueeze(1), self.previous_goal, noisy)
        out[:, start : start + self.goal_dims] = noisy
        self.previous_goal.copy_(noisy)
        self._last_stats = {
            "robustness_phase": float(self.phase),
            "robustness_stale_ratio": stale.float().mean().item(),
            "robustness_delay_ratio": self.delay_enabled.float().mean().item(),
            "robustness_gain_error": torch.abs(self.action_gain - 1.0).mean().item(),
        }
        return out

    def augment_action(self, action):
        if not self.enabled:
            return action
        gained = action * self.action_gain
        executed = torch.where(self.delay_enabled.unsqueeze(1), self.previous_action, gained)
        self.previous_action.copy_(gained)
        return executed

    def stats(self):
        return dict(self._last_stats)
