"""Mid-episode foot-trap scheduling and event-labelled recovery metrics."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from agent_ppo.recovery.faults import ActionFaultInjector


_LEGS = ("front_left", "front_right", "rear_left", "rear_right")


class StairTrapScheduler:
    """Inject one actuator hold at a random point in each selected episode."""

    def __init__(self, num_envs: int, *, device, seed: int) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        generator_device = self.device if self.device.type == "cuda" else torch.device("cpu")
        self.generator = torch.Generator(device=generator_device).manual_seed(int(seed))
        self._generator_device = generator_device
        self.countdown = torch.full(
            (self.num_envs,), -1, dtype=torch.long, device=self.device
        )
        self.scheduled = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def reset(self, env_ids, *, enabled, start_frames_range) -> None:
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).reshape(-1)
        if ids.numel() == 0:
            return
        enabled = torch.as_tensor(enabled, device=self.device, dtype=torch.bool).reshape(-1)
        if enabled.shape != ids.shape:
            raise ValueError("enabled must match env_ids")
        low, high = (int(start_frames_range[0]), int(start_frames_range[1]))
        if low < 0 or low > high:
            raise ValueError("start_frames_range is invalid")
        self.scheduled[ids] = enabled
        self.countdown[ids] = -1
        active_ids = ids[enabled]
        if active_ids.numel():
            self.countdown[active_ids] = self._randint(
                low, high + 1, (active_ids.numel(),)
            )

    def step(self, injector: ActionFaultInjector, action, *, hold_frames_range):
        if injector.num_envs != self.num_envs:
            raise ValueError("injector and scheduler num_envs differ")
        ticking = self.scheduled & (self.countdown > 0)
        self.countdown[ticking] -= 1
        ready = self.scheduled & (self.countdown == 0)
        ready_ids = torch.nonzero(ready, as_tuple=False).flatten()
        started = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        if ready_ids.numel() == 0:
            return started

        low, high = (int(hold_frames_range[0]), int(hold_frames_range[1]))
        if low <= 0 or low > high:
            raise ValueError("hold_frames_range must contain positive frames")
        durations = self._randint(low, high + 1, (ready_ids.numel(),))
        # Stair toe strikes are front-leg dominated, while a smaller rear-leg
        # population prevents a policy that only learns one hard-coded reflex.
        leg_draw = self._randint(0, 10, (ready_ids.numel(),))
        leg_index = torch.where(leg_draw < 4, 0, torch.where(leg_draw < 8, 1, leg_draw - 6))
        for leg_id, leg_name in enumerate(_LEGS):
            for duration in durations[leg_index == leg_id].unique().tolist():
                select = (leg_index == leg_id) & (durations == duration)
                ids = ready_ids[select]
                injector.start_leg_hold(
                    ids,
                    leg=leg_name,
                    frames=int(duration),
                    action=action.index_select(0, ids),
                )
        started[ready_ids] = True
        self.scheduled[ready_ids] = False
        self.countdown[ready_ids] = -1
        return started

    def _randint(self, low, high, shape):
        if low + 1 == high:
            return torch.full(shape, low, dtype=torch.long, device=self.device)
        return torch.randint(
            low, high, shape, generator=self.generator, device=self._generator_device
        ).to(self.device)


@dataclass(frozen=True)
class RecoveryEventStep:
    reward: torch.Tensor
    started: int
    recovered: int
    failed: int


class RecoveryEventTracker:
    """Label recovery from a released trap using motion and attitude evidence."""

    def __init__(
        self,
        num_envs: int,
        *,
        device,
        recovery_speed: float = 0.07,
        recovery_confirm_frames: int = 18,
        recovery_timeout_frames: int = 90,
        max_tilt: float = 0.20,
    ) -> None:
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.recovery_speed = float(recovery_speed)
        self.recovery_confirm_frames = int(recovery_confirm_frames)
        self.recovery_timeout_frames = int(recovery_timeout_frames)
        self.max_tilt = float(max_tilt)
        self.previous_active = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.pending = torch.zeros_like(self.previous_active)
        self.elapsed = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.progress = torch.zeros_like(self.elapsed)

    def update(self, *, trap_active, trap_started, command_vx, measured_vx, tilt, dones):
        trap_active = self._mask(trap_active, "trap_active")
        trap_started = self._mask(trap_started, "trap_started")
        dones = self._mask(dones, "dones")
        command_vx = self._signal(command_vx, "command_vx")
        measured_vx = self._signal(measured_vx, "measured_vx")
        tilt = self._signal(tilt, "tilt")

        released = self.previous_active & ~trap_active
        self.pending |= released
        candidate = self.pending & ~dones
        self.elapsed[candidate] += 1
        stable_progress = candidate & (command_vx > 0.12) & (
            measured_vx >= self.recovery_speed
        ) & (tilt < self.max_tilt)
        self.progress = torch.where(stable_progress, self.progress + 1, torch.zeros_like(self.progress))
        recovered = candidate & (self.progress >= self.recovery_confirm_frames)
        failed = (self.pending & dones) | (
            candidate & (self.elapsed >= self.recovery_timeout_frames)
        )

        reward = torch.zeros(self.num_envs, device=self.device, dtype=measured_vx.dtype)
        recovering = (trap_active | self.pending) & ~dones
        reward += 0.02 * recovering * torch.clamp(
            measured_vx / max(self.recovery_speed, 1.0e-6), 0.0, 1.0
        )
        reward -= 0.02 * (recovering & (measured_vx < 0.045))
        reward += recovered.to(reward.dtype)
        reward -= failed.to(reward.dtype)

        finished = recovered | failed | dones
        self.pending[finished] = False
        self.elapsed[finished] = 0
        self.progress[finished] = 0
        self.previous_active = trap_active & ~dones
        return RecoveryEventStep(
            reward=reward,
            started=int(trap_started.sum().item()),
            recovered=int(recovered.sum().item()),
            failed=int(failed.sum().item()),
        )

    def _mask(self, value, name):
        value = torch.as_tensor(value, device=self.device, dtype=torch.bool).reshape(-1)
        if value.shape != (self.num_envs,):
            raise ValueError(f"{name} must have shape ({self.num_envs},)")
        return value

    def _signal(self, value, name):
        value = torch.as_tensor(value, device=self.device).reshape(-1)
        if value.shape != (self.num_envs,):
            raise ValueError(f"{name} must have shape ({self.num_envs},)")
        return value
