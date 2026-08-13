from __future__ import annotations

import torch

from agent_ppo.recovery.faults import ActionFaultConfig, ActionFaultInjector
from agent_ppo.recovery.stair_events import RecoveryEventTracker, StairTrapScheduler


def test_trap_scheduler_starts_mid_episode_and_uses_hold_state():
    injector = ActionFaultInjector(
        4,
        12,
        device="cpu",
        seed=1,
        config=ActionFaultConfig(release_frames=2),
    )
    action = torch.zeros(4, 12)
    injector.apply(action)
    scheduler = StairTrapScheduler(4, device="cpu", seed=2)
    ids = torch.arange(4)
    scheduler.reset(
        ids,
        enabled=torch.tensor([True, False, True, False]),
        start_frames_range=(2, 2),
    )

    assert not scheduler.step(injector, action, hold_frames_range=(8, 8)).any()
    started = scheduler.step(injector, action, hold_frames_range=(8, 8))
    assert torch.equal(started, torch.tensor([True, False, True, False]))
    assert torch.equal(injector.hold_active_mask(), started)


def test_recovery_event_requires_sustained_progress_after_release():
    tracker = RecoveryEventTracker(
        1,
        device="cpu",
        recovery_confirm_frames=3,
        recovery_timeout_frames=8,
    )
    zero = torch.tensor([False])
    active = torch.tensor([True])
    command = torch.tensor([0.14])
    slow = torch.tensor([0.0])
    moving = torch.tensor([0.10])
    tilt = torch.tensor([0.10])

    first = tracker.update(
        trap_active=active,
        trap_started=active,
        command_vx=command,
        measured_vx=slow,
        tilt=tilt,
        dones=zero,
    )
    assert first.started == 1 and first.recovered == 0
    tracker.update(
        trap_active=zero,
        trap_started=zero,
        command_vx=command,
        measured_vx=moving,
        tilt=tilt,
        dones=zero,
    )
    tracker.update(
        trap_active=zero,
        trap_started=zero,
        command_vx=command,
        measured_vx=moving,
        tilt=tilt,
        dones=zero,
    )
    success = tracker.update(
        trap_active=zero,
        trap_started=zero,
        command_vx=command,
        measured_vx=moving,
        tilt=tilt,
        dones=zero,
    )
    assert success.recovered == 1
    assert success.reward.item() > 0.9


def test_recovery_event_times_out_when_robot_remains_stuck():
    tracker = RecoveryEventTracker(
        1,
        device="cpu",
        recovery_confirm_frames=2,
        recovery_timeout_frames=3,
    )
    false = torch.tensor([False])
    tracker.update(
        trap_active=torch.tensor([True]),
        trap_started=torch.tensor([True]),
        command_vx=torch.tensor([0.14]),
        measured_vx=torch.tensor([0.0]),
        tilt=torch.tensor([0.10]),
        dones=false,
    )
    result = None
    for _ in range(3):
        result = tracker.update(
            trap_active=false,
            trap_started=false,
            command_vx=torch.tensor([0.14]),
            measured_vx=torch.tensor([0.0]),
            tilt=torch.tensor([0.10]),
            dones=false,
        )
    assert result is not None and result.failed == 1
    assert result.reward.item() < -0.9
