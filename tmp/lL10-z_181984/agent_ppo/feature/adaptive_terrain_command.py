"""Continuous terrain-conditioned command generation without difficulty labels."""

import torch


def _gate_mask(gate, reference, *names):
    """Read a gate mask while remaining compatible with older gate producers."""
    for name in names:
        value = gate.get(name)
        if value is not None:
            return torch.as_tensor(value, device=reference.device).bool()
    return torch.zeros_like(reference, dtype=torch.bool)


def adaptive_stair_speed(gate, conf: dict, fallback_vx):
    """Return geometry risk in [0, 1] and a direction-aware stair speed."""
    signal = torch.nan_to_num(gate["difficulty_signal"].float(), nan=0.0, posinf=1.0, neginf=0.0)
    low = float(conf.get("stair_adaptive_risk_low", 0.045))
    high = max(float(conf.get("stair_adaptive_risk_high", 0.20)), low + 1.0e-4)
    risk = ((signal - low) / (high - low)).clamp_(0.0, 1.0)
    # Smoothstep prevents command chatter around the flat/stair boundary.
    risk = risk * risk * (3.0 - 2.0 * risk)

    fallback = torch.as_tensor(fallback_vx, device=signal.device, dtype=signal.dtype)
    if fallback.ndim == 0:
        fallback = fallback.expand_as(signal)
    up_min = float(conf.get("stair_adaptive_up_speed_min", 0.28))
    up_max = float(conf.get("stair_adaptive_up_speed_max", 0.49))
    down_max = float(conf.get("stair_adaptive_down_speed_max", 0.24))
    down_min = float(conf.get("stair_adaptive_down_speed_min", 0.14))
    unknown_min = float(conf.get("stair_adaptive_unknown_speed_min", 0.25))
    unknown_max = float(conf.get("stair_adaptive_unknown_speed_max", 0.34))

    up_speed = up_min + risk * (up_max - up_min)
    down_speed = down_max - risk * (down_max - down_min)
    unknown_speed = unknown_min + risk * (unknown_max - unknown_min)
    up = _gate_mask(gate, signal, "up", "up_mask", "stair_up")
    down = _gate_mask(gate, signal, "down", "down_mask", "stair_down")
    available = _gate_mask(gate, signal, "available", "difficulty_active", "active")
    target = torch.where(up, up_speed, unknown_speed)
    target = torch.where(down, down_speed, target)
    target = torch.where(available, target, fallback)
    return risk.to(dtype=fallback.dtype), target.to(dtype=fallback.dtype)


def smooth_adaptive_speed(previous, target, active, conf: dict):
    """Low-pass the command so noisy depth frames cannot cause left/right surging."""
    alpha = min(max(float(conf.get("stair_adaptive_speed_alpha", 0.18)), 0.01), 1.0)
    smoothed = previous + alpha * (target - previous)
    return torch.where(active.bool(), smoothed, previous)
