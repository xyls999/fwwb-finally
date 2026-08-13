"""Checkpoint migration helpers for staged Track teacher training."""

from __future__ import annotations

from typing import Dict, Tuple

import torch


def build_track_teacher_warmstart(
    pretrained: Dict[str, torch.Tensor],
    current_state: Dict[str, torch.Tensor],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, list[str]]]:
    """Build a safe Track PPO state from a legacy flat teacher checkpoint.

    Exact encoder/actor parameters are reused.  The only supported shape
    migration is the first actor layer gaining appended observation columns
    (for example 77 -> 80 when goal features are added); new columns start at
    zero.  Missing critic/std parameters retain the current model's initialized
    values so PPO can train them from scratch.
    """
    if not isinstance(pretrained, dict):
        raise ValueError("Track teacher checkpoint must be a state_dict")
    if not any(str(key).startswith("encoder.") for key in pretrained) or not any(
        str(key).startswith("actor.") for key in pretrained
    ):
        raise ValueError("Track teacher checkpoint must contain encoder.* and actor.* keys")

    merged = {key: value.detach().clone() for key, value in current_state.items()}
    report = {"exact": [], "expanded": [], "initialized": []}

    for key, current_value in current_state.items():
        old_value = pretrained.get(key)
        if old_value is None:
            report["initialized"].append(key)
            continue
        if not isinstance(old_value, torch.Tensor):
            raise ValueError(f"Checkpoint value for {key} is not a tensor")
        old_value = old_value.to(device=current_value.device, dtype=current_value.dtype)
        if old_value.shape == current_value.shape:
            merged[key] = old_value.detach().clone()
            report["exact"].append(key)
            continue
        if (
            key == "actor.0.weight"
            and old_value.ndim == 2
            and current_value.ndim == 2
            and old_value.shape[0] == current_value.shape[0]
            and old_value.shape[1] < current_value.shape[1]
        ):
            expanded = torch.zeros_like(current_value)
            expanded[:, : old_value.shape[1]] = old_value
            merged[key] = expanded
            report["expanded"].append(key)
            continue
        raise ValueError(
            "Unsupported Track teacher shape mismatch for "
            f"{key}: checkpoint={tuple(old_value.shape)}, "
            f"current={tuple(current_value.shape)}"
        )

    return merged, report
