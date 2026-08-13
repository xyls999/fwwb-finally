#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Utilities for masking the 16x16 height-scan observation."""

import torch


HEIGHT_SCAN_ROWS = 16
HEIGHT_SCAN_COLS = 16
HEIGHT_SCAN_DIM = HEIGHT_SCAN_ROWS * HEIGHT_SCAN_COLS
NEAR_HALF_COLS = 5


def zero_near_height_scan(obs: torch.Tensor, scan_start: int) -> torch.Tensor:
    """Zero height_scan[:, :, 0:5] while keeping the rest unchanged."""
    scan_end = scan_start + HEIGHT_SCAN_DIM
    if obs.shape[-1] < scan_end:
        raise ValueError(
            f"Observation dim {obs.shape[-1]} is too small for height_scan "
            f"slice [{scan_start}:{scan_end}]."
        )

    masked_obs = obs.clone()
    scan_mask = torch.ones(
        HEIGHT_SCAN_ROWS,
        HEIGHT_SCAN_COLS,
        dtype=masked_obs.dtype,
        device=masked_obs.device,
    )
    scan_mask[:, :NEAR_HALF_COLS] = 0.0
    masked_obs[..., scan_start:scan_end] = (
        masked_obs[..., scan_start:scan_end] * scan_mask.reshape(-1)
    )
    return masked_obs
