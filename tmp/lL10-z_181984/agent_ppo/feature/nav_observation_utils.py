#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""Depth-camera observation helpers."""

import torch


def depth_camera_image(env) -> torch.Tensor:
    """Read, validate, normalize and flatten a TiledCamera depth image.

    This function is deliberately deterministic. Training-only sim-to-real
    perturbations are applied once by ``LBCSensorAugmenter``; keeping random
    augmentation out of the base observation path makes platform evaluation
    reproducible and prevents two independent augmentation layers.

    Valid depths are in ``(0, 5m)`` and are normalized to ``(0, 1)``. Invalid,
    non-finite and out-of-range pixels are represented by zero, matching the
    real sensor's missing-depth convention.
    """
    sensor_name = "depth_camera"
    max_depth = 5.0

    if env is None or not hasattr(env, "scene"):
        raise RuntimeError(
            "depth_camera_image requires an environment with a valid scene"
        )

    sensors = env.scene.sensors
    if sensor_name not in sensors:
        available = list(sensors.keys())
        raise KeyError(
            f"Sensor '{sensor_name}' is missing; available sensors: {available}"
        )

    depth = sensors[sensor_name].data.output["depth"].squeeze(-1)
    if depth.ndim != 3:
        raise ValueError(
            "TiledCamera depth must have shape [N,H,W,1] before squeeze; "
            f"got {tuple(depth.shape)} after squeeze"
        )

    valid = torch.isfinite(depth) & (depth > 0.0) & (depth < max_depth)
    normalized = torch.where(
        valid,
        depth / max_depth,
        torch.zeros_like(depth),
    )
    return normalized.reshape(normalized.shape[0], -1)
