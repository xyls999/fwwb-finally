#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Depth-image to privileged height-scan predictor."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from agent_ppo.model.simple_cnn import SimpleCNN


class DepthToScanCNN(nn.Module):
    """Predict the 16x16 height scan expected by the provincial policy."""

    def __init__(
        self,
        image_shape: Tuple[int, int, int] = (180, 320, 1),
        scan_dim: int = 256,
    ) -> None:
        super().__init__()
        self.image_shape = image_shape
        self.scan_dim = scan_dim
        self.cnn = SimpleCNN(input_shape=image_shape, output_dim=scan_dim)

    def forward(self, depth_image: torch.Tensor) -> torch.Tensor:
        return self.cnn(depth_image)

