#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Distill depth images into the scan used by a frozen standard policy."""

from __future__ import annotations

import os
from collections import deque
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from agent_ppo.model.actor_critic import ActorCritic


class AlgorithmDepthScanDistill:
    """Train only the depth-to-scan CNN; never update the provincial policy."""

    FORMAT = "lbc_loco"

    def __init__(
        self,
        scan_predictor: nn.Module,
        device: str = "cuda:0",
        learning_rate: float = 3e-4,
        max_grad_norm: float = 1.0,
        scan_loss_weight: float = 1.0,
        action_loss_weight: float = 1.0,
        proprio_dim: int = 45,
        scan_dim: int = 256,
        depth_shape: Tuple[int, int, int] = (180, 320, 1),
        num_critic_obs: int = 316,
        num_actions: int = 12,
        actor_hidden_dims=(512, 256, 128),
        critic_hidden_dims=(512, 256, 128),
        activation: str = "elu",
    ) -> None:
        self.device = device
        self.scan_predictor = scan_predictor.to(device)
        self.proprio_dim = proprio_dim
        self.scan_dim = scan_dim
        self.depth_shape = depth_shape
        self.depth_dim = depth_shape[0] * depth_shape[1] * depth_shape[2]
        self.max_grad_norm = max_grad_norm
        self.scan_loss_weight = scan_loss_weight
        self.action_loss_weight = action_loss_weight
        self.learning_rate = learning_rate

        self.teacher = ActorCritic(
            num_obs=proprio_dim + scan_dim,
            num_critic_obs=num_critic_obs,
            num_actions=num_actions,
            actor_hidden_dims=actor_hidden_dims,
            critic_hidden_dims=critic_hidden_dims,
            activation=activation,
        ).to(device)
        self.teacher_loaded = False
        self._freeze_teacher()

        self.optimizer = torch.optim.Adam(
            self.scan_predictor.parameters(),
            lr=learning_rate,
        )
        self.current_iteration = 0
        self.total_steps = 0
        self.loss_buffer = deque(maxlen=100)

    def _freeze_teacher(self) -> None:
        self.teacher.eval()
        for parameter in self.teacher.parameters():
            parameter.requires_grad_(False)

    def _split_obs(self, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        expected = self.proprio_dim + self.scan_dim + self.depth_dim
        if obs.shape[-1] < expected:
            raise ValueError(
                f"Depth-scan observation needs {expected} values, "
                f"got shape={tuple(obs.shape)}"
            )
        p_end = self.proprio_dim
        s_end = p_end + self.scan_dim
        d_end = s_end + self.depth_dim
        return {
            "proprio": obs[..., :p_end],
            "height_scan": obs[..., p_end:s_end],
            "depth_image": obs[..., s_end:d_end].reshape(
                -1,
                self.depth_shape[0],
                self.depth_shape[1],
                self.depth_shape[2],
            ),
        }

    @staticmethod
    def _unwrap_state(checkpoint):
        if not isinstance(checkpoint, dict):
            return checkpoint
        if "model_state_dict" in checkpoint:
            return checkpoint["model_state_dict"]
        if "state_dict" in checkpoint:
            return checkpoint["state_dict"]
        return checkpoint

    def load_teacher(self, path: str) -> None:
        checkpoint = torch.load(path, weights_only=False, map_location=self.device)
        state = self._unwrap_state(checkpoint)
        if not isinstance(state, dict) or not any(
            str(key).startswith("actor.") for key in state
        ):
            raise ValueError(
                f"{path} is not the provincial flat ActorCritic checkpoint."
            )
        self.teacher.load_state_dict(state, strict=True)
        self.teacher_loaded = True
        self._freeze_teacher()

    def predict_scan(self, obs: torch.Tensor) -> torch.Tensor:
        parts = self._split_obs(obs)
        return self.scan_predictor(parts["depth_image"])

    def act_teacher(self, obs: torch.Tensor) -> torch.Tensor:
        parts = self._split_obs(obs)
        actor_obs = torch.cat(
            [parts["proprio"], parts["height_scan"]],
            dim=-1,
        )
        with torch.no_grad():
            return self.teacher.act_inference(actor_obs)

    def act_student(self, obs: torch.Tensor) -> torch.Tensor:
        parts = self._split_obs(obs)
        with torch.no_grad():
            predicted_scan = self.scan_predictor(parts["depth_image"])
            actor_obs = torch.cat([parts["proprio"], predicted_scan], dim=-1)
            return self.teacher.act_inference(actor_obs)

    def compute_loss(self, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        if not self.teacher_loaded:
            raise RuntimeError("Provincial standard teacher has not been loaded.")

        parts = self._split_obs(obs)
        predicted_scan = self.scan_predictor(parts["depth_image"])
        true_scan = parts["height_scan"]

        with torch.no_grad():
            teacher_action = self.teacher.act_inference(
                torch.cat([parts["proprio"], true_scan], dim=-1)
            )
        student_action = self.teacher.act_inference(
            torch.cat([parts["proprio"], predicted_scan], dim=-1)
        )

        scan_mse = F.mse_loss(predicted_scan, true_scan)
        scan_l1 = F.l1_loss(predicted_scan, true_scan)
        action_mse = F.mse_loss(student_action, teacher_action)
        loss = (
            self.scan_loss_weight * scan_mse
            + self.action_loss_weight * action_mse
        )

        with torch.no_grad():
            action_cos = F.cosine_similarity(
                student_action,
                teacher_action,
                dim=-1,
            ).mean()
            scan_cos = F.cosine_similarity(
                predicted_scan,
                true_scan,
                dim=-1,
            ).mean()

        return {
            "loss": loss,
            "scan_mse": scan_mse,
            "scan_l1": scan_l1,
            "action_mse": action_mse,
            "action_cos": action_cos,
            "scan_cos": scan_cos,
        }

    def update(self, obs: torch.Tensor) -> Dict[str, float]:
        losses = self.compute_loss(obs)
        self.optimizer.zero_grad()
        losses["loss"].backward()
        grad_norm = nn.utils.clip_grad_norm_(
            self.scan_predictor.parameters(),
            self.max_grad_norm,
        )
        self.optimizer.step()
        self.total_steps += 1
        self.loss_buffer.append(float(losses["loss"].item()))

        return {
            "loss": float(losses["loss"].item()),
            "scan_mse": float(losses["scan_mse"].item()),
            "scan_l1": float(losses["scan_l1"].item()),
            "action_mse": float(losses["action_mse"].item()),
            "action_cos": float(losses["action_cos"].item()),
            "scan_cos": float(losses["scan_cos"].item()),
            "grad_norm": float(grad_norm.item()),
        }

    def train_mode(self) -> None:
        self.scan_predictor.train()
        self._freeze_teacher()

    def eval_mode(self) -> None:
        self.scan_predictor.eval()
        self._freeze_teacher()

    def save(
        self,
        path: str,
        format_tag: str = "lbc_loco",
        **kwargs,
    ) -> None:
        if format_tag != self.FORMAT:
            raise ValueError(
                f"Expected format_tag={self.FORMAT}, got {format_tag}"
            )
        saved = {
            "format": format_tag,
            "vision_encoder_state_dict": self.scan_predictor.state_dict(),
            "teacher_actor_state_dict": self.teacher.actor.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "current_iteration": self.current_iteration,
            "total_steps": self.total_steps,
            "learning_rate": self.learning_rate,
        }
        saved.update(kwargs)
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        torch.save(saved, path)

    def load(self, path: str, load_optimizer: bool = True) -> None:
        checkpoint = torch.load(
            path,
            weights_only=False,
            map_location=self.device,
        )
        if checkpoint.get("format") != self.FORMAT:
            raise ValueError(
                f"Expected format={self.FORMAT}, got "
                f"{checkpoint.get('format')} from {path}"
            )
        if "vision_encoder_state_dict" not in checkpoint:
            raise ValueError(
                f"{path} is an incompatible lbc_loco checkpoint: "
                "vision_encoder_state_dict is missing."
            )
        if "teacher_actor_state_dict" not in checkpoint:
            raise ValueError(
                f"{path} is an incompatible lbc_loco checkpoint: "
                "teacher_actor_state_dict is missing."
            )
        self.scan_predictor.load_state_dict(
            checkpoint["vision_encoder_state_dict"]
        )
        self.teacher.actor.load_state_dict(
            checkpoint["teacher_actor_state_dict"]
        )
        self.teacher_loaded = True
        self._freeze_teacher()
        if load_optimizer and "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_iteration = int(checkpoint.get("current_iteration", 0))
        self.total_steps = int(checkpoint.get("total_steps", 0))
