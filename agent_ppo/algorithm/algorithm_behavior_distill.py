#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Behavior/value distillation from a mature flat ActorCritic teacher."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from agent_ppo.model.actor_critic import ActorCritic


class AlgorithmBehaviorDistill:
    """Train an ActorCriticEncoder student from a frozen flat teacher.

    The provincial checkpoint is a plain state_dict with:
      actor input  = 301
      critic input = 316
      action dim   = 12

    Action imitation trains the official Stage-1 encoder and actor. Value
    imitation also initializes the student critic before PPO fine-tuning.
    """

    FORMAT = "standard_ref_distill"

    def __init__(
        self,
        student: nn.Module,
        device: str = "cuda:0",
        learning_rate: float = 3e-4,
        max_grad_norm: float = 1.0,
        action_loss_weight: float = 1.0,
        value_loss_weight: float = 0.25,
        teacher_ckpt: Optional[str] = None,
        num_obs: int = 301,
        num_critic_obs: int = 316,
        num_actions: int = 12,
        teacher_actor_hidden_dims=(512, 256, 128),
        teacher_critic_hidden_dims=(512, 256, 128),
        teacher_activation: str = "elu",
        logger=None,
    ) -> None:
        self.device = device
        self.student = student.to(device)
        self.actor_critic = self.student
        self.learning_rate = learning_rate
        self.max_grad_norm = max_grad_norm
        self.action_loss_weight = action_loss_weight
        self.value_loss_weight = value_loss_weight
        self.logger = logger

        self.teacher = ActorCritic(
            num_obs=num_obs,
            num_critic_obs=num_critic_obs,
            num_actions=num_actions,
            actor_hidden_dims=list(teacher_actor_hidden_dims),
            critic_hidden_dims=list(teacher_critic_hidden_dims),
            activation=teacher_activation,
        ).to(device)
        self.teacher_loaded = False
        self._freeze_teacher()

        self.optimizer = torch.optim.Adam(self.student.parameters(), lr=learning_rate)
        self.current_iteration = 0
        self.total_steps = 0

        if teacher_ckpt:
            self.load_teacher(teacher_ckpt)

    @staticmethod
    def _unwrap_state_dict(state):
        if isinstance(state, dict) and "model_state_dict" in state:
            return state["model_state_dict"]
        if isinstance(state, dict) and "state_dict" in state:
            return state["state_dict"]
        return state

    def _freeze_teacher(self) -> None:
        self.teacher.eval()
        for parameter in self.teacher.parameters():
            parameter.requires_grad = False

    def load_teacher(self, path: str) -> None:
        state = torch.load(path, weights_only=False, map_location=self.device)
        self.load_teacher_state_dict(state, source=path)

    def load_teacher_state_dict(self, state, source: str = "<preload>") -> None:
        state = self._unwrap_state_dict(state)
        if not isinstance(state, dict):
            raise TypeError(f"Unsupported teacher checkpoint type: {type(state)}")
        if "format" in state:
            raise ValueError(
                f"Teacher must be a flat ActorCritic state_dict, got format={state.get('format')}"
            )

        missing, unexpected = self.teacher.load_state_dict(state, strict=False)
        if missing:
            raise KeyError(f"Flat teacher missing keys: {missing}")
        if unexpected and self.logger is not None:
            self.logger.info(f"[BehaviorDistill] ignored teacher keys: {unexpected}")

        # Carry the mature exploration scale into the exported Stage-1 student.
        with torch.no_grad():
            if hasattr(self.teacher, "std") and hasattr(self.student, "std"):
                if self.teacher.std.shape == self.student.std.shape:
                    self.student.std.copy_(self.teacher.std)
            if hasattr(self.teacher, "log_std") and hasattr(self.student, "log_std"):
                if self.teacher.log_std.shape == self.student.log_std.shape:
                    self.student.log_std.copy_(self.teacher.log_std)

        self.teacher_loaded = True
        self._freeze_teacher()
        if self.logger is not None:
            self.logger.info(f"[BehaviorDistill] loaded provincial teacher from {source}")

    def act_teacher(self, obs: torch.Tensor) -> torch.Tensor:
        if not self.teacher_loaded:
            raise RuntimeError("[BehaviorDistill] teacher checkpoint is not loaded")
        with torch.no_grad():
            return self.teacher.act_inference(obs.to(self.device))

    def act_student(self, obs: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.student.act_inference(obs.to(self.device))

    def compute_loss(
        self,
        obs: torch.Tensor,
        critic_obs: torch.Tensor,
    ) -> Dict[str, Any]:
        if not self.teacher_loaded:
            raise RuntimeError("[BehaviorDistill] teacher checkpoint is not loaded")

        obs = obs.to(self.device)
        critic_obs = critic_obs.to(self.device)
        with torch.no_grad():
            teacher_action = self.teacher.act_inference(obs)
            teacher_value = self.teacher.evaluate(critic_obs)

        student_action = self.student.act_inference(obs)
        student_value = self.student.evaluate(critic_obs)

        action_mse = F.mse_loss(student_action, teacher_action)
        value_mse = F.mse_loss(student_value, teacher_value)
        loss = (
            self.action_loss_weight * action_mse
            + self.value_loss_weight * value_mse
        )

        with torch.no_grad():
            action_l2 = (
                (student_action - teacher_action)
                .pow(2)
                .sum(dim=-1)
                .sqrt()
                .mean()
            )
            action_cos = F.cosine_similarity(
                student_action,
                teacher_action,
                dim=-1,
            ).mean()
            value_l1 = (student_value - teacher_value).abs().mean()

        return {
            "loss": loss,
            "action_mse": action_mse,
            "value_mse": value_mse,
            "action_l2": action_l2,
            "action_cos": action_cos,
            "value_l1": value_l1,
        }

    def update(self, obs: torch.Tensor, critic_obs: torch.Tensor) -> Dict[str, float]:
        losses = self.compute_loss(obs, critic_obs)

        self.optimizer.zero_grad()
        losses["loss"].backward()
        grad_norm = nn.utils.clip_grad_norm_(
            self.student.parameters(),
            self.max_grad_norm,
        )
        self.optimizer.step()
        self.total_steps += 1

        return {
            "loss": float(losses["loss"].item()),
            "action_mse": float(losses["action_mse"].item()),
            "value_mse": float(losses["value_mse"].item()),
            "action_l2": float(losses["action_l2"].item()),
            "action_cos": float(losses["action_cos"].item()),
            "value_l1": float(losses["value_l1"].item()),
            "grad_norm": float(grad_norm.item()),
        }

    def train_mode(self) -> None:
        self.student.train()
        self.teacher.eval()

    def eval_mode(self) -> None:
        self.student.eval()
        self.teacher.eval()

    def save(self, path: str, **kwargs) -> None:
        saved = {
            "format": self.FORMAT,
            "student_state_dict": self.student.state_dict(),
            "teacher_state_dict": self.teacher.state_dict(),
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
        if not isinstance(checkpoint, dict) or checkpoint.get("format") != self.FORMAT:
            raise ValueError(f"Not a {self.FORMAT} checkpoint: {path}")

        self.student.load_state_dict(checkpoint["student_state_dict"])
        if "teacher_state_dict" in checkpoint:
            self.teacher.load_state_dict(checkpoint["teacher_state_dict"])
            self.teacher_loaded = True
            self._freeze_teacher()
        if load_optimizer and "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_iteration = int(checkpoint.get("current_iteration", 0))
        self.total_steps = int(checkpoint.get("total_steps", 0))
