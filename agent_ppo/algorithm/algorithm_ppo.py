#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""

from __future__ import annotations

import math
import os
import time

import torch
import torch.nn as nn
from typing import Any

from agent_ppo.feature.definition import RolloutStorage


class AlgorithmPPO:
    """
    PPO algorithm for training locomotion policies
    PPO算法，用于训练运动策略
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device = None,
        logger: Any = None,
        monitor: Any = None,
        # PPO hyperparameters
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        learning_rate: float = 1e-3,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        normalize_value_loss: bool = True,
        num_mini_batches: int = 4,
        num_learning_epochs: int = 5,
        desired_kl: float = 0.01,
        schedule: str = "adaptive",
        **kwargs,
    ):
        """
        Initialize PPO algorithm
        初始化PPO算法

        Args:
            model: Actor-critic network (ActorCritic or ActorCriticEncoder)
            model: Actor-Critic网络（ActorCritic或ActorCriticEncoder）
            optimizer: Optimizer for model parameters
            optimizer: 模型参数优化器
            device: Device for computation
            device: 计算设备
            logger: Logger for metrics
            logger: 指标日志记录器
            monitor: Monitor for performance tracking
            monitor: 性能监控器
            clip_param: PPO clip parameter (epsilon)
            clip_param: PPO裁剪参数（epsilon）
            gamma: Discount factor
            gamma: 折扣因子
            lam: GAE lambda parameter
            lam: GAE lambda参数
            value_loss_coef: Coefficient for value loss
            value_loss_coef: 价值损失系数
            entropy_coef: Coefficient for entropy bonus
            entropy_coef: 熵奖励系数
            learning_rate: Initial learning rate
            learning_rate: 初始学习率
            max_grad_norm: Max gradient norm for clipping
            max_grad_norm: 梯度裁剪最大范数
            use_clipped_value_loss: Whether to clip value loss
            use_clipped_value_loss: 是否裁剪价值损失
            normalize_value_loss: Whether to normalize value loss by returns variance
            normalize_value_loss: 是否按回报方差归一化价值损失
            num_mini_batches: Number of mini-batches per epoch
            num_mini_batches: 每个epoch的mini-batch数量
            num_learning_epochs: Number of epochs per update
            num_learning_epochs: 每次更新的epoch数量
            desired_kl: Target KL divergence for adaptive learning rate
            desired_kl: 自适应学习率的目标KL散度
            schedule: Learning rate schedule ("adaptive" or "fixed")
            schedule: 学习率调度策略（"adaptive"或"fixed"）
        """
        self.device = device
        self.actor_critic = model
        self.optimizer = optimizer
        self.logger = logger
        self.monitor = monitor

        # PPO hyperparameters
        # PPO超参数
        self.clip_param = clip_param
        self.gamma = gamma
        self.lam = lam
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.learning_rate = learning_rate
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.normalize_value_loss = normalize_value_loss
        self.num_mini_batches = num_mini_batches
        self.num_learning_epochs = num_learning_epochs
        self.desired_kl = desired_kl
        self.schedule = schedule

        # Std clamp keeps exploration useful but bounded. Without the upper
        # bound a high entropy run can keep inflating std and destroy gait.
        # 标准差上下限：保留探索，但避免高熵继续训练把步态扰乱。
        from agent_ppo.conf.conf import Config

        min_std_cfg = getattr(Config.CURRENT, "min_normalized_std", None)
        max_std_cfg = getattr(Config.CURRENT, "max_normalized_std", None)
        self.min_std = torch.tensor(min_std_cfg, device=device) if min_std_cfg is not None else None
        self.max_std = torch.tensor(max_std_cfg, device=device) if max_std_cfg is not None else None
        self.action_anchor_ema = float(getattr(Config.CURRENT, "action_anchor_ema", 0.0))
        self.action_anchor_ema_max = float(
            getattr(Config.CURRENT, "action_anchor_ema_max", self.action_anchor_ema)
        )
        self.soft_reference_kl = float(getattr(Config.CURRENT, "soft_reference_kl", 0.0))
        self.reference_kl_anchor_gain = float(
            getattr(Config.CURRENT, "reference_kl_anchor_gain", 0.0)
        )
        self.reference_kl_coef = float(getattr(Config.CURRENT, "reference_kl_coef", 0.0))
        self.hard_reference_kl = float(getattr(Config.CURRENT, "hard_reference_kl", 0.0))
        self.hard_reference_recovery_alpha = float(
            getattr(Config.CURRENT, "hard_reference_recovery_alpha", 0.0)
        )
        self.hard_reference_target_ratio = float(
            getattr(Config.CURRENT, "hard_reference_target_ratio", 0.90)
        )
        self.hard_reference_recovery_alpha_max = float(
            getattr(Config.CURRENT, "hard_reference_recovery_alpha_max", 0.20)
        )
        self.hard_reference_recovery_steps = int(
            getattr(Config.CURRENT, "hard_reference_recovery_steps", 4)
        )
        self.target_update_kl = float(getattr(Config.CURRENT, "target_update_kl", 0.0))

        # Training state
        # 训练状态
        self.train_step = 0
        self.last_report_monitor_time = 0

        # Storage (to be initialized)
        # 存储（待初始化）
        self.storage = None
        self.reference_actor_critic = None
        self.action_anchor_coef = 0.0
        self.last_reference_anchor_alpha = 0.0

    def set_reference_policy(self, reference_model: nn.Module, action_anchor_coef: float = 0.0):
        """Freeze the preloaded policy and use it as a cumulative-drift anchor."""
        self.reference_actor_critic = reference_model
        self.action_anchor_coef = float(action_anchor_coef)
        if self.reference_actor_critic is not None:
            self.reference_actor_critic.eval()
            for param in self.reference_actor_critic.parameters():
                param.requires_grad_(False)

    def init_storage(
        self,
        num_envs: int,
        num_transitions_per_env: int,
        actor_obs_shape: tuple,
        critic_obs_shape: tuple,
        action_shape: tuple,
        device: torch.device = None,
    ):
        """
        Initialize rollout storage buffer
        初始化rollout存储缓冲区

        Args:
            num_envs: Number of parallel environments
            num_envs: 并行环境数量
            num_transitions_per_env: Steps per rollout
            num_transitions_per_env: 每次rollout的步数
            actor_obs_shape: Shape of actor observations
            actor_obs_shape: Actor观测形状
            critic_obs_shape: Shape of critic observations
            critic_obs_shape: Critic观测形状
            action_shape: Shape of actions
            action_shape: 动作形状
            device: Device for storage tensors
            device: 存储张量的设备
        """
        device = device or self.device
        self.storage = RolloutStorage(
            num_envs=num_envs,
            num_transitions_per_env=num_transitions_per_env,
            obs_shape=actor_obs_shape,
            privileged_obs_shape=critic_obs_shape,
            actions_shape=action_shape,
            device=device,
        )

    def act(self, obs: torch.Tensor, critic_obs: torch.Tensor = None) -> tuple:
        """
        Generate actions and compute values
        生成动作并计算值函数

        Args:
            obs: [B, num_obs] flat observation tensor (for actor)
            obs: [B, num_obs] Actor观测张量
            critic_obs: [B, num_critic_obs] critic observation tensor
            critic_obs: [B, num_critic_obs] Critic观测张量

        Returns:
            tuple: (actions, values, log_probs, action_mean, action_std)
            返回值：(动作, 值函数, 对数概率, 动作均值, 动作标准差)
        """
        if critic_obs is None:
            critic_obs = obs

        with torch.no_grad():
            # Sample actions using actor
            # 使用 actor 采样动作
            actions = self.actor_critic.act(obs)

            # Compute values using critic (with privileged observations)
            # 使用 critic 计算价值（使用特权观测）
            values = self.actor_critic.evaluate(critic_obs)

            # Get log probabilities and distribution parameters
            # 获取对数概率和分布参数
            log_probs = self.actor_critic.get_actions_log_prob(actions)
            action_mean = self.actor_critic.action_mean.detach()
            action_std = self.actor_critic.action_std.detach()

        return actions, values, log_probs, action_mean, action_std

    def compute_returns(self, last_obs: torch.Tensor):
        """
        Compute returns and advantages using GAE
        使用GAE方法计算回报和优势函数

        Args:
            last_obs: Observations from the last step (for bootstrap value)
            last_obs: 最后一步的观测（用于引导值计算）
        """
        with torch.no_grad():
            last_values = self.actor_critic.evaluate(last_obs)

        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def learn(self) -> tuple:
        """
        Train the policy using PPO algorithm
        使用PPO算法训练策略

        Returns:
            tuple: (mean_surrogate_loss, mean_value_loss, mean_entropy_loss)
            返回值：(平均替代损失, 平均价值损失, 平均熵损失)
        """
        # Initialize loss accumulators
        # 初始化损失累加器
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy_loss = 0
        mean_action_anchor_loss = 0
        mean_update_kl = 0
        reference_kl_observed_sum = 0.0
        reference_kl_observed_count = 0
        reference_kl_max = 0.0
        reference_kl_skipped_batches = 0
        reference_kl_projected_batches = 0
        reference_kl_projection_steps = 0
        update_kl_guarded_batches = 0
        critic_only_batches = 0
        num_updates = 0
        num_actor_updates = 0

        # Get mini-batch generator
        # 获取mini-batch生成器
        is_recurrent_model = getattr(self.actor_critic, "is_recurrent", False)
        if is_recurrent_model:
            if getattr(self.storage, "saved_hidden_states_a", None) is None:
                raise RuntimeError("Recurrent PPO requires hidden states in rollout storage.")
            generator = self.storage.recurrent_mini_batch_generator(
                self.num_mini_batches,
                self.num_learning_epochs,
            )
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # Training loop over mini-batches
        # mini-batch训练循环
        for sample_idx, sample in enumerate(generator):
            # Unpack sample data
            # 解包样本数据
            (
                obs_batch,
                critic_obs_batch,
                actions_batch,
                target_values_batch,
                advantages_batch,
                returns_batch,
                old_actions_log_prob_batch,
                old_mu_batch,
                old_sigma_batch,
                # Not used, placeholder
                # 未使用，占位符
                hid_states_batch,
                masks_batch,
            ) = sample

            # Forward pass through actor-critic
            # 前向传播计算actor-critic
            recurrent_batch = obs_batch.dim() == 3
            if recurrent_batch:
                self.actor_critic.update_distribution(obs_batch, hidden_states=hid_states_batch, masks=masks_batch)
            else:
                self.actor_critic.update_distribution(obs_batch)

            # Get action log probabilities
            # 获取动作对数概率
            actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)

            # Get entropy
            # 获取熵
            entropy_batch = self.actor_critic.entropy

            # Get value estimates
            # 获取价值估计
            if recurrent_batch:
                value_batch = self.actor_critic.evaluate(
                    critic_obs_batch.reshape(-1, critic_obs_batch.shape[-1])
                ).view(critic_obs_batch.shape[0], critic_obs_batch.shape[1], 1)
            else:
                value_batch = self.actor_critic.evaluate(critic_obs_batch)

            # Get distribution parameters
            # 获取分布参数
            mu_batch = self.actor_critic.action_mean
            sigma_batch = self.actor_critic.action_std

            reference_kl = self._compute_reference_kl(obs_batch, mu_batch, sigma_batch)
            initial_reference_kl = reference_kl
            projection_steps = 0
            if (
                self.hard_reference_kl > 0.0
                and torch.isfinite(reference_kl)
                and reference_kl > self.hard_reference_kl
            ):
                reference_kl, projection_steps = self._project_actor_inside_reference_boundary(
                    obs_batch,
                    hid_states_batch if recurrent_batch else None,
                    masks_batch if recurrent_batch else None,
                )
                reference_kl_projected_batches += 1
                reference_kl_projection_steps += projection_steps

                # Projection changes the actor distribution. Re-read every
                # dependent tensor instead of optimizing stale pre-projection
                # log probabilities and moments.
                actions_log_prob_batch = self.actor_critic.get_actions_log_prob(actions_batch)
                entropy_batch = self.actor_critic.entropy
                mu_batch = self.actor_critic.action_mean
                sigma_batch = self.actor_critic.action_std

            if torch.isfinite(initial_reference_kl):
                reference_kl_max = max(
                    reference_kl_max,
                    float(initial_reference_kl.detach().item()),
                )
            if torch.isfinite(reference_kl):
                reference_kl_value = float(reference_kl.detach().item())
                reference_kl_observed_sum += reference_kl_value
                reference_kl_observed_count += 1
                reference_kl_max = max(reference_kl_max, reference_kl_value)

            update_kl = self._gaussian_kl(
                old_mu_batch.detach(), old_sigma_batch.detach(), mu_batch, sigma_batch
            ).mean()
            actor_guarded = False
            if self.target_update_kl > 0.0 and update_kl > 1.5 * self.target_update_kl:
                # A reference projection can intentionally move the actor away
                # from the rollout policy. Train the critic on this batch and
                # let the next rollout establish a fresh on-policy baseline.
                actor_guarded = True
                update_kl_guarded_batches += 1

            if (
                self.hard_reference_kl > 0.0
                and (not torch.isfinite(reference_kl) or reference_kl > self.hard_reference_kl)
            ):
                actor_guarded = True
                reference_kl_skipped_batches += 1

            # Adaptive learning rate
            # 自适应学习率
            if not actor_guarded:
                self._update_learning_rate(mu_batch, sigma_batch, old_mu_batch, old_sigma_batch)

            # Compute losses after any actor projection.
            surrogate_loss = self._compute_surrogate_loss(
                actions_log_prob_batch, old_actions_log_prob_batch, advantages_batch
            )
            value_loss = self._compute_value_loss(value_batch, returns_batch, target_values_batch)
            action_anchor_loss = self._compute_action_anchor_loss(obs_batch, mu_batch)

            # Combine losses
            # 组合损失
            if actor_guarded:
                loss = self.value_loss_coef * value_loss
                critic_only_batches += 1
            else:
                loss = (
                    surrogate_loss
                    + self.value_loss_coef * value_loss
                    - self.entropy_coef * entropy_batch.mean()
                    + self.action_anchor_coef * action_anchor_loss
                    + self.reference_kl_coef * reference_kl
                )

            # NaN/Inf guard: skip this mini-batch update entirely if loss is invalid
            # NaN/Inf 防护：如果 loss 非法则跳过此 mini-batch 更新，避免坏梯度写入参数
            if not torch.isfinite(loss):
                if self.logger:
                    self.logger.warning(
                        f"[PPO] NaN/Inf loss detected at step {self.train_step}, "
                        f"mini-batch {sample_idx}. Skipping this update. "
                        f"surrogate={surrogate_loss.item()}, value={value_loss.item()}"
                    )
                continue

            # Gradient update
            # 梯度更新
            self.optimizer.zero_grad()
            loss.backward()

            # Extra guard: if any gradient is NaN after backward, skip step
            # 额外防护：backward 后如果梯度含 NaN，跳过 optimizer.step
            grad_finite = True
            for p in self.actor_critic.parameters():
                if p.grad is not None and not torch.isfinite(p.grad).all():
                    grad_finite = False
                    break

            if not grad_finite:
                if self.logger:
                    self.logger.warning(
                        f"[PPO] NaN/Inf gradient detected at step {self.train_step}, "
                        f"mini-batch {sample_idx}. Zeroing grads and skipping optimizer.step()."
                    )
                self.optimizer.zero_grad()
                continue

            nn.utils.clip_grad_norm_(self.actor_critic.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if not actor_guarded:
                self._blend_actor_towards_reference(reference_kl)

            # Clamp action std: replace NaN/Inf, then enforce configured bounds.
            # 清洗并夹住 std：替换 NaN/Inf，然后限制到配置的上下限。
            if hasattr(self.actor_critic, "std") and self.min_std is not None:
                min_std_t = self.min_std
                max_std_t = self.max_std
                if min_std_t.shape != self.actor_critic.std.data.shape:
                    min_std_t = torch.zeros_like(self.actor_critic.std.data)
                if max_std_t is None or max_std_t.shape != self.actor_critic.std.data.shape:
                    max_std_t = torch.full_like(self.actor_critic.std.data, 1.0e6)
                safe_std = torch.nan_to_num(
                    self.actor_critic.std.data,
                    nan=1.0,
                    posinf=float(torch.max(max_std_t).item()),
                    neginf=0.0,
                )
                self.actor_critic.std.data.copy_(torch.clamp(safe_std, min=min_std_t, max=max_std_t))

            # Accumulate losses (use 0.0 for any remaining NaN as safety net)
            # 累加损失（对残留 NaN 兜底为 0.0）
            sl = surrogate_loss.item()
            vl = value_loss.item()
            el = entropy_batch.mean().item()
            al = action_anchor_loss.item()
            if not actor_guarded:
                mean_surrogate_loss += sl if not (sl != sl) else 0.0
                mean_entropy_loss += el if not (el != el) else 0.0
                mean_action_anchor_loss += al if not (al != al) else 0.0
                mean_update_kl += update_kl.item() if torch.isfinite(update_kl) else 0.0
                num_actor_updates += 1
            mean_value_loss += vl if not (vl != vl) else 0.0
            num_updates += 1

        if reference_kl_skipped_batches and self.logger:
            self.logger.warning(
                "[PPO] reference KL hard guard recovered and skipped "
                f"{reference_kl_skipped_batches} mini-batch(es): "
                f"max_kl={reference_kl_max:.6f}, hard={self.hard_reference_kl:.6f}, "
                f"projected_batches={reference_kl_projected_batches}, "
                f"projection_steps={reference_kl_projection_steps}"
            )

        # Average losses
        # 平均损失
        num_updates = max(1, num_updates)
        actor_updates = max(1, num_actor_updates)
        mean_value_loss /= num_updates
        mean_surrogate_loss /= actor_updates
        mean_entropy_loss /= actor_updates
        mean_action_anchor_loss /= actor_updates
        mean_update_kl /= actor_updates
        mean_reference_kl = reference_kl_observed_sum / max(
            1, reference_kl_observed_count
        )

        # Report metrics
        # 上报指标
        self._report_training_metrics(
            mean_surrogate_loss,
            mean_value_loss,
            mean_entropy_loss,
            mean_action_anchor_loss,
            mean_reference_kl,
            mean_update_kl,
            reference_kl_max,
            reference_kl_skipped_batches,
            reference_kl_projected_batches,
            reference_kl_projection_steps,
            update_kl_guarded_batches,
            critic_only_batches,
        )

        self.train_step += 1
        return mean_surrogate_loss, mean_value_loss, mean_entropy_loss

    def _compute_action_anchor_loss(
        self,
        obs_batch: torch.Tensor,
        mu_batch: torch.Tensor,
    ) -> torch.Tensor:
        if self.reference_actor_critic is None or self.action_anchor_coef <= 0.0:
            return mu_batch.new_tensor(0.0)

        with torch.no_grad():
            ref_mu = self.reference_actor_critic.act_inference(obs_batch)
        return torch.mean(torch.square(mu_batch - ref_mu.detach()))

    @staticmethod
    def _gaussian_kl(old_mu, old_sigma, new_mu, new_sigma):
        """Per-sample diagonal Gaussian KL, averaged across action dimensions."""
        old_sigma = torch.clamp(old_sigma, min=1.0e-5)
        new_sigma = torch.clamp(new_sigma, min=1.0e-5)
        kl = (
            torch.log(new_sigma / old_sigma)
            + (torch.square(old_sigma) + torch.square(old_mu - new_mu))
            / (2.0 * torch.square(new_sigma))
            - 0.5
        )
        return kl.mean(dim=-1)

    def _compute_reference_kl(self, obs_batch, mu_batch, sigma_batch):
        if self.reference_actor_critic is None or self.reference_kl_coef <= 0.0:
            return mu_batch.new_tensor(0.0)
        with torch.no_grad():
            ref_mu = self.reference_actor_critic.act_inference(obs_batch)
            ref_sigma = getattr(self.reference_actor_critic, "std", None)
            if ref_sigma is None:
                return mu_batch.new_tensor(0.0)
            while ref_sigma.dim() < ref_mu.dim():
                ref_sigma = ref_sigma.unsqueeze(0)
            ref_sigma = ref_sigma.expand_as(ref_mu)
        return self._gaussian_kl(ref_mu.detach(), ref_sigma.detach(), mu_batch, sigma_batch).mean()

    @staticmethod
    def _is_actor_parameter_name(name: str) -> bool:
        return (
            name.startswith("actor.")
            or name.startswith("actor_encoder.")
            or name in ("std", "log_std")
        )

    def _clear_actor_optimizer_state(self):
        """Drop stale Adam moments after an explicit actor projection."""
        for name, param in self.actor_critic.named_parameters():
            if not self._is_actor_parameter_name(name):
                continue
            state = self.optimizer.state.get(param)
            if state:
                state.clear()

    def _refresh_actor_distribution(self, obs_batch, hidden_states=None, masks=None):
        if obs_batch.dim() == 3:
            self.actor_critic.update_distribution(
                obs_batch,
                hidden_states=hidden_states,
                masks=masks,
            )
        else:
            self.actor_critic.update_distribution(obs_batch)
        return self.actor_critic.action_mean, self.actor_critic.action_std

    def _project_actor_inside_reference_boundary(
        self,
        obs_batch,
        hidden_states=None,
        masks=None,
    ):
        """Project cumulative policy drift into a buffered safe KL region.

        A fixed tiny EMA can require hundreds of all-skipped PPO updates to
        return from just outside the hard boundary. The Gaussian mean part of
        KL is locally quadratic, so ``1 - sqrt(target/current)`` gives a useful
        first interpolation estimate. We still recompute KL after every step
        because the policy network and learned standard deviation are nonlinear.
        """
        mu_batch = self.actor_critic.action_mean
        sigma_batch = self.actor_critic.action_std
        reference_kl = self._compute_reference_kl(obs_batch, mu_batch, sigma_batch)
        if (
            self.reference_actor_critic is None
            or self.hard_reference_kl <= 0.0
            or not torch.isfinite(reference_kl)
        ):
            return reference_kl, 0

        target_ratio = min(max(self.hard_reference_target_ratio, 0.10), 0.99)
        target_kl = self.hard_reference_kl * target_ratio
        minimum_alpha = max(self.hard_reference_recovery_alpha, 0.0)
        maximum_alpha = min(
            max(self.hard_reference_recovery_alpha_max, minimum_alpha),
            1.0,
        )
        max_steps = max(self.hard_reference_recovery_steps, 1)
        projection_steps = 0

        for _ in range(max_steps):
            current_kl = float(reference_kl.detach().item())
            if current_kl <= target_kl:
                break
            estimated_alpha = 1.0 - math.sqrt(
                max(target_kl, 1.0e-12) / max(current_kl, 1.0e-12)
            )
            alpha = min(max(estimated_alpha, minimum_alpha), maximum_alpha)
            self._blend_actor_towards_reference(reference_kl, minimum_alpha=alpha)
            projection_steps += 1
            mu_batch, sigma_batch = self._refresh_actor_distribution(
                obs_batch,
                hidden_states,
                masks,
            )
            reference_kl = self._compute_reference_kl(
                obs_batch,
                mu_batch,
                sigma_batch,
            )
            if not torch.isfinite(reference_kl):
                break

        if projection_steps:
            self._clear_actor_optimizer_state()
        return reference_kl, projection_steps

    def _blend_actor_towards_reference(self, reference_kl=None, minimum_alpha: float = 0.0):
        if self.reference_actor_critic is None or max(
            self.action_anchor_ema, float(minimum_alpha)
        ) <= 0.0:
            self.last_reference_anchor_alpha = 0.0
            return

        alpha = min(max(self.action_anchor_ema, 0.0), 1.0)
        # A fixed EMA is sufficient near the reference policy, but it allows a
        # small systematic update to accumulate indefinitely.  Once policy KL
        # crosses the soft threshold, smoothly strengthen the pullback before
        # the hard guard has to discard whole mini-batches.
        if reference_kl is not None and self.soft_reference_kl > 0.0:
            kl_value = float(reference_kl.detach().item())
            hard = max(self.hard_reference_kl, self.soft_reference_kl + 1.0e-8)
            drift_ratio = min(
                max((kl_value - self.soft_reference_kl) / (hard - self.soft_reference_kl), 0.0),
                1.0,
            )
            max_alpha = max(self.action_anchor_ema_max, self.action_anchor_ema)
            interpolation = min(
                max(self.reference_kl_anchor_gain * drift_ratio, 0.0),
                1.0,
            )
            alpha += (max_alpha - alpha) * interpolation
        alpha = min(max(alpha, float(minimum_alpha)), 1.0)
        self.last_reference_anchor_alpha = alpha

        ref_state = self.reference_actor_critic.state_dict()
        with torch.no_grad():
            for name, param in self.actor_critic.named_parameters():
                if name not in ref_state:
                    continue
                if not self._is_actor_parameter_name(name):
                    continue
                param.data.mul_(1.0 - alpha).add_(
                    ref_state[name].to(param.device), alpha=alpha
                )

    def _update_learning_rate(
        self,
        mu_batch: torch.Tensor,
        sigma_batch: torch.Tensor,
        old_mu_batch: torch.Tensor,
        old_sigma_batch: torch.Tensor,
    ):
        """
        Adaptively update learning rate based on KL divergence
        基于KL散度自适应更新学习率
        """
        if self.desired_kl is None or self.schedule != "adaptive":
            return

        with torch.inference_mode():
            kl = torch.sum(
                torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                / (2.0 * torch.square(sigma_batch))
                - 0.5,
                axis=-1,
            )
            kl_mean = torch.mean(kl)

            if kl_mean > self.desired_kl * 2.0:
                self.learning_rate = max(1e-5, self.learning_rate / 1.5)
            elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                self.learning_rate = min(1e-2, self.learning_rate * 1.5)

            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.learning_rate

    def _compute_surrogate_loss(
        self,
        actions_log_prob_batch: torch.Tensor,
        old_actions_log_prob_batch: torch.Tensor,
        advantages_batch: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute PPO surrogate loss with clipping
        计算带裁剪的PPO替代损失
        """
        ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
        surrogate = -torch.squeeze(advantages_batch) * ratio
        surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
            ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
        )
        return torch.max(surrogate, surrogate_clipped).mean()

    def _compute_value_loss(
        self,
        value_batch: torch.Tensor,
        returns_batch: torch.Tensor,
        target_values_batch: torch.Tensor,
    ) -> torch.Tensor:
        """Compute value function loss with optional clipping and normalization.

        计算价值函数损失（可选裁剪和归一化）。
        """
        if self.use_clipped_value_loss:
            value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                -self.clip_param, self.clip_param
            )
            value_losses = (value_batch - returns_batch).pow(2)
            value_losses_clipped = (value_clipped - returns_batch).pow(2)
            raw_loss = torch.max(value_losses, value_losses_clipped).mean()
        else:
            raw_loss = (returns_batch - value_batch).pow(2).mean()

        if self.normalize_value_loss:
            # Normalize by returns variance to keep value_loss scale-invariant
            # 按回报方差归一化，保持 value_loss 尺度不变
            returns_var = returns_batch.detach().var() + 1e-8
            return raw_loss / returns_var

        return raw_loss

    def _report_training_metrics(
        self,
        mean_surrogate_loss: float,
        mean_value_loss: float,
        mean_entropy_loss: float,
        mean_action_anchor_loss: float = 0.0,
        mean_reference_kl: float = 0.0,
        mean_update_kl: float = 0.0,
        reference_kl_max: float = 0.0,
        reference_kl_skipped_batches: int = 0,
        reference_kl_projected_batches: int = 0,
        reference_kl_projection_steps: int = 0,
        update_kl_guarded_batches: int = 0,
        critic_only_batches: int = 0,
    ):
        """
        Report training metrics to monitor
        向监控系统上报训练指标
        """
        now = time.time()
        if now - self.last_report_monitor_time >= 60:
            monitor_data = {
                "policy_loss": mean_surrogate_loss,
                "value_loss": mean_value_loss,
                "entropy_loss": mean_entropy_loss,
                "action_anchor_loss": mean_action_anchor_loss,
                "reference_policy_kl": mean_reference_kl,
                "reference_policy_kl_max": reference_kl_max,
                "reference_policy_kl_skipped_batches": reference_kl_skipped_batches,
                "reference_policy_kl_projected_batches": reference_kl_projected_batches,
                "reference_policy_kl_projection_steps": reference_kl_projection_steps,
                "ppo_update_kl_guarded_batches": update_kl_guarded_batches,
                "ppo_critic_only_batches": critic_only_batches,
                "ppo_update_kl": mean_update_kl,
                "reference_anchor_alpha": self.last_reference_anchor_alpha,
                "total_loss": (
                    mean_surrogate_loss
                    + mean_value_loss
                    + mean_entropy_loss
                    + self.action_anchor_coef * mean_action_anchor_loss
                    + self.reference_kl_coef * mean_reference_kl
                ),
                "learning_rate": self.learning_rate,
            }
            if self.monitor:
                self.monitor.put_data({os.getpid(): monitor_data})

            self.last_report_monitor_time = now
