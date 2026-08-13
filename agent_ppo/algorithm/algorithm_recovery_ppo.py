"""Recurrent PPO for the raw 16-D robust-recovery policy coordinates."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from agent_ppo.feature.definition import RolloutStorage


class AlgorithmRecoveryPPO:
    """PPO update over fixed `[T, B]` recurrent environment streams.

    The stochastic action in this class is always the raw 16-D Gaussian sample.
    Bounded/faulted 12-D actions belong exclusively to workflow execution.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device | None = None,
        logger: Any = None,
        monitor: Any = None,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.01,
        learning_rate: float = 3e-4,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        normalize_value_loss: bool = True,
        num_mini_batches: int = 4,
        num_learning_epochs: int = 5,
        desired_kl: float | None = 0.01,
        schedule: str = "adaptive",
        min_std: float = 0.05,
        max_std: float = 2.0,
        **_: Any,
    ):
        self.device = device or torch.device("cpu")
        self.actor_critic = model
        self.optimizer = optimizer
        self.logger = logger
        self.monitor = monitor
        self.clip_param = float(clip_param)
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.value_loss_coef = float(value_loss_coef)
        self.entropy_coef = float(entropy_coef)
        self.learning_rate = float(learning_rate)
        self.max_grad_norm = float(max_grad_norm)
        self.use_clipped_value_loss = bool(use_clipped_value_loss)
        self.normalize_value_loss = bool(normalize_value_loss)
        self.num_mini_batches = int(num_mini_batches)
        self.num_learning_epochs = int(num_learning_epochs)
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.min_std = float(min_std)
        self.max_std = float(max_std)
        self.storage: RolloutStorage | None = None
        self.train_step = 0
        self.last_metrics: dict[str, float] = {}

    def init_storage(
        self,
        num_envs: int,
        num_transitions_per_env: int,
        actor_obs_shape: tuple,
        critic_obs_shape: tuple,
        policy_action_shape: tuple,
        device: torch.device | None = None,
    ) -> None:
        if tuple(policy_action_shape) != (16,):
            raise ValueError(
                f"Recovery PPO storage must contain raw 16-D actions, got {policy_action_shape}"
            )
        self.storage = RolloutStorage(
            num_envs=num_envs,
            num_transitions_per_env=num_transitions_per_env,
            obs_shape=actor_obs_shape,
            privileged_obs_shape=critic_obs_shape,
            actions_shape=policy_action_shape,
            device=device or self.device,
        )

    @staticmethod
    def clipped_surrogate_loss(
        new_log_prob: torch.Tensor,
        old_log_prob: torch.Tensor,
        advantages: torch.Tensor,
        clip_param: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if new_log_prob.shape != old_log_prob.shape or new_log_prob.shape != advantages.shape:
            raise ValueError(
                "new/old log probability and advantages must share explicit [T,B,1] shape"
            )
        ratio = torch.exp(new_log_prob - old_log_prob)
        unclipped = -advantages * ratio
        clipped = -advantages * torch.clamp(
            ratio, 1.0 - float(clip_param), 1.0 + float(clip_param)
        )
        return ratio, torch.maximum(unclipped, clipped).mean()

    def _value_loss(
        self,
        values: torch.Tensor,
        returns: torch.Tensor,
        old_values: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_clipped_value_loss:
            clipped_values = old_values + torch.clamp(
                values - old_values, -self.clip_param, self.clip_param
            )
            squared = torch.maximum(
                (values - returns).square(), (clipped_values - returns).square()
            )
        else:
            squared = (values - returns).square()
        loss = squared.mean()
        if self.normalize_value_loss:
            loss = loss / (returns.var(unbiased=False) + 1.0e-8)
        return loss

    def _adapt_learning_rate(
        self,
        mean: torch.Tensor,
        std: torch.Tensor,
        old_mean: torch.Tensor,
        old_std: torch.Tensor,
    ) -> float:
        safe_std = torch.clamp(std, min=self.min_std)
        safe_old_std = torch.clamp(old_std, min=self.min_std)
        with torch.no_grad():
            kl = torch.sum(
                torch.log(safe_std / safe_old_std)
                + (safe_old_std.square() + (old_mean - mean).square())
                / (2.0 * safe_std.square())
                - 0.5,
                dim=-1,
            ).mean()
        kl_value = float(kl.item())
        if self.desired_kl is not None and self.schedule == "adaptive":
            if kl_value > 2.0 * self.desired_kl:
                self.learning_rate = max(1.0e-5, self.learning_rate / 1.5)
            elif 0.0 < kl_value < 0.5 * self.desired_kl:
                self.learning_rate = min(1.0e-2, self.learning_rate * 1.5)
            for group in self.optimizer.param_groups:
                group["lr"] = self.learning_rate
        return kl_value

    def _clamp_distribution_std(self) -> None:
        # RecoveryActorCritic uses log_std; retain compatibility with policies
        # that expose an already-positive std parameter.
        if hasattr(self.actor_critic, "log_std"):
            parameter = self.actor_critic.log_std
            with torch.no_grad():
                parameter.clamp_(
                    min=torch.log(torch.tensor(self.min_std, device=parameter.device)),
                    max=torch.log(torch.tensor(self.max_std, device=parameter.device)),
                )
        elif hasattr(self.actor_critic, "std"):
            with torch.no_grad():
                self.actor_critic.std.clamp_(min=self.min_std, max=self.max_std)

    def learn(self) -> tuple[float, float, float]:
        if self.storage is None:
            raise RuntimeError("Recovery PPO storage has not been initialized")

        totals = {"surrogate": 0.0, "value": 0.0, "entropy": 0.0, "ratio": 0.0, "kl": 0.0}
        updates = 0
        generator = self.storage.recurrent_mini_batch_generator(
            self.num_mini_batches, self.num_learning_epochs
        )

        for batch in generator:
            outputs = self.actor_critic.evaluate_actions_sequence(
                batch["observations"],
                batch["critic_observations"],
                batch["actions"],
                batch["initial_hidden_state"],
                batch["episode_start"],
            )
            required = {"log_prob", "entropy", "values", "mean", "std"}
            missing = required.difference(outputs)
            if missing:
                raise KeyError(f"Recovery sequence evaluation missing outputs: {sorted(missing)}")

            ratio, surrogate_loss = self.clipped_surrogate_loss(
                outputs["log_prob"],
                batch["old_actions_log_prob"],
                batch["advantages"],
                self.clip_param,
            )
            value_loss = self._value_loss(
                outputs["values"], batch["returns"], batch["values"]
            )
            entropy = outputs["entropy"].mean()
            kl = self._adapt_learning_rate(
                outputs["mean"], outputs["std"], batch["old_mu"], batch["old_sigma"]
            )
            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy
            if not torch.isfinite(loss):
                if self.logger:
                    self.logger.warning("[RecoveryPPO] skipping non-finite loss")
                continue

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            trainable_parameters = [
                parameter
                for parameter in self.actor_critic.parameters()
                if parameter.requires_grad
            ]
            gradients_finite = all(
                parameter.grad is None or torch.isfinite(parameter.grad).all().item()
                for parameter in trainable_parameters
            )
            if not gradients_finite:
                self.optimizer.zero_grad(set_to_none=True)
                if self.logger:
                    self.logger.warning("[RecoveryPPO] skipping non-finite gradients")
                continue
            nn.utils.clip_grad_norm_(trainable_parameters, self.max_grad_norm)
            self.optimizer.step()
            self._clamp_distribution_std()

            totals["surrogate"] += float(surrogate_loss.detach().item())
            totals["value"] += float(value_loss.detach().item())
            totals["entropy"] += float(entropy.detach().item())
            totals["ratio"] += float(ratio.detach().mean().item())
            totals["kl"] += kl
            updates += 1

        if updates == 0:
            raise RuntimeError("Recovery PPO completed no finite optimizer updates")
        self.last_metrics = {
            "surrogate_loss": totals["surrogate"] / updates,
            "value_loss": totals["value"] / updates,
            "entropy": totals["entropy"] / updates,
            "ratio_mean": totals["ratio"] / updates,
            "kl_mean": totals["kl"] / updates,
            "updates": float(updates),
        }
        self.train_step += 1
        return (
            self.last_metrics["surrogate_loss"],
            self.last_metrics["value_loss"],
            self.last_metrics["entropy"],
        )

