"""Collection loop for recurrent robust-recovery PPO.

This module is separate from legacy flat PPO so the 16-D policy sample and
12-D environment action cannot be confused by a shared `num_actions` alias.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import torch

from agent_ppo.conf.conf import Config
from agent_ppo.feature.definition import RolloutStorage
from agent_ppo.recovery.curriculum import RecoveryCurriculum
from agent_ppo.recovery.env_adapter import RecoveryEnvAdapter
from agent_ppo.recovery.faults import (
    ActionFaultConfig,
    ActionFaultInjector,
    ObservationFaultConfig,
    ObservationFaultInjector,
)
from agent_ppo.recovery.stair_events import RecoveryEventTracker, StairTrapScheduler


@dataclass(frozen=True)
class RecoveryRolloutResult:
    observation: torch.Tensor
    critic_observation: torch.Tensor
    executed_action: torch.Tensor
    issued_action: torch.Tensor
    reward_mean: float
    reward_std: float
    completed_episodes: int
    timeout_completions: int
    completion_rate: float | None
    clean_completed_episodes: int = 0
    clean_timeout_completions: int = 0
    recovery_events: int = 0
    recovery_successes: int = 0
    recovery_failures: int = 0


@dataclass
class CurriculumMetricWindow:
    """Require a meaningful episode sample before changing fault severity."""

    min_episodes: int = 256
    min_recovery_events: int = 64
    completed: int = 0
    timeouts: int = 0
    clean_completed: int = 0
    clean_timeouts: int = 0
    recovery_events: int = 0
    recovery_successes: int = 0

    def __post_init__(self):
        if self.min_episodes <= 0:
            raise ValueError("min_episodes must be positive")
        if self.min_recovery_events <= 0:
            raise ValueError("min_recovery_events must be positive")

    def add(
        self,
        *,
        completed: int,
        timeouts: int,
        clean_completed: int = 0,
        clean_timeouts: int = 0,
        recovery_events: int = 0,
        recovery_successes: int = 0,
    ) -> None:
        if completed < 0 or timeouts < 0 or timeouts > completed:
            raise ValueError("invalid curriculum episode counts")
        if clean_completed < 0 or clean_timeouts < 0 or clean_timeouts > clean_completed:
            raise ValueError("invalid clean episode counts")
        if recovery_events < 0 or not 0 <= recovery_successes <= recovery_events:
            raise ValueError("invalid recovery event counts")
        self.completed += int(completed)
        self.timeouts += int(timeouts)
        self.clean_completed += int(clean_completed)
        self.clean_timeouts += int(clean_timeouts)
        self.recovery_events += int(recovery_events)
        self.recovery_successes += int(recovery_successes)

    def completion_rate(self) -> float | None:
        if self.completed < self.min_episodes:
            return None
        return self.timeouts / self.completed

    def clean_completion_rate(self) -> float | None:
        if self.clean_completed < self.min_episodes:
            return None
        return self.clean_timeouts / self.clean_completed

    def recovery_success_rate(self) -> float | None:
        if self.recovery_events < self.min_recovery_events:
            return None
        return self.recovery_successes / self.recovery_events

    def reset(self) -> None:
        self.completed = 0
        self.timeouts = 0
        self.clean_completed = 0
        self.clean_timeouts = 0
        self.recovery_events = 0
        self.recovery_successes = 0


def _learn_recovery_stage(agent, curriculum: RecoveryCurriculum):
    """R0 is a causal clean-policy anchor, not a PPO training stage."""
    if curriculum.stage.name == "R0":
        return {"anchor_only": True}
    return agent.learn()


def _sample_fault_family_masks(stage, num_envs, *, device, generator):
    """Sample coarse action/observation fault families per episode."""
    device = torch.device(device)
    if num_envs <= 0:
        raise ValueError("num_envs must be positive")
    inactive = torch.zeros(num_envs, dtype=torch.bool, device=device)
    if stage.activation_probability <= 0.0 or stage.max_active_families <= 0:
        return inactive.clone(), inactive.clone()
    active = torch.rand(num_envs, generator=generator, device=device) < float(
        stage.activation_probability
    )
    choose_action = torch.rand(
        num_envs, generator=generator, device=device
    ) < 0.5
    action = active & choose_action
    observation = active & ~choose_action
    if stage.max_active_families >= 2:
        choose_both = (
            torch.rand(num_envs, generator=generator, device=device) < 0.5
        ) & active
        action |= choose_both
        observation |= choose_both
    return action, observation


def _set_fault_activation(action_fault, observation_fault, stage, generator, env_ids=None):
    num_envs = action_fault.num_envs
    if env_ids is None:
        ids = torch.arange(num_envs, device=action_fault.device)
    else:
        ids = env_ids.to(device=action_fault.device, dtype=torch.long).reshape(-1)
    action_subset, observation_subset = _sample_fault_family_masks(
        stage, ids.numel(), device=action_fault.device, generator=generator
    )
    action_enabled = action_fault._enabled.clone()
    observation_enabled = observation_fault._enabled.clone()
    action_enabled[ids] = action_subset
    observation_enabled[ids] = observation_subset
    action_fault.set_enabled_mask(action_enabled)
    observation_fault.set_enabled_mask(observation_enabled)
    return action_subset, observation_subset


def recovery_intervention_penalty(prediction):
    """Per-environment cost preventing permanent attenuation/intervention exploits."""
    action = prediction.execution.action
    residual_cost = action.residual.abs().mean(dim=-1)
    gate_cost = action.gate.reshape(action.gate.shape[0], -1).mean(dim=-1)
    attenuation_cost = (1.0 - action.command_scale).abs().mean(dim=-1)
    return 0.02 * residual_cost + 0.01 * gate_cost + 0.02 * attenuation_cost


def _critic_fault_state(critic_observation, action_fault, observation_fault):
    num_envs = critic_observation.shape[0]
    action_state = (
        action_fault.privileged_state()
        if action_fault is not None
        else critic_observation.new_zeros(num_envs, ActionFaultInjector.privileged_state_dim)
    )
    observation_state = (
        observation_fault.privileged_state()
        if observation_fault is not None
        else critic_observation.new_zeros(
            num_envs, ObservationFaultInjector.privileged_state_dim
        )
    )
    return torch.cat((critic_observation, action_state, observation_state), dim=-1)


def _parse_step(data, device):
    if data is None:
        raise RuntimeError("environment step returned None")
    _, observation, reward, terminated, truncated, extra = data
    infos, privileged_observation = extra
    observation = observation.to(device).clone()
    critic_observation = (
        privileged_observation.to(device).clone()
        if privileged_observation is not None
        else observation.clone()
    )
    terminated = terminated.to(device)
    truncated = truncated.to(device)
    return (
        observation,
        critic_observation,
        reward.to(device),
        torch.logical_or(terminated, truncated),
        terminated,
        truncated,
        infos,
    )


def _bootstrap_timeout_rewards(
    rewards,
    terminated,
    truncated,
    infos,
    agent,
    action_fault,
    observation_fault,
):
    """Add gamma*V(s_terminal) for time-limit truncations.

    Auto-reset observations are not terminal observations.  Recovery training
    therefore fails closed when the platform does not expose the privileged
    terminal critic observation needed for an unbiased bootstrap.
    """
    timeout = truncated.reshape(-1).bool() & ~terminated.reshape(-1).bool()
    if not timeout.any():
        return rewards
    if not isinstance(infos, dict):
        raise RuntimeError("timeout requires infos with a final critic observation")
    final_critic = None
    for key in ("final_critic_observation", "terminal_critic_observation"):
        candidate = infos.get(key)
        if candidate is not None:
            final_critic = candidate
            break
    if final_critic is None:
        raise RuntimeError(
            "timeout requires final critic observation; refusing auto-reset bootstrap"
        )
    final_critic = torch.as_tensor(
        final_critic, device=rewards.device, dtype=rewards.dtype
    )
    base_critic_dim = getattr(
        agent, "num_critic_obs", getattr(agent, "num_env_critic_obs", None)
    )
    if not isinstance(base_critic_dim, int):
        raise RuntimeError("agent has no integer base critic observation dimension")
    if final_critic.shape != (rewards.reshape(-1).shape[0], base_critic_dim):
        raise RuntimeError(
            "final critic observation has invalid shape: "
            f"expected {(rewards.reshape(-1).shape[0], base_critic_dim)}, "
            f"got {tuple(final_critic.shape)}"
        )
    augmented = _critic_fault_state(final_critic, action_fault, observation_fault)
    terminal_values = agent.algorithm.actor_critic.evaluate(augmented).reshape(-1)
    result = rewards.reshape(-1).clone()
    result[timeout] += agent.algorithm.gamma * terminal_values[timeout]
    return result.reshape_as(rewards)


def collect_recovery_rollout(
    env,
    agent,
    storage: RolloutStorage,
    observation: torch.Tensor,
    critic_observation: torch.Tensor,
    *,
    action_fault: ActionFaultInjector | None = None,
    observation_fault: ObservationFaultInjector | None = None,
    fault_stage=None,
    fault_generator: torch.Generator | None = None,
    trap_scheduler: StairTrapScheduler | None = None,
    recovery_event_tracker: RecoveryEventTracker | None = None,
    previous_issued_action: torch.Tensor | None = None,
    recovery_enabled: bool = True,
) -> RecoveryRolloutResult:
    """Collect one complete rollout with strict action/state boundaries."""
    if storage.step != 0:
        raise RuntimeError("recovery rollout storage must be empty before collection")
    device = torch.device(agent.device)
    observation = observation.to(device)
    critic_observation = critic_observation.to(device)
    if previous_issued_action is None:
        previous_issued_action = observation[..., 33:45].clone()
    else:
        previous_issued_action = previous_issued_action.to(device).clone()
        if previous_issued_action.shape != (agent.num_envs, 12):
            raise ValueError(
                f"previous_issued_action must have shape {(agent.num_envs, 12)}"
            )
    last_executed_action = previous_issued_action
    completed_episodes = 0
    timeout_completions = 0
    clean_completed_episodes = 0
    clean_timeout_completions = 0
    recovery_events = 0
    recovery_successes = 0
    recovery_failures = 0
    env_adapter = RecoveryEnvAdapter(env) if recovery_event_tracker is not None else None
    with torch.inference_mode():
        for _ in range(agent.num_steps_per_env):
            clean_actor = observation.clone()
            clean_critic = critic_observation.clone()
            if observation_fault is not None:
                fault_result = observation_fault.apply(clean_actor, clean_critic)
                actor_observation = fault_result.actor_obs
                clean_critic = fault_result.critic_obs
            else:
                actor_observation = clean_actor

            augmented_critic = _critic_fault_state(
                clean_critic, action_fault, observation_fault
            )
            prediction = agent.recovery_controller.predict(
                actor_observation[..., :45],
                actor_observation[..., 45:301],
                augmented_critic,
                previous_issued_action=previous_issued_action,
                deterministic=False,
                recovery_enabled=recovery_enabled,
            )
            policy_action12 = prediction.policy_action12
            trap_started = torch.zeros(
                agent.num_envs, dtype=torch.bool, device=device
            )
            if trap_scheduler is not None:
                if action_fault is None or fault_stage is None:
                    raise RuntimeError("trap scheduling requires action fault and stage")
                trap_started = trap_scheduler.step(
                    action_fault,
                    policy_action12,
                    hold_frames_range=fault_stage.hold_frames_range,
                )
            executed_action12 = (
                action_fault.apply(policy_action12)
                if action_fault is not None
                else policy_action12
            )
            bounds = agent.recovery_controller.action_bounds
            if bounds is not None:
                executed_action12 = torch.clamp(
                    executed_action12, min=float(bounds[0]), max=float(bounds[1])
                )
            if executed_action12.shape[-1] != 12:
                raise RuntimeError("environment boundary requires a 12-D executed action")
            data = env.step(executed_action12)
            (
                next_observation,
                next_critic,
                rewards,
                dones,
                terminated,
                truncated,
                infos,
            ) = _parse_step(data, device)
            rewards = _bootstrap_timeout_rewards(
                rewards,
                terminated,
                truncated,
                infos,
                agent,
                action_fault,
                observation_fault,
            )
            if recovery_enabled:
                rewards = rewards.reshape(-1) - recovery_intervention_penalty(prediction)
            if recovery_event_tracker is not None:
                assert env_adapter is not None
                trap_active = (
                    action_fault.hold_active_mask()
                    if action_fault is not None
                    else torch.zeros(agent.num_envs, dtype=torch.bool, device=device)
                )
                event_step = recovery_event_tracker.update(
                    trap_active=trap_active,
                    trap_started=trap_started,
                    command_vx=prediction.executed_command[:, 0],
                    measured_vx=env_adapter.base_forward_velocity(),
                    tilt=torch.linalg.vector_norm(next_observation[:, 3:5], dim=1),
                    dones=dones.reshape(-1),
                )
                rewards = rewards.reshape(-1) + event_step.reward
                recovery_events += event_step.started
                recovery_successes += event_step.recovered
                recovery_failures += event_step.failed
            completed_episodes += int(dones.sum().item())
            timeout_completions += int((truncated & ~terminated).sum().item())
            fault_enabled = torch.zeros(agent.num_envs, dtype=torch.bool, device=device)
            if action_fault is not None:
                fault_enabled |= action_fault._enabled
            if observation_fault is not None:
                fault_enabled |= observation_fault._enabled
            clean_done = dones.reshape(-1).bool() & ~fault_enabled
            clean_timeout = truncated.reshape(-1).bool() & ~terminated.reshape(-1).bool() & ~fault_enabled
            clean_completed_episodes += int(clean_done.sum().item())
            clean_timeout_completions += int(clean_timeout.sum().item())

            transition = RolloutStorage.Transition()
            transition.observations = prediction.prepared.recovery_features
            transition.critic_observations = augmented_critic
            transition.actions = prediction.policy_sample_u16
            transition.values = prediction.value
            transition.actions_log_prob = prediction.log_prob
            transition.action_mean = prediction.action_mean
            transition.action_sigma = prediction.action_std
            transition.rewards = rewards.clone()
            transition.dones = dones
            transition.actor_hidden_state = prediction.pre_action_hidden_state
            storage.add_transitions(transition)

            dones_flat = dones.reshape(-1).bool()
            done_ids = torch.nonzero(dones_flat, as_tuple=False).squeeze(-1)
            agent.recovery_controller.reset(dones_flat)
            previous_issued_action = policy_action12.clone()
            if done_ids.numel():
                reset_action = next_observation[done_ids, 33:45]
                previous_issued_action[done_ids] = reset_action
                if action_fault is not None:
                    action_fault.reset(done_ids, initial_action=reset_action)
                if observation_fault is not None:
                    observation_fault.reset(done_ids)
                if (
                    action_fault is not None
                    and observation_fault is not None
                    and fault_stage is not None
                    and fault_generator is not None
                ):
                    action_active, observation_active = _set_fault_activation(
                        action_fault,
                        observation_fault,
                        fault_stage,
                        fault_generator,
                        done_ids,
                    )
                    if trap_scheduler is not None:
                        trap_scheduler.reset(
                            done_ids,
                            enabled=action_active,
                            start_frames_range=fault_stage.trap_start_frames_range,
                        )
                    observation_ids = done_ids[observation_active]
                    if observation_ids.numel() and fault_stage.velocity_freeze_frames > 0:
                        observation_fault.start_velocity_freeze(
                            observation_ids,
                            frames=fault_stage.velocity_freeze_frames,
                            actor_obs=next_observation,
                        )
            observation = next_observation
            critic_observation = next_critic
            last_executed_action = executed_action12

        final_critic = _critic_fault_state(
            critic_observation, action_fault, observation_fault
        )
        final_values = agent.algorithm.actor_critic.evaluate(final_critic)
        storage.compute_returns(final_values, agent.algorithm.gamma, agent.algorithm.lam)

    return RecoveryRolloutResult(
        observation=observation,
        critic_observation=critic_observation,
        executed_action=last_executed_action,
        issued_action=previous_issued_action,
        reward_mean=float(storage.rewards.mean().item()),
        reward_std=float(storage.rewards.std().item()),
        completed_episodes=completed_episodes,
        timeout_completions=timeout_completions,
        completion_rate=(
            timeout_completions / completed_episodes
            if completed_episodes > 0
            else None
        ),
        clean_completed_episodes=clean_completed_episodes,
        clean_timeout_completions=clean_timeout_completions,
        recovery_events=recovery_events,
        recovery_successes=recovery_successes,
        recovery_failures=recovery_failures,
    )


def _injectors_for_stage(agent, curriculum: RecoveryCurriculum):
    stage = curriculum.stage
    action_config = ActionFaultConfig(
        delay_frames_range=stage.delay_frames_range,
        scale_range=(stage.action_scale_min, stage.action_scale_max),
        bias_range=(-stage.action_bias_abs, stage.action_bias_abs),
        lowpass_alpha_range=(0.85, 1.0) if stage.name != "R0" else (1.0, 1.0),
        release_frames=2 if stage.name != "R0" else 0,
    )
    observation_config = ObservationFaultConfig(
        gravity_rotation_radians=(-stage.gravity_rotation_radians, stage.gravity_rotation_radians),
        joint_position_bias_range=(-stage.joint_bias_abs, stage.joint_bias_abs),
        height_dropout_probability=stage.height_dropout_probability,
        depth_blackout_probability=0.0,
        depth_duplicate_probability=0.0,
    )
    return (
        ActionFaultInjector(
            agent.num_envs, 12, device=agent.device, seed=1701 + curriculum.current_index,
            config=action_config,
        ),
        ObservationFaultInjector(
            agent.num_envs, actor_obs_dim=301, device=agent.device,
            seed=2701 + curriculum.current_index, config=observation_config,
        ),
    )


def workflow(envs, agents, logger=None, monitor=None, *args, **kwargs):
    """Platform entry point for the opt-in robust locomotion stage."""
    del monitor, args, kwargs
    agent, env = agents[0], envs[0]
    usr_conf, _, _, _ = Config.load_conf(logger)
    reset_data = env.reset(usr_conf)
    if reset_data is None:
        raise RuntimeError("recovery environment reset failed")
    observation, critic_observation = reset_data
    if critic_observation is None:
        critic_observation = observation
    observation = observation.to(agent.device)
    critic_observation = critic_observation.to(agent.device)
    RecoveryEnvAdapter(env).validate_observations(observation, critic_observation)

    curriculum = getattr(agent, "recovery_curriculum", None)
    if curriculum is None:
        curriculum = RecoveryCurriculum()
        agent.recovery_curriculum = curriculum
    action_fault, observation_fault = _injectors_for_stage(agent, curriculum)
    generator_device = (
        torch.device(agent.device)
        if torch.device(agent.device).type == "cuda"
        else torch.device("cpu")
    )
    fault_generator = torch.Generator(device=generator_device).manual_seed(
        3701 + curriculum.current_index
    )
    action_active, _ = _set_fault_activation(
        action_fault, observation_fault, curriculum.stage, fault_generator
    )
    trap_scheduler = StairTrapScheduler(
        agent.num_envs,
        device=agent.device,
        seed=4701 + curriculum.current_index,
    )
    trap_scheduler.reset(
        torch.arange(agent.num_envs, device=agent.device),
        enabled=action_active,
        start_frames_range=curriculum.stage.trap_start_frames_range,
    )
    recovery_event_tracker = RecoveryEventTracker(
        agent.num_envs, device=agent.device
    )
    metric_window = CurriculumMetricWindow()
    iteration = 0
    previous_issued_action = None
    while True:
        started = time.time()
        result = collect_recovery_rollout(
            env, agent, agent.algorithm.storage, observation, critic_observation,
            action_fault=action_fault, observation_fault=observation_fault,
            fault_stage=curriculum.stage, fault_generator=fault_generator,
            trap_scheduler=trap_scheduler,
            recovery_event_tracker=recovery_event_tracker,
            previous_issued_action=previous_issued_action,
            recovery_enabled=curriculum.stage.name != "R0",
        )
        losses = _learn_recovery_stage(agent, curriculum)
        agent.algorithm.storage.clear()
        observation, critic_observation = result.observation, result.critic_observation
        previous_issued_action = result.issued_action
        iteration += 1
        metric_window.add(
            completed=result.completed_episodes,
            timeouts=result.timeout_completions,
            clean_completed=result.clean_completed_episodes,
            clean_timeouts=result.clean_timeout_completions,
            recovery_events=result.recovery_events,
            recovery_successes=result.recovery_successes,
        )
        clean_completion = metric_window.clean_completion_rate()
        if curriculum.stage.name == "R0":
            clean_completion = metric_window.completion_rate()
            recovery_success = 1.0 if clean_completion is not None else None
        else:
            recovery_success = metric_window.recovery_success_rate()
        if clean_completion is not None and recovery_success is not None:
            advanced = curriculum.advance(
                clean_completion=clean_completion,
                recovery_success=recovery_success,
            )
            metric_window.reset()
            if advanced:
                action_fault, observation_fault = _injectors_for_stage(
                    agent, curriculum
                )
                fault_generator = torch.Generator(device=generator_device).manual_seed(
                    3701 + curriculum.current_index
                )
                action_active, _ = _set_fault_activation(
                    action_fault, observation_fault, curriculum.stage, fault_generator
                )
                trap_scheduler = StairTrapScheduler(
                    agent.num_envs,
                    device=agent.device,
                    seed=4701 + curriculum.current_index,
                )
                trap_scheduler.reset(
                    torch.arange(agent.num_envs, device=agent.device),
                    enabled=action_active,
                    start_frames_range=curriculum.stage.trap_start_frames_range,
                )
                recovery_event_tracker = RecoveryEventTracker(
                    agent.num_envs, device=agent.device
                )
                if logger:
                    logger.info(
                        f"[Recovery] metric gate advanced curriculum to {curriculum.stage.name}"
                    )
        if logger:
            logger.info(
                f"[Recovery] iter={iteration} stage={curriculum.stage.name} "
                f"reward={result.reward_mean:.4f} events={result.recovery_events} "
                f"recovered={result.recovery_successes} failed={result.recovery_failures} "
                f"losses={losses} "
                f"seconds={time.time() - started:.2f}"
            )
        if iteration % agent.save_interval == 0:
            agent.save_model()
