#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
LBC 蒸馏训练 workflow。

lbc_loco:
    教师 = teacher_encoder(height_scan) + teacher_actor  (FROZEN)
    学生 = VisionEncoder (CNN + LSTM + head)             (TRAIN)
    loss = MSE(student_latent, teacher_latent)

驱动 env 的 actor:
    act_teacher (纯教师全链 — encoder/actor 都吃 scan)
"""

from __future__ import annotations

import math
import os
import time
from collections import deque

import torch

from agent_ppo.conf.conf import Config
from agent_ppo.feature.lbc_sensor_augmentation import LBCSensorAugmenter


def _find_wrapped_attr(obj, name):
    """Find an attribute through common Gym/Isaac wrappers without assuming layout."""
    seen = set()
    for _ in range(10):
        if obj is None or id(obj) in seen:
            break
        seen.add(id(obj))
        if hasattr(obj, name):
            return getattr(obj, name)
        nxt = getattr(obj, "unwrapped", None)
        if nxt is None or nxt is obj:
            nxt = getattr(obj, "env", None)
        obj = nxt
    return None


def _validate_level_mix(usr_conf) -> None:
    """Fail early when the configured distillation terrain mix is malformed."""
    level_mix = usr_conf.get("terrain", {}).get("level_mix", {})
    if not bool(level_mix.get("enabled", False)):
        return
    levels = [int(level) for level in level_mix.get("levels", [])]
    weights = [float(weight) for weight in level_mix.get("weights", [])]
    if not levels or len(levels) != len(weights):
        raise ValueError("terrain.level_mix levels/weights must be non-empty and aligned")
    if len(set(levels)) != len(levels) or any(weight < 0.0 for weight in weights):
        raise ValueError("terrain.level_mix levels must be unique and weights non-negative")
    if sum(weights) <= 0.0:
        raise ValueError("terrain.level_mix weights must have a positive sum")
    missing_scored = sorted({0, 1, 2, 3}.difference(levels))
    if missing_scored:
        raise ValueError(
            f"Track-LBC terrain mix omits scored levels {missing_scored}"
        )


def _step_cosine_scheduler_monotonic(scheduler) -> bool:
    """Advance cosine decay without entering its periodic upswing.

    ``CosineAnnealingLR`` is periodic after ``T_max``.  Distillation resumes
    may intentionally keep optimizing at ``eta_min``, but must never raise the
    learning rate again after reaching that floor.
    """
    t_max = int(getattr(scheduler, "T_max", 0))
    if t_max > 0 and int(scheduler.last_epoch) >= t_max:
        eta_min = float(getattr(scheduler, "eta_min", 0.0))
        for param_group in scheduler.optimizer.param_groups:
            param_group["lr"] = eta_min
        scheduler.last_epoch = t_max
        scheduler._last_lr = [
            param_group["lr"] for param_group in scheduler.optimizer.param_groups
        ]
        return False
    scheduler.step()
    return True


def _sanitize_observation_rows(obs: torch.Tensor):
    """Replace a non-finite environment observation with the safe zero row."""
    if obs.ndim != 2:
        raise ValueError(f"LBC observations must be [B,D], got {tuple(obs.shape)}")
    invalid = ~torch.isfinite(obs).all(dim=1)
    if not invalid.any():
        return obs, invalid
    safe_obs = obs.clone()
    safe_obs[invalid] = 0.0
    return safe_obs, invalid


class _PersistentDriveScheduler:
    """Keep teacher/student ownership stable for multi-second DAgger blocks."""

    def __init__(self, num_envs, device, min_steps=50, max_steps=250):
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.min_steps = max(1, int(min_steps))
        self.max_steps = max(self.min_steps, int(max_steps))
        self.remaining = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self.student = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )

    def sample(self, ratio):
        expired = self.remaining <= 0
        count = int(expired.sum().item())
        if count:
            self.student[expired] = (
                torch.rand(count, device=self.device) < float(ratio)
            )
            self.remaining[expired] = torch.randint(
                self.min_steps,
                self.max_steps + 1,
                (count,),
                device=self.device,
            )
        self.remaining -= 1
        return self.student.unsqueeze(1)

    def reset(self, dones):
        mask = dones.bool().view(-1)
        if mask.any():
            self.remaining[mask] = 0
            self.student[mask] = False


def workflow(envs, agents, logger=None, monitor=None, *args, **kwargs):
    """LBC 主训练 workflow。"""
    agent = agents[0]
    env = envs[0]

    assert getattr(agent, "is_lbc", False), (
        "lbc_workflow.workflow called but agent.is_lbc is False; "
        "check Config.CURRENT and agent.__init__."
    )

    stage = agent.stage
    algorithm = agent.algorithm  # AlgorithmLBC

    # 读取配置（TOML 段名按 stage.name）
    usr_conf, usr_conf_file, is_eval, _stage = Config.load_conf(logger)
    section = stage.name  # "lbc_loco"
    lbc_conf = usr_conf.get(section, {}) if isinstance(usr_conf, dict) else {}
    _validate_level_mix(usr_conf)

    max_iterations = int(lbc_conf.get("max_iterations", stage.max_iterations))
    lr_schedule_iterations = max(
        1, int(lbc_conf.get("lr_schedule_iterations", stage.max_iterations))
    )
    log_interval = int(lbc_conf.get("log_interval", stage.log_interval))
    save_interval = int(lbc_conf.get("save_interval", stage.model_save_interval))
    save_time_interval_seconds = float(
        lbc_conf.get("save_time_interval_seconds", 1800)
    )
    num_steps_per_env = int(lbc_conf.get("num_steps_per_env", stage.num_steps_per_env))

    student_drive = bool(lbc_conf.get("student_drive", False))
    dagger_training = bool(lbc_conf.get("dagger_training", False))
    # Unified runs opt into an explicit Stage-3 -> Stage-4 contract.  This
    # keeps a stale ``dagger_training=false`` override from silently turning a
    # fresh distillation job into a teacher-only run again.
    auto_stage_transition = bool(
        lbc_conf.get("auto_stage_transition", False)
    )
    if auto_stage_transition:
        if student_drive:
            raise ValueError(
                "[LBC] auto_stage_transition requires student_drive=false; "
                "student-only evaluation belongs to a separate run."
            )
        dagger_training = True
    sequence_training = bool(lbc_conf.get("sequence_training", False))
    online_update_with_sequence = bool(
        lbc_conf.get("online_update_with_sequence", True)
    )
    online_update_interval = max(
        1, int(lbc_conf.get("online_update_interval", 1))
    )
    sequence_replay_envs = max(
        1, min(agent.num_envs, int(lbc_conf.get("sequence_replay_envs", 4)))
    )
    sequence_burn_in_steps = max(
        0, int(lbc_conf.get("sequence_burn_in_steps", 8))
    )
    sequence_train_steps = max(
        2,
        int(
            lbc_conf.get(
                "sequence_train_steps", lbc_conf.get("tbptt_steps", 16)
            )
        ),
    )
    rebuild_context_steps = max(
        1,
        int(lbc_conf.get("rebuild_context_steps", sequence_burn_in_steps)),
        sequence_burn_in_steps,
    )
    sequence_epochs = max(1, int(lbc_conf.get("sequence_epochs", 1)))
    require_student_checkpoint = bool(
        lbc_conf.get("require_student_checkpoint", False)
    )
    dagger_schedule_from_resume = bool(
        lbc_conf.get("dagger_schedule_from_resume", False)
    )
    dagger_start_ratio = float(lbc_conf.get("dagger_start_ratio", 0.25))
    dagger_end_ratio = float(lbc_conf.get("dagger_end_ratio", 1.0))
    dagger_ramp_iterations = max(
        1, int(lbc_conf.get("dagger_ramp_iterations", 500))
    )
    dagger_warmup_iterations = max(
        0, int(lbc_conf.get("dagger_warmup_iterations", 0))
    )
    stage4_learning_rate = lbc_conf.get("stage4_learning_rate")
    if stage4_learning_rate is not None:
        stage4_learning_rate = max(0.0, float(stage4_learning_rate))
    stage4_lr_switch_iteration = max(
        0,
        int(
            lbc_conf.get(
                "stage4_lr_switch_iteration", dagger_warmup_iterations
            )
        ),
    )
    dagger_min_block_steps = max(
        1, int(lbc_conf.get("dagger_min_block_steps", 50))
    )
    dagger_max_block_steps = max(
        dagger_min_block_steps,
        int(lbc_conf.get("dagger_max_block_steps", 250)),
    )
    pure_student_eval_envs = max(
        1, min(agent.num_envs, int(lbc_conf.get("pure_student_eval_envs", 8)))
    )
    pure_student_eval_start_iteration = max(
        0,
        int(
            lbc_conf.get(
                "pure_student_eval_start_iteration", dagger_warmup_iterations
            )
        ),
    )
    training_enabled = sequence_training or not student_drive or dagger_training
    if require_student_checkpoint and not getattr(
        algorithm, "student_checkpoint_loaded", False
    ):
        raise RuntimeError(
            "[LBC] This run must preload the teammate's complete Track-LBC "
            "checkpoint (model.ckpt-lbc-* or its model.ckpt-* alias); a "
            "TrackNav teacher checkpoint is not sufficient."
        )
    if student_drive and not getattr(algorithm, "student_checkpoint_loaded", False):
        raise RuntimeError(
            "[LBC] student_drive=true requires a Track-LBC student checkpoint. "
            "Select model.ckpt-track-lbc-loco-* (or its model.ckpt-* alias), "
            "not the original TrackNav teacher checkpoint."
        )
    fresh_student = not getattr(algorithm, "student_checkpoint_loaded", False)
    iteration_offset = (
        int(getattr(algorithm, "current_iteration", -1)) + 1
        if getattr(algorithm, "student_checkpoint_loaded", False)
        else 0
    )
    # A resumed DAgger run is a new phase, not a continuation of the original
    # Stage-3 iteration budget.  ``resume_iterations`` lets the config request
    # an explicit number of additional updates without guessing the checkpoint
    # id (and avoids the common max_iterations == checkpoint_iteration ->
    # zero-step failure).
    resume_iterations = lbc_conf.get("resume_iterations")
    if resume_iterations is not None:
        resume_iterations = max(0, int(resume_iterations))
        max_iterations = max(max_iterations, iteration_offset + resume_iterations)
        iterations_to_run = resume_iterations
    else:
        iterations_to_run = max(0, max_iterations - iteration_offset)

    # LR override：toml 优先于 conf.py 的 stage.lr。
    override_lr = lbc_conf.get("learning_rate")
    requested_lr = None
    optimizer_state_loaded = bool(
        getattr(algorithm, "optimizer_state_loaded", False)
    )
    apply_lr_on_resume = bool(
        lbc_conf.get("apply_learning_rate_on_resume", False)
    )
    if override_lr is not None and (
        not optimizer_state_loaded or apply_lr_on_resume
    ):
        override_lr = float(override_lr)
        requested_lr = override_lr
        for pg in algorithm.optimizer.param_groups:
            pg["lr"] = override_lr
        if hasattr(algorithm, "learning_rate"):
            algorithm.learning_rate = override_lr
        logger.info(
            f"[LBC] toml override learning_rate: stage.lr={stage.lr} -> {override_lr}"
        )
        if optimizer_state_loaded:
            logger.info(
                f"[LBC] resume learning-rate override enabled: "
                f"optimizer LR -> {override_lr:.3e}"
            )
    elif override_lr is not None:
        logger.info(
            "[LBC] Exact resume keeps checkpoint optimizer LR "
            f"{algorithm.optimizer.param_groups[0]['lr']:.3e}; "
            f"TOML initial LR {float(override_lr):.3e} is not reapplied"
        )
    lr_min = float(lbc_conf.get("lr_min", getattr(stage, "lr_min", 1e-5)))
    temporal_consistency_weight = max(
        0.0, float(lbc_conf.get("temporal_consistency_weight", 0.0))
    )
    action_consistency_weight = max(
        0.0, float(lbc_conf.get("action_consistency_weight", 0.0))
    )
    latent_cosine_weight = max(
        0.0, float(lbc_conf.get("latent_cosine_weight", 0.0))
    )
    action_bound_weight = max(0.0, float(lbc_conf.get("action_bound_weight", 0.0)))
    action_slew_weight = max(0.0, float(lbc_conf.get("action_slew_weight", 0.0)))
    action_soft_limit = float(lbc_conf.get("action_soft_limit", 2.7))
    action_teacher_margin = max(
        0.0, float(lbc_conf.get("action_teacher_margin", 0.1))
    )
    hard_sample_weight = max(0.0, float(lbc_conf.get("hard_sample_weight", 0.0)))
    wall_sample_weight = max(
        0.0, float(lbc_conf.get("wall_sample_weight", 0.0))
    )
    wall_obstacle_threshold = float(
        lbc_conf.get("wall_obstacle_threshold", -0.30)
    )
    wall_temperature = max(
        1.0e-6, float(lbc_conf.get("wall_temperature", 0.12))
    )
    latent_smooth_l1_beta = max(
        0.0, float(lbc_conf.get("latent_smooth_l1_beta", 0.0))
    )
    command_dropout_prob = max(
        0.0, min(1.0, float(lbc_conf.get("command_dropout_prob", 0.0)))
    )
    last_action_dropout_prob = max(
        0.0, min(1.0, float(lbc_conf.get("last_action_dropout_prob", 0.0)))
    )
    input_dropout_ramp_iterations = max(
        0, int(lbc_conf.get("student_input_dropout_ramp_iterations", 0))
    )
    algorithm.configure_distillation_losses(
        action_weight=action_consistency_weight,
        cosine_weight=latent_cosine_weight,
        temporal_weight=temporal_consistency_weight,
        action_bound_weight=action_bound_weight,
        action_slew_weight=action_slew_weight,
        action_soft_limit=action_soft_limit,
        action_teacher_margin=action_teacher_margin,
        hard_sample_weight=hard_sample_weight,
        wall_sample_weight=wall_sample_weight,
        wall_obstacle_threshold=wall_obstacle_threshold,
        wall_temperature=wall_temperature,
        latent_smooth_l1_beta=latent_smooth_l1_beta,
    )
    algorithm.configure_student_input_dropout(
        command_probability=command_dropout_prob,
        last_action_probability=last_action_dropout_prob,
    )

    lr_scheduler = None
    if training_enabled:
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            algorithm.optimizer,
            T_max=lr_schedule_iterations,
            eta_min=lr_min,
        )
        pending_scheduler = getattr(
            algorithm, "pending_lr_scheduler_state", None
        )
        if pending_scheduler is not None:
            lr_scheduler.load_state_dict(pending_scheduler)
            for param_group, last_lr in zip(
                algorithm.optimizer.param_groups,
                lr_scheduler.get_last_lr(),
            ):
                param_group["lr"] = last_lr
            if int(lr_scheduler.last_epoch) >= int(lr_scheduler.T_max):
                _step_cosine_scheduler_monotonic(lr_scheduler)
            logger.info(
                "[LBC] Restored cosine scheduler state at "
                f"last_epoch={lr_scheduler.last_epoch}"
            )
        elif not fresh_student:
            logger.warning(
                "[LBC] Legacy student checkpoint has no scheduler state; "
                "the cosine schedule restarts from the restored optimizer LR"
            )
        # Loading a checkpoint scheduler restores its old ``last_lr`` and can
        # silently undo the explicit Stage-4 resume LR above.  Keep the phase
        # position, but anchor the scheduler to the requested new LR.
        if requested_lr is not None and optimizer_state_loaded:
            for param_group in algorithm.optimizer.param_groups:
                param_group["lr"] = requested_lr
            if hasattr(algorithm, "learning_rate"):
                algorithm.learning_rate = requested_lr
            lr_scheduler.base_lrs = [
                requested_lr for _ in lr_scheduler.base_lrs
            ]
            lr_scheduler._last_lr = [
                requested_lr for _ in lr_scheduler._last_lr
            ]
        algorithm.attach_lr_scheduler(lr_scheduler)

    logger.info(
        f"[LBC-Loco] Start: "
        f"max_iterations={max_iterations}, log_interval={log_interval}, "
        f"lr_schedule_iterations={lr_schedule_iterations}, "
        f"iteration_offset={iteration_offset}, "
        f"iterations_to_run={iterations_to_run}, "
        f"save_interval={save_interval}, "
        f"save_time_interval_seconds={save_time_interval_seconds}, "
        f"num_steps_per_env={num_steps_per_env}, "
        f"student_drive={student_drive}, "
        f"dagger_training={dagger_training}, "
        f"auto_stage_transition={auto_stage_transition}, "
        f"sequence_training={sequence_training}, "
        f"online_update_with_sequence={online_update_with_sequence}, "
        f"online_update_interval={online_update_interval}, "
        f"sequence_replay_envs={sequence_replay_envs}, "
        f"sequence_burn={sequence_burn_in_steps}, "
        f"sequence_train={sequence_train_steps}, "
        f"rebuild_context={rebuild_context_steps}, "
        f"sequence_epochs={sequence_epochs}, "
        f"require_student_checkpoint={require_student_checkpoint}, "
        f"dagger_schedule_from_resume={dagger_schedule_from_resume}, "
        f"fresh_student={fresh_student}, "
        f"teacher_warmup={dagger_warmup_iterations}iter, "
        f"dagger_ratio={dagger_start_ratio:.2f}->{dagger_end_ratio:.2f}/"
        f"{dagger_ramp_iterations}iter, "
        f"stage4_lr={stage4_learning_rate if stage4_learning_rate is not None else 'off'}@"
        f"{stage4_lr_switch_iteration}, "
        f"dagger_blocks={dagger_min_block_steps}-{dagger_max_block_steps}steps, "
        f"pure_student_start={pure_student_eval_start_iteration}iter, "
        f"loss_weights=latent:1/action:{action_consistency_weight:.2f}/"
        f"cos:{latent_cosine_weight:.2f}/temporal:{temporal_consistency_weight:.2f}, "
        f"wall_sample=weight:{wall_sample_weight:.2f}/"
        f"threshold:{wall_obstacle_threshold:.2f}/temp:{wall_temperature:.2f}, "
        f"latent_smooth_l1_beta={latent_smooth_l1_beta:.2f}, "
        f"student_dropout=cmd:{command_dropout_prob:.2f}/"
        f"last_action:{last_action_dropout_prob:.2f}/"
        f"ramp:{input_dropout_ramp_iterations}iter, "
        f"init_lr={algorithm.optimizer.param_groups[0]['lr']:.2e}, "
        f"lr_scheduler={f'cosine(eta_min={lr_min:.0e})' if lr_scheduler else 'none'}"
    )

    # env reset
    data = env.reset(usr_conf)
    if data is None:
        raise RuntimeError("[LBC] env.reset returned None, check env configuration.")
    obs, _critic_obs = data
    obs = torch.as_tensor(obs).to(agent.device)

    runtime_levels = _find_wrapped_attr(env, "terrain_levels")
    if runtime_levels is None:
        logger.warning(
            "[LBC] Runtime terrain_levels is unavailable; verify the external "
            "environment consumes terrain.level_mix in the startup log"
        )
    else:
        runtime_levels = torch.as_tensor(runtime_levels).view(-1).long().cpu()
        unique_levels, counts = torch.unique(runtime_levels, return_counts=True)
        histogram = {
            int(level): int(count)
            for level, count in zip(unique_levels.tolist(), counts.tolist())
        }
        logger.info(f"[LBC] Runtime terrain-level histogram: {histogram}")

    sensor_augmenter = LBCSensorAugmenter(
        usr_conf.get("lbc_real_sensor_augmentation", {}),
        stage,
        agent.num_envs,
        agent.device,
    )
    sensor_augmenter.reset()
    obs, initial_aug_metrics = sensor_augmenter.apply(obs)
    drive_scheduler = _PersistentDriveScheduler(
        agent.num_envs,
        agent.device,
        dagger_min_block_steps,
        dagger_max_block_steps,
    )

    # 初始化 LSTM 隐状态
    if hasattr(algorithm.vision_encoder, "reset_hidden_state"):
        algorithm.vision_encoder.reset_hidden_state(batch_size=agent.num_envs, device=agent.device)

    if training_enabled:
        algorithm.train_mode()
    else:
        algorithm.eval_mode()

    # 指标 windows
    sequence_updates_per_iteration = (
        sequence_epochs * math.ceil(num_steps_per_env / sequence_train_steps)
        if sequence_training
        else 0
    )
    online_updates_per_iteration = (
        num_steps_per_env
        if not sequence_training
        else (
            math.ceil(num_steps_per_env / online_update_interval)
            if online_update_with_sequence
            else 0
        )
    )
    metric_window_size = max(
        1,
        log_interval
        * max(1, online_updates_per_iteration + sequence_updates_per_iteration),
    )
    metric_windows = {
        "grad_norm": deque(maxlen=metric_window_size),
        "total_loss": deque(maxlen=metric_window_size),
        "mse_loss": deque(maxlen=metric_window_size),
        "l2_distance": deque(maxlen=metric_window_size),
        "action_mse_loss": deque(maxlen=metric_window_size),
        "cosine_loss": deque(maxlen=metric_window_size),
        "temporal_loss": deque(maxlen=metric_window_size),
        "action_bound_loss": deque(maxlen=metric_window_size),
        "action_slew_loss": deque(maxlen=metric_window_size),
        "wall_risk_mean": deque(maxlen=metric_window_size),
        "wall_risk_max": deque(maxlen=metric_window_size),
        "wall_weight_mean": deque(maxlen=metric_window_size),
        "wall_weight_max": deque(maxlen=metric_window_size),
        "cos_sim": deque(maxlen=metric_window_size),
        "student_std": deque(maxlen=metric_window_size),
        "teacher_std": deque(maxlen=metric_window_size),
        "update_applied": deque(maxlen=metric_window_size),
        "nonfinite_update_skipped": deque(maxlen=metric_window_size),
        "student_drive_ratio": deque(maxlen=metric_window_size),
        "depth_stale_ratio": deque(maxlen=metric_window_size),
        "depth_zero_ratio": deque(maxlen=metric_window_size),
        "depth_block_ratio": deque(maxlen=metric_window_size),
        "depth_invalid_ratio": deque(maxlen=metric_window_size),
        "uwb_stale_ratio": deque(maxlen=metric_window_size),
        "uwb_jump_ratio": deque(maxlen=metric_window_size),
        "uwb_dropout_ratio": deque(maxlen=metric_window_size),
        "uwb_hold_ratio": deque(maxlen=metric_window_size),
        "uwb_cmd_vx": deque(maxlen=metric_window_size),
        "uwb_cmd_abs_wz": deque(maxlen=metric_window_size),
        "lstm_hidden_norm": deque(maxlen=metric_window_size),
        "lstm_cell_norm": deque(maxlen=metric_window_size),
        "student_action_abs": deque(maxlen=metric_window_size),
        "student_action_max": deque(maxlen=metric_window_size),
        "teacher_action_abs": deque(maxlen=metric_window_size),
        "action_disagreement_mean": deque(maxlen=metric_window_size),
        "action_disagreement_p95": deque(maxlen=metric_window_size),
        "pure_student_step_reward": deque(maxlen=metric_window_size),
    }
    # Fixed student-only environments make the closed-loop measurement
    # comparable across iterations. Teacher interventions never contaminate it.
    pure_student_mask = torch.zeros(
        agent.num_envs, dtype=torch.bool, device=agent.device
    )
    pure_student_mask[:pure_student_eval_envs] = True
    # A cohort can become student-driven in the middle of an episode when the
    # teacher warmup ends. Do not call that first mixed episode a pure-student
    # result; each environment becomes eligible only after its next reset.
    pure_student_ready = torch.zeros(
        agent.num_envs, dtype=torch.bool, device=agent.device
    )
    pure_episode_returns = torch.zeros(agent.num_envs, device=agent.device)
    pure_episode_lengths = torch.zeros(
        agent.num_envs, dtype=torch.long, device=agent.device
    )
    pure_completed_rewards = deque(maxlen=100)
    pure_completed_lengths = deque(maxlen=100)
    pure_completed_terminations = deque(maxlen=100)
    pure_completed_timeouts = deque(maxlen=100)
    pure_completed_successes = deque(maxlen=100)
    pure_success_signal_available = False
    pure_episode_count = 0
    for key, value in initial_aug_metrics.items():
        if key in metric_windows:
            metric_windows[key].append(value)

    loop_start = time.time()
    last_save_iter = 0
    next_save_time = (
        loop_start + save_time_interval_seconds
        if save_time_interval_seconds > 0
        else None
    )
    sequence_history_obs = deque(maxlen=rebuild_context_steps)
    sequence_history_dones = deque(maxlen=rebuild_context_steps)
    stage4_lr_switched = False

    # Main loop
    for iteration in range(iterations_to_run):
        global_iteration = iteration_offset + iteration
        algorithm.current_iteration = global_iteration
        dropout_scale = (
            1.0
            if input_dropout_ramp_iterations <= 0
            else min(1.0, global_iteration / input_dropout_ramp_iterations)
        )
        algorithm.set_student_input_dropout_scale(dropout_scale)
        ep_start = time.time()
        schedule_iteration = (
            iteration if dagger_schedule_from_resume else global_iteration
        )
        if (
            dagger_training
            and stage4_learning_rate is not None
            and schedule_iteration >= stage4_lr_switch_iteration
            and not stage4_lr_switched
        ):
            for param_group in algorithm.optimizer.param_groups:
                param_group["lr"] = stage4_learning_rate
            if hasattr(algorithm, "learning_rate"):
                algorithm.learning_rate = stage4_learning_rate
            if lr_scheduler is not None:
                lr_scheduler.base_lrs = [
                    stage4_learning_rate for _ in lr_scheduler.base_lrs
                ]
                lr_scheduler._last_lr = [
                    stage4_learning_rate for _ in lr_scheduler._last_lr
                ]
            stage4_lr_switched = True
            logger.info(
                f"[LBC] Automatic Stage-3 -> Stage-4 transition at "
                f"iteration {schedule_iteration}: "
                f"learning_rate={stage4_learning_rate:.3e}"
            )
        if dagger_training:
            if schedule_iteration < dagger_warmup_iterations:
                student_drive_ratio = 0.0
            else:
                dagger_iteration = schedule_iteration - dagger_warmup_iterations
                progress = min(1.0, dagger_iteration / dagger_ramp_iterations)
                student_drive_ratio = dagger_start_ratio + (
                    dagger_end_ratio - dagger_start_ratio
                ) * progress
        else:
            student_drive_ratio = float(student_drive)
        pure_student_active = (
            (dagger_training or student_drive)
            and schedule_iteration >= pure_student_eval_start_iteration
        )
        pure_student_force_mask = (
            pure_student_mask if pure_student_active else None
        )
        # The workflow itself resets all environments before iteration zero,
        # so an immediately active cohort already has a clean student-only
        # episode boundary (important when resuming beyond the warmup).
        if iteration == 0 and pure_student_active:
            pure_student_ready[pure_student_mask] = True

        successful_updates_this_iteration = 0
        sequence_obs_frames = []
        sequence_done_frames = []
        replay_env_ids = None
        prefix_obs_frames = []
        prefix_done_frames = []
        if sequence_training:
            replay_env_ids = torch.randperm(
                agent.num_envs, device=agent.device
            )[:sequence_replay_envs]
            prefix_obs_frames = [
                frame.index_select(0, replay_env_ids.cpu())
                for frame in sequence_history_obs
            ]
            prefix_done_frames = [
                frame.index_select(0, replay_env_ids.cpu())
                for frame in sequence_history_dones
            ]

        for _step in range(num_steps_per_env):
            online_update_this_step = (
                (not sequence_training)
                or (
                    online_update_with_sequence
                    and _step % online_update_interval == 0
                )
            )
            collect_only_this_step = not online_update_this_step
            obs, invalid_obs = _sanitize_observation_rows(obs)
            if invalid_obs.any():
                algorithm.reset_student_hidden_states(invalid_obs)
                sensor_augmenter.reset(invalid_obs)
            if sequence_training:
                # Store exactly what the frozen student saw. Float16 keeps a
                # 64-frame replay small while preserving normalized depth.
                cpu_obs = obs.detach().to(device="cpu", dtype=torch.float16)
                cpu_obs, _cpu_invalid = _sanitize_observation_rows(cpu_obs)
                sequence_history_obs.append(cpu_obs)
                sequence_obs_frames.append(
                    cpu_obs.index_select(0, replay_env_ids.cpu())
                )
            obs, step_metrics, dones, rollout = _lbc_step(
                env,
                agent,
                algorithm,
                obs,
                student_drive=student_drive,
                dagger_training=dagger_training,
                student_drive_ratio=student_drive_ratio,
                drive_scheduler=drive_scheduler,
                sensor_augmenter=sensor_augmenter,
                force_student_mask=pure_student_force_mask,
                collect_only=collect_only_this_step,
            )
            if pure_student_active:
                ready_before_step = pure_student_ready.clone()
                pure_episode_returns[ready_before_step] += rollout["rewards"][
                    ready_before_step
                ]
                pure_episode_lengths[ready_before_step] += 1
                finished = ready_before_step & dones
                if finished.any():
                    pure_completed_rewards.extend(
                        pure_episode_returns[finished].detach().cpu().tolist()
                    )
                    pure_completed_lengths.extend(
                        pure_episode_lengths[finished].detach().cpu().tolist()
                    )
                    pure_completed_timeouts.extend(
                        rollout["timeouts"][finished].float().detach().cpu().tolist()
                    )
                    pure_completed_terminations.extend(
                        (~rollout["timeouts"][finished]).float().detach().cpu().tolist()
                    )
                    # Only an explicit environment success signal counts as a
                    # completion. Termination/timeout alone is not success.
                    success = rollout.get(
                        "success", torch.zeros_like(dones, dtype=torch.bool)
                    )
                    pure_completed_successes.extend(
                        success[finished].float().detach().cpu().tolist()
                    )
                    pure_success_signal_available = (
                        pure_success_signal_available
                        or bool(rollout.get("success_signal_seen", False))
                    )
                    pure_episode_count += int(finished.sum().item())
                    pure_episode_returns[finished] = 0.0
                    pure_episode_lengths[finished] = 0
                newly_ready = pure_student_mask & dones & ~ready_before_step
                if newly_ready.any():
                    pure_student_ready[newly_ready] = True
                    pure_episode_returns[newly_ready] = 0.0
                    pure_episode_lengths[newly_ready] = 0
            if sequence_training:
                cpu_dones = dones.detach().to("cpu")
                sequence_history_dones.append(cpu_dones)
                sequence_done_frames.append(
                    cpu_dones.index_select(0, replay_env_ids.cpu())
                )
            successful_updates_this_iteration += int(
                step_metrics.get("update_applied", 0.0) > 0.5
            )
            for key, window in metric_windows.items():
                if collect_only_this_step and key in {
                    "grad_norm",
                    "total_loss",
                    "mse_loss",
                    "l2_distance",
                    "action_mse_loss",
                    "cosine_loss",
                    "temporal_loss",
                    "action_bound_loss",
                    "action_slew_loss",
                    "wall_risk_mean",
                    "wall_risk_max",
                    "wall_weight_mean",
                    "wall_weight_max",
                    "cos_sim",
                    "student_std",
                    "teacher_std",
                    "update_applied",
                    "nonfinite_update_skipped",
                }:
                    continue
                if key in step_metrics:
                    window.append(step_metrics[key])

        if sequence_training:
            replay_obs = torch.stack(sequence_obs_frames, dim=1)
            replay_dones = torch.stack(sequence_done_frames, dim=1).bool()
            prefix_length = len(prefix_obs_frames)
            if prefix_length:
                replay_obs = torch.cat(
                    (torch.stack(prefix_obs_frames, dim=1), replay_obs), dim=1
                )
                replay_dones = torch.cat(
                    (
                        torch.stack(prefix_done_frames, dim=1).bool(),
                        replay_dones,
                    ),
                    dim=1,
                )
            for _epoch in range(sequence_epochs):
                for rollout_start in range(
                    0, num_steps_per_env, sequence_train_steps
                ):
                    train_start = prefix_length + rollout_start
                    train_end = min(
                        train_start + sequence_train_steps,
                        prefix_length + num_steps_per_env,
                    )
                    burn_start = max(0, train_start - sequence_burn_in_steps)
                    window_obs = replay_obs[:, burn_start:train_end].to(
                        device=agent.device,
                        dtype=torch.float32,
                    )
                    window_dones = replay_dones[:, burn_start:train_end].to(
                        agent.device
                    )
                    update_metrics = algorithm.update_sequence_window(
                        window_obs,
                        window_dones,
                        burn_steps=train_start - burn_start,
                    )
                    successful_updates_this_iteration += int(
                        update_metrics.get("update_applied", 0.0) > 0.5
                    )
                    for key, window in metric_windows.items():
                        if key in update_metrics:
                            window.append(update_metrics[key])
            history_obs = torch.stack(list(sequence_history_obs), dim=1).to(
                device=agent.device, dtype=torch.float32
            )
            history_dones = torch.stack(
                list(sequence_history_dones), dim=1
            ).bool().to(agent.device)
            algorithm.rebuild_student_rollout_state(history_obs, history_dones)
            agent.learn(list_sample_data=None)

        # LR scheduler 步进
        if lr_scheduler is not None and successful_updates_this_iteration > 0:
            _step_cosine_scheduler_monotonic(lr_scheduler)

        # 日志
        if (iteration + 1) % log_interval == 0 or iteration == 0:

            def _avg(buf):
                return sum(buf) / max(1, len(buf))

            cur_lr = algorithm.optimizer.param_groups[0]["lr"]
            dt = time.time() - ep_start

            mean_total_loss = _avg(metric_windows["total_loss"])
            mean_mse = _avg(metric_windows["mse_loss"])
            mean_l2 = _avg(metric_windows["l2_distance"])
            mean_action_mse = _avg(metric_windows["action_mse_loss"])
            mean_cosine_loss = _avg(metric_windows["cosine_loss"])
            mean_temporal = _avg(metric_windows["temporal_loss"])
            mean_action_bound = _avg(metric_windows["action_bound_loss"])
            mean_action_slew = _avg(metric_windows["action_slew_loss"])
            mean_wall_risk = _avg(metric_windows["wall_risk_mean"])
            max_wall_risk = max(metric_windows["wall_risk_max"], default=0.0)
            mean_wall_weight = _avg(metric_windows["wall_weight_mean"])
            max_wall_weight = max(metric_windows["wall_weight_max"], default=1.0)
            mean_cos = _avg(metric_windows["cos_sim"])
            mean_s_std = _avg(metric_windows["student_std"])
            mean_t_std = _avg(metric_windows["teacher_std"])
            mean_update_applied = _avg(metric_windows["update_applied"])
            mean_nonfinite_skip = _avg(
                metric_windows["nonfinite_update_skipped"]
            )
            mean_grad = _avg(metric_windows["grad_norm"])
            mean_drive_ratio = _avg(metric_windows["student_drive_ratio"])
            mean_depth_stale = _avg(metric_windows["depth_stale_ratio"])
            mean_depth_zero = _avg(metric_windows["depth_zero_ratio"])
            mean_depth_block = _avg(metric_windows["depth_block_ratio"])
            mean_depth_invalid = _avg(metric_windows["depth_invalid_ratio"])
            mean_uwb_jump = _avg(metric_windows["uwb_jump_ratio"])
            mean_uwb_stale = _avg(metric_windows["uwb_stale_ratio"])
            mean_uwb_dropout = _avg(metric_windows["uwb_dropout_ratio"])
            mean_uwb_hold = _avg(metric_windows["uwb_hold_ratio"])
            mean_cmd_vx = _avg(metric_windows["uwb_cmd_vx"])
            mean_cmd_abs_wz = _avg(metric_windows["uwb_cmd_abs_wz"])
            mean_hidden_norm = _avg(metric_windows["lstm_hidden_norm"])
            mean_cell_norm = _avg(metric_windows["lstm_cell_norm"])
            mean_student_action = _avg(metric_windows["student_action_abs"])
            max_student_action = max(
                metric_windows["student_action_max"], default=0.0
            )
            mean_teacher_action = _avg(metric_windows["teacher_action_abs"])
            mean_disagreement = _avg(metric_windows["action_disagreement_mean"])
            p95_disagreement = _avg(metric_windows["action_disagreement_p95"])
            pure_step_reward = _avg(metric_windows["pure_student_step_reward"])
            pure_episode_reward = _avg(pure_completed_rewards)
            pure_episode_length = _avg(pure_completed_lengths)
            pure_termination_rate = _avg(pure_completed_terminations)
            pure_timeout_rate = _avg(pure_completed_timeouts)
            pure_completion_rate = _avg(pure_completed_successes)
            pure_ready_envs = int(pure_student_ready.sum().item())
            # angle_deg: 学生/教师 latent 的夹角（度）。两侧均 L2-normed，
            # 故 mse ≡ 2(1-cos)，真正可读指标是角度，越小越贴合。
            angle_deg = math.degrees(math.acos(max(-1.0, min(1.0, mean_cos))))
            logger.info(
                f"[LBC-Loco] local_iter={iteration+1}/{max_iterations}  "
                f"global_iter={global_iteration+1}  "
                f"angle={angle_deg:.2f}deg  cos={mean_cos:.4f}  "
                f"loss={mean_total_loss:.5f} latent_mse={mean_mse:.5f}  "
                f"action_mse={mean_action_mse:.5f} cos_loss={mean_cosine_loss:.5f} "
                f"l2={mean_l2:.4f}  "
                f"temporal={mean_temporal:.5f}  "
                f"action_bound={mean_action_bound:.5f} action_slew={mean_action_slew:.5f}  "
                f"wall_risk={mean_wall_risk:.3f}/{max_wall_risk:.3f} "
                f"wall_weight={mean_wall_weight:.3f}/{max_wall_weight:.3f}  "
                f"s_lat_bstd={mean_s_std:.4f}  t_lat_bstd={mean_t_std:.4f}  "
                f"grad={mean_grad:.3f}  lr={cur_lr:.2e}  "
                f"update_ok={mean_update_applied:.3f} "
                f"nonfinite_skip={mean_nonfinite_skip:.3f}  "
                f"student_drive_ratio={mean_drive_ratio:.3f}  "
                f"pure_ready={pure_ready_envs}/{pure_student_eval_envs} "
                f"pure_completion={pure_completion_rate:.3f} "
                f"pure_success_signal={int(pure_success_signal_available)} "
                f"depth_invalid={mean_depth_invalid:.3f} "
                f"depth_stale={mean_depth_stale:.3f} depth_zero={mean_depth_zero:.3f} "
                f"depth_block={mean_depth_block:.3f}  "
                f"uwb_jump={mean_uwb_jump:.3f} uwb_stale={mean_uwb_stale:.3f} "
                f"uwb_drop={mean_uwb_dropout:.3f}  "
                f"uwb_hold={mean_uwb_hold:.3f}  "
                f"cmd_vx={mean_cmd_vx:.3f} cmd_abs_wz={mean_cmd_abs_wz:.3f}  "
                f"lstm_h={mean_hidden_norm:.3f} lstm_c={mean_cell_norm:.3f}  "
                f"action_s/t={mean_student_action:.3f}/{mean_teacher_action:.3f} "
                f"action_s_max={max_student_action:.3f}  "
                f"total_steps={algorithm.total_steps}  iter_time={dt:.2f}s"
            )
            if monitor is not None:
                try:
                    monitor.put_data(
                        {
                            os.getpid(): {
                                "lbc_iteration": global_iteration + 1,
                                "lbc_angle_deg": angle_deg,
                                "lbc_cos_sim": mean_cos,
                                "lbc_total_loss": mean_total_loss,
                                "lbc_distill_loss": mean_mse,
                                "lbc_l2_distance": mean_l2,
                                "lbc_action_mse": mean_action_mse,
                                "lbc_cosine_loss": mean_cosine_loss,
                                "lbc_temporal_loss": mean_temporal,
                                "lbc_action_bound_loss": mean_action_bound,
                                "lbc_action_slew_loss": mean_action_slew,
                                "lbc_wall_risk_mean": mean_wall_risk,
                                "lbc_wall_risk_max": max_wall_risk,
                                "lbc_wall_weight_mean": mean_wall_weight,
                                "lbc_wall_weight_max": max_wall_weight,
                                "lbc_student_std": mean_s_std,
                                "lbc_teacher_std": mean_t_std,
                                "lbc_grad_norm": mean_grad,
                                "lbc_update_applied": mean_update_applied,
                                "lbc_nonfinite_update_skipped": mean_nonfinite_skip,
                                "lbc_total_steps": algorithm.total_steps,
                                "lbc_student_drive": mean_drive_ratio,
                                "lbc_depth_invalid": mean_depth_invalid,
                                "lbc_depth_stale": mean_depth_stale,
                                "lbc_depth_zero": mean_depth_zero,
                                "lbc_depth_block": mean_depth_block,
                                "lbc_uwb_jump": mean_uwb_jump,
                                "lbc_uwb_stale": mean_uwb_stale,
                                "lbc_uwb_dropout": mean_uwb_dropout,
                                "lbc_uwb_hold": mean_uwb_hold,
                                "lbc_uwb_cmd_vx": mean_cmd_vx,
                                "lbc_uwb_cmd_abs_wz": mean_cmd_abs_wz,
                                "lbc_lstm_hidden_norm": mean_hidden_norm,
                                "lbc_lstm_cell_norm": mean_cell_norm,
                                "lbc_student_action_abs": mean_student_action,
                                "lbc_student_action_max": max_student_action,
                                "lbc_teacher_action_abs": mean_teacher_action,
                                "lbc_action_disagreement_mean": mean_disagreement,
                                "lbc_action_disagreement_p95": p95_disagreement,
                                "lbc_pure_student_step_reward": pure_step_reward,
                                "lbc_pure_student_episode_reward": pure_episode_reward,
                                "lbc_pure_student_episode_length": pure_episode_length,
                                "lbc_pure_student_termination_rate": pure_termination_rate,
                                "lbc_pure_student_timeout_rate": pure_timeout_rate,
                                "lbc_pure_student_completion_rate": pure_completion_rate,
                                "lbc_pure_student_success_signal": float(pure_success_signal_available),
                                "lbc_pure_student_success_count": float(sum(pure_completed_successes)),
                                "lbc_pure_student_episode_count": pure_episode_count,
                                "lbc_pure_student_eval_envs": (
                                    pure_student_eval_envs
                                    if pure_student_active
                                    else 0
                                ),
                                "lbc_pure_student_eval_active": float(
                                    pure_student_active
                                ),
                                "lbc_pure_student_ready_envs": int(
                                    pure_ready_envs
                                ),
                            }
                        }
                    )
                except Exception as e:
                    logger.warning(f"[LBC-Loco] monitor.put_data failed: {e}")

        # Save whenever weights are being updated (teacher-drive or DAgger).
        if training_enabled:
            if (
                save_interval > 0
                and (iteration + 1) % save_interval == 0
                and iteration + 1 != last_save_iter
            ):
                agent.learn(list_sample_data=None)
                agent.save_model(id=str(global_iteration + 1))
                last_save_iter = iteration + 1
            if next_save_time is not None and time.time() >= next_save_time:
                save_id = str(global_iteration + 1)
                if last_save_iter != iteration + 1:
                    agent.save_model(id=save_id)
                    last_save_iter = iteration + 1
                while time.time() >= next_save_time:
                    next_save_time += save_time_interval_seconds

    # 最终保存（仅训练模式）
    if training_enabled:
        agent.save_model(id=str(algorithm.current_iteration + 1))
    total_time = time.time() - loop_start
    logger.info(
        f"[LBC-Loco] "
        f"{'Sequence training' if sequence_training else ('DAgger training' if dagger_training else ('Training' if training_enabled else 'Student-drive eval'))} "
        f"finished in {total_time:.1f}s, total steps={algorithm.total_steps}"
    )

    env.close()


def _lbc_step(
    env,
    agent,
    algorithm,
    obs,
    student_drive=False,
    dagger_training=False,
    student_drive_ratio=1.0,
    drive_scheduler=None,
    sensor_augmenter=None,
    force_student_mask=None,
    collect_only=False,
):
    """LBC 单步。按 student_drive 分发教师/学生驱动 env，update 返回 metrics。"""
    device = agent.device
    obs, invalid_obs = _sanitize_observation_rows(obs)
    if invalid_obs.any():
        algorithm.reset_student_hidden_states(invalid_obs)
        if sensor_augmenter is not None:
            sensor_augmenter.reset(invalid_obs)

    # 1. 选择驱动源
    if dagger_training:
        if collect_only:
            teacher_actions, student_actions, step_metrics = (
                algorithm.collect_teacher_student_step(obs)
            )
        else:
            teacher_actions, student_actions, step_metrics = (
                algorithm.update_dagger_step(obs)
            )
        use_student = (
            drive_scheduler.sample(student_drive_ratio)
            if drive_scheduler is not None
            else torch.rand(student_actions.shape[0], 1, device=device)
            < student_drive_ratio
        )
        if force_student_mask is not None:
            use_student = use_student | force_student_mask.view(-1, 1)
        actions = torch.where(use_student, student_actions, teacher_actions)
        step_metrics["student_drive_ratio"] = use_student.float().mean().item()
        step_metrics["student_action_abs"] = student_actions.abs().mean().item()
        step_metrics["student_action_max"] = student_actions.abs().max().item()
        step_metrics["teacher_action_abs"] = teacher_actions.abs().mean().item()
        disagreement = (student_actions - teacher_actions).abs().mean(dim=1)
        step_metrics["action_disagreement_mean"] = disagreement.mean().item()
        step_metrics["action_disagreement_p95"] = torch.quantile(
            disagreement, 0.95
        ).item()
        if not collect_only:
            agent.learn(list_sample_data=None)
    elif student_drive:
        # One student forward supplies both the action and metrics, so the LSTM
        # hidden state advances exactly once per environment frame.
        if collect_only:
            _teacher_actions, actions, step_metrics = (
                algorithm.collect_teacher_student_step(obs)
            )
        else:
            actions, step_metrics = algorithm.evaluate_student_step(obs)
        step_metrics["student_drive_ratio"] = 1.0
        step_metrics["student_action_abs"] = actions.abs().mean().item()
        step_metrics["student_action_max"] = actions.abs().max().item()
    else:
        if collect_only:
            actions, _student_actions, step_metrics = (
                algorithm.collect_teacher_student_step(obs)
            )
        else:
            actions = algorithm.act_teacher(obs)
            step_metrics = algorithm.update(obs)
        step_metrics["student_drive_ratio"] = 0.0
        step_metrics["teacher_action_abs"] = actions.abs().mean().item()
        if not collect_only:
            agent.learn(list_sample_data=None)
    actions_clipped = agent._postprocess_lbc_actions(actions).to(device)

    # 3. env.step
    step_data = env.step(actions_clipped)
    if step_data is None:
        raise RuntimeError("[LBC] env.step returned None")

    frame_no, next_obs, rewards, terminated, truncated, (infos, privileged_obs) = step_data
    next_obs = torch.as_tensor(next_obs).to(device)

    # 4. LSTM 隐状态管理
    dones = torch.logical_or(
        torch.as_tensor(terminated).to(device),
        torch.as_tensor(truncated).to(device),
    ).view(-1)
    rewards = torch.as_tensor(rewards, device=device, dtype=torch.float32).view(-1)
    truncated_tensor = torch.as_tensor(truncated, device=device).bool().view(-1)
    timeouts = truncated_tensor
    if isinstance(infos, dict) and "time_outs" in infos:
        timeouts = torch.as_tensor(infos["time_outs"], device=device).bool().view(-1)

    # Derive success from the environment's explicit goal-reaching signal.
    # A timeout, fall or ordinary termination must never be counted as a
    # completed task.  Different wrappers expose this either through the
    # termination manager or through info keys, so support both paths.
    success = torch.zeros_like(dones, dtype=torch.bool)
    success_signal_seen = False

    def _as_env_bool(value):
        candidate = torch.as_tensor(value, device=device)
        if candidate.numel() == 1 and dones.numel() != 1:
            candidate = candidate.expand_as(dones)
        candidate = candidate.reshape(-1)
        if candidate.numel() != dones.numel():
            return None
        return candidate.bool()

    termination_manager = _find_wrapped_attr(env, "termination_manager")
    if termination_manager is not None:
        active_terms = getattr(termination_manager, "active_terms", ())
        if "goal_reached" in active_terms:
            try:
                candidate = _as_env_bool(
                    termination_manager.get_term("goal_reached")
                )
                if candidate is not None:
                    success = candidate
                    success_signal_seen = True
            except (AttributeError, KeyError, RuntimeError, ValueError, TypeError):
                pass

    if isinstance(infos, dict):
        for key in ("success", "is_success", "goal_reached", "task_complete"):
            if key not in infos:
                continue
            candidate = _as_env_bool(infos[key])
            if candidate is not None:
                success = candidate
                success_signal_seen = True
                break

    # Success is only meaningful on the terminal transition that ended the
    # episode; stale/non-terminal goal flags cannot inflate completion rate.
    success = success & dones
    if force_student_mask is not None:
        step_metrics["pure_student_step_reward"] = rewards[
            force_student_mask
        ].mean().item()
    if dones.any():
        algorithm.reset_student_hidden_states(dones)

    if drive_scheduler is not None:
        drive_scheduler.reset(dones)
    if sensor_augmenter is not None:
        sensor_augmenter.reset(dones)
        next_obs, aug_metrics = sensor_augmenter.apply(next_obs)
        step_metrics.update(aug_metrics)

    hidden_metrics = algorithm.student_hidden_state_metrics()
    step_metrics.update(hidden_metrics)

    return next_obs, step_metrics, dones, {
        "rewards": rewards,
        "timeouts": timeouts,
        "success": success,
        "success_signal_seen": success_signal_seen,
    }
