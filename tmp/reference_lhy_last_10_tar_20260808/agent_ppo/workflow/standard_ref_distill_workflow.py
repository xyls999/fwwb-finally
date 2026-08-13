#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Standard walking teacher -> ActorCriticEncoder distillation workflow."""

from __future__ import annotations

import os
import time
from collections import deque

import torch

from agent_ppo.conf.conf import Config


def workflow(envs, agents, logger=None, monitor=None, *args, **kwargs):
    """Run supervised distillation in standard mode."""
    agent = agents[0]
    env = envs[0]

    assert getattr(agent, "is_standard_ref_distill", False), (
        "standard_ref_distill_workflow called but agent.is_standard_ref_distill is False"
    )

    stage = agent.stage
    algorithm = agent.algorithm

    usr_conf, _usr_conf_file, _is_eval, _stage = Config.load_conf(logger)
    section = stage.name
    stage_conf = usr_conf.get(section, {}) if isinstance(usr_conf, dict) else {}

    max_iterations = int(stage_conf.get("max_iterations", stage.max_iterations))
    log_interval = int(stage_conf.get("log_interval", stage.log_interval))
    save_interval = int(stage_conf.get("save_interval", stage.model_save_interval))
    save_time_interval_seconds = float(stage_conf.get("save_time_interval_seconds", 300))
    num_steps_per_env = int(stage_conf.get("num_steps_per_env", stage.num_steps_per_env))
    student_drive = bool(stage_conf.get("student_drive", False))

    override_lr = stage_conf.get("learning_rate")
    if override_lr is not None:
        override_lr = float(override_lr)
        for pg in algorithm.optimizer.param_groups:
            pg["lr"] = override_lr
        algorithm.learning_rate = override_lr
        logger.info(
            f"[StandardRefDistill] toml override learning_rate: stage.lr={stage.lr} -> {override_lr}"
        )
    lr_min = float(stage_conf.get("lr_min", getattr(stage, "lr_min", 1e-5)))

    lr_scheduler = None
    if not student_drive:
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            algorithm.optimizer,
            T_max=max_iterations,
            eta_min=lr_min,
        )

    logger.info(
        f"[StandardRefDistill] Start: max_iterations={max_iterations}, "
        f"log_interval={log_interval}, save_interval={save_interval}, "
        f"save_time_interval_seconds={save_time_interval_seconds}, "
        f"num_steps_per_env={num_steps_per_env}, student_drive={student_drive}, "
        f"lr={algorithm.optimizer.param_groups[0]['lr']:.2e}"
    )

    if not getattr(algorithm, "teacher_loaded", False):
        logger.info("[StandardRefDistill] teacher not loaded; trying packaged/local teacher")
        agent.load_model(path=None, id="1")
    if not getattr(algorithm, "teacher_loaded", False):
        raise RuntimeError("[StandardRefDistill] teacher is not loaded; cannot distill.")

    data = env.reset(usr_conf)
    if data is None:
        raise RuntimeError("[StandardRefDistill] env.reset returned None")
    obs, critic_obs = data
    obs = torch.as_tensor(obs).to(agent.device)
    critic_obs = torch.as_tensor(critic_obs).to(agent.device)

    if student_drive:
        algorithm.eval_mode()
    else:
        algorithm.train_mode()

    metric_windows = {
        "loss": deque(maxlen=log_interval),
        "action_mse": deque(maxlen=log_interval),
        "value_mse": deque(maxlen=log_interval),
        "action_l2": deque(maxlen=log_interval),
        "value_l1": deque(maxlen=log_interval),
        "grad_norm": deque(maxlen=log_interval),
        "latent_std": deque(maxlen=log_interval),
        "latent_norm": deque(maxlen=log_interval),
    }

    loop_start = time.time()
    episode_cnt = 0
    next_save_step = save_interval
    next_save_time = loop_start + save_time_interval_seconds if save_time_interval_seconds > 0 else None

    for iteration in range(max_iterations):
        algorithm.current_iteration = iteration
        iter_start = time.time()

        for _step in range(num_steps_per_env):
            obs, critic_obs, step_metrics = _distill_step(
                env, agent, algorithm, obs, critic_obs, student_drive=student_drive
            )
            episode_cnt += int(step_metrics.pop("done_count", 0))
            for key, window in metric_windows.items():
                if key in step_metrics:
                    window.append(step_metrics[key])

            if (
                not student_drive
                and save_interval > 0
                and int(algorithm.total_steps) >= next_save_step
            ):
                save_id = str(int(algorithm.total_steps))
                logger.info(
                    f"[StandardRefDistill] force save by distill step: "
                    f"step={save_id}, iteration={iteration + 1}"
                )
                agent.save_model(id=save_id)
                next_save_step += save_interval

            if (
                not student_drive
                and next_save_time is not None
                and time.time() >= next_save_time
            ):
                save_id = str(int(algorithm.total_steps))
                logger.info(
                    f"[StandardRefDistill] force save by wall-clock time: "
                    f"step={save_id}, elapsed={time.time() - loop_start:.1f}s"
                )
                agent.save_model(id=save_id)
                while next_save_time is not None and time.time() >= next_save_time:
                    next_save_time += save_time_interval_seconds

        if lr_scheduler is not None:
            lr_scheduler.step()

        if (iteration + 1) % log_interval == 0 or iteration == 0:
            def _avg(buf):
                return sum(buf) / max(1, len(buf))

            cur_lr = algorithm.optimizer.param_groups[0]["lr"]
            logger.info(
                f"[StandardRefDistill] iter={iteration+1}/{max_iterations} "
                f"loss={_avg(metric_windows['loss']):.6f} "
                f"act_mse={_avg(metric_windows['action_mse']):.6f} "
                f"act_l2={_avg(metric_windows['action_l2']):.4f} "
                f"val_mse={_avg(metric_windows['value_mse']):.6f} "
                f"latent_std={_avg(metric_windows['latent_std']):.4f} "
                f"latent_norm={_avg(metric_windows['latent_norm']):.4f} "
                f"grad={_avg(metric_windows['grad_norm']):.3f} "
                f"lr={cur_lr:.2e} steps={algorithm.total_steps} "
                f"iter_time={time.time() - iter_start:.2f}s"
            )
            if monitor is not None:
                try:
                    total_steps = int(algorithm.total_steps)
                    total_env_steps = int(total_steps * agent.num_envs)
                    monitor.put_data(
                        {
                            os.getpid(): {
                                # Dashboard-compatible counters. This workflow does
                                # supervised distillation directly, so the platform's
                                # PPO predict/sample/learn counters would otherwise
                                # stay at zero even while training is active.
                                "iteration": iteration + 1,
                                "episode_cnt": episode_cnt,
                                "total_steps": total_steps,
                                "train_step": total_steps,
                                "train_steps": total_steps,
                                "env_step": total_env_steps,
                                "env_steps": total_env_steps,
                                "predict_count": total_steps,
                                "predict_cnt": total_steps,
                                "sample_count": total_steps,
                                "sample_cnt": total_steps,
                                "sample_recv_count": total_steps,
                                "sample_recv_cnt": total_steps,
                                "sample_produce_consume_ratio": 1.0,
                                "model_load_count": 1,
                                "model_load_cnt": 1,
                                "model_save_count": max(0, (iteration + 1) // max(1, save_interval)),
                                "model_save_cnt": max(0, (iteration + 1) // max(1, save_interval)),
                                "loss": _avg(metric_windows["loss"]),
                                "action_mse": _avg(metric_windows["action_mse"]),
                                "value_mse": _avg(metric_windows["value_mse"]),
                                "latent_std": _avg(metric_windows["latent_std"]),
                                "latent_norm": _avg(metric_windows["latent_norm"]),
                                "grad_norm": _avg(metric_windows["grad_norm"]),
                            }
                        }
                    )
                except Exception as exc:
                    logger.warning(f"[StandardRefDistill] monitor.put_data failed: {exc}")

    if not student_drive:
        agent.save_model(id=str(int(algorithm.total_steps)))
    logger.info(
        f"[StandardRefDistill] finished in {time.time() - loop_start:.1f}s, "
        f"total steps={algorithm.total_steps}"
    )
    env.close()


def _distill_step(env, agent, algorithm, obs, critic_obs, student_drive=False):
    device = agent.device
    with torch.no_grad():
        if student_drive:
            actions = algorithm.act_student(obs)
        else:
            actions = algorithm.act_teacher(obs)
    actions_clipped = torch.clip(actions, -6.0, 6.0).to(device)

    if student_drive:
        step_metrics = {
            "loss": 0.0,
            "action_mse": 0.0,
            "value_mse": 0.0,
            "action_l2": 0.0,
            "value_l1": 0.0,
            "grad_norm": 0.0,
            "latent_std": 0.0,
            "latent_norm": 0.0,
        }
    else:
        step_metrics = algorithm.update(obs, critic_obs)

    step_data = env.step(actions_clipped)
    if step_data is None:
        raise RuntimeError("[StandardRefDistill] env.step returned None")

    _frame_no, next_obs, _rewards, _terminated, _truncated, (_infos, next_critic_obs) = step_data
    next_obs = torch.as_tensor(next_obs).to(device)
    next_critic_obs = torch.as_tensor(next_critic_obs).to(device)
    terminated = torch.as_tensor(_terminated, device=device)
    truncated = torch.as_tensor(_truncated, device=device)
    step_metrics["done_count"] = int(torch.logical_or(terminated, truncated).sum().item())
    return next_obs, next_critic_obs, step_metrics
