#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Train depth -> 16x16 scan using the simulator scan as supervision."""

from __future__ import annotations

import os
import time
from collections import defaultdict, deque

import torch

from agent_ppo.conf.conf import Config


def workflow(envs, agents, logger=None, monitor=None, *args, **kwargs):
    agent = agents[0]
    env = envs[0]
    algorithm = agent.algorithm
    stage = agent.stage

    if not getattr(agent, "is_depth_scan", False):
        raise RuntimeError("Depth-scan workflow called for the wrong stage.")
    if not algorithm.teacher_loaded:
        raise RuntimeError(
            "Provincial teacher is not loaded. Enable official preload and "
            "select model.ckpt-10175.pkl."
        )

    usr_conf, _conf_file, _is_eval, _stage = Config.load_conf(logger)
    stage_conf = usr_conf.get(stage.name, {}) if isinstance(usr_conf, dict) else {}
    max_iterations = int(stage_conf.get("max_iterations", stage.max_iterations))
    num_steps = int(stage_conf.get("num_steps_per_env", stage.num_steps_per_env))
    log_interval = int(stage_conf.get("log_interval", stage.log_interval))
    monitor_interval = int(
        stage_conf.get("monitor_interval", stage.monitor_interval)
    )
    save_interval = int(
        stage_conf.get("save_interval", stage.model_save_interval)
    )
    save_first_iteration = bool(
        stage_conf.get("save_first_iteration", True)
    )
    student_drive_after = int(
        stage_conf.get("student_drive_after", stage.student_drive_after)
    )

    learning_rate = float(stage_conf.get("learning_rate", stage.lr))
    for group in algorithm.optimizer.param_groups:
        group["lr"] = learning_rate
    algorithm.learning_rate = learning_rate
    algorithm.scan_loss_weight = float(
        stage_conf.get("scan_loss_weight", stage.scan_loss_weight)
    )
    algorithm.action_loss_weight = float(
        stage_conf.get("action_loss_weight", stage.action_loss_weight)
    )

    data = env.reset(usr_conf)
    if data is None:
        raise RuntimeError("env.reset returned None")
    obs, _critic_obs = data
    obs = torch.as_tensor(obs).to(agent.device)

    algorithm.train_mode()
    window_size = max(1, log_interval * num_steps)
    windows = defaultdict(lambda: deque(maxlen=window_size))
    started = time.time()
    last_saved = None
    logger.info(
        f"[DepthScan] save_first_iteration={save_first_iteration}, "
        f"save_interval={save_interval}, monitor_interval={monitor_interval}, "
        f"output=model.ckpt-{{id}}.pkl"
    )

    for iteration in range(max_iterations):
        algorithm.current_iteration = iteration
        drive_student = (
            student_drive_after >= 0 and iteration >= student_drive_after
        )

        for _step in range(num_steps):
            actions = (
                algorithm.act_student(obs)
                if drive_student
                else algorithm.act_teacher(obs)
            )
            metrics = algorithm.update(obs)
            for key, value in metrics.items():
                windows[key].append(value)

            step_data = env.step(torch.clip(actions, -6.0, 6.0))
            if step_data is None:
                raise RuntimeError("env.step returned None")
            (
                _frame_no,
                next_obs,
                rewards,
                _terminated,
                _truncated,
                _extra,
            ) = step_data
            obs = torch.as_tensor(next_obs).to(agent.device)
            windows["reward_mean"].append(
                float(torch.as_tensor(rewards).float().mean().item())
            )

        log_due = iteration == 0 or (iteration + 1) % log_interval == 0
        monitor_due = (
            iteration == 0
            or (monitor_interval > 0 and (iteration + 1) % monitor_interval == 0)
        )
        if log_due or monitor_due:
            averages = {
                key: sum(values) / max(1, len(values))
                for key, values in windows.items()
            }
        if log_due:
            logger.info(
                f"[DepthScan] iter={iteration + 1}/{max_iterations} "
                f"student_drive={drive_student} "
                f"reward={averages.get('reward_mean', 0.0):.4f} "
                f"loss={averages.get('loss', 0.0):.6f} "
                f"scan_mse={averages.get('scan_mse', 0.0):.6f} "
                f"scan_l1={averages.get('scan_l1', 0.0):.6f} "
                f"action_mse={averages.get('action_mse', 0.0):.6f} "
                f"action_cos={averages.get('action_cos', 0.0):.4f}"
            )
        if monitor_due and monitor is not None:
            try:
                reward_mean = averages.get("reward_mean", 0.0)
                monitor_data = {
                    "iteration": iteration + 1,
                    "student_drive": int(drive_student),
                    "reward_mean": reward_mean,
                    "distill_loss": averages.get("loss", 0.0),
                    "scan_mse": averages.get("scan_mse", 0.0),
                    "scan_l1": averages.get("scan_l1", 0.0),
                    "scan_cos": averages.get("scan_cos", 0.0),
                    "action_mse": averages.get("action_mse", 0.0),
                    "action_cos": averages.get("action_cos", 0.0),
                    "grad_norm": averages.get("grad_norm", 0.0),
                    "total_steps": algorithm.total_steps,
                }
                if drive_student:
                    monitor_data["student_reward_mean"] = reward_mean
                else:
                    monitor_data["teacher_reward_mean"] = reward_mean
                monitor.put_data(
                    {os.getpid(): monitor_data}
                )
            except Exception as exc:
                logger.warning(f"[DepthScan] monitor report failed: {exc}")

        should_save = (
            save_first_iteration and iteration == 0
        ) or (
            save_interval > 0 and (iteration + 1) % save_interval == 0
        )
        if should_save:
            last_saved = iteration + 1
            agent.save_model(id=str(last_saved))

    if last_saved != max_iterations:
        agent.save_model(id=str(max_iterations))
    logger.info(
        f"[DepthScan] finished in {time.time() - started:.1f}s, "
        f"total_steps={algorithm.total_steps}"
    )
    env.close()
