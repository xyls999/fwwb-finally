#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
"""Stage-1 behavior/value distillation workflow."""

from __future__ import annotations

import time
from collections import defaultdict, deque

import torch

from agent_ppo.conf.conf import Config


def workflow(envs, agents, logger=None, monitor=None, *args, **kwargs):
    agent = agents[0]
    env = envs[0]
    algorithm = agent.algorithm
    stage = agent.stage

    assert getattr(agent, "is_behavior_distill", False)
    if not getattr(algorithm, "teacher_loaded", False):
        raise RuntimeError(
            "[BehaviorDistill] provincial teacher is not loaded; "
            "check agent_ppo/ckpt/model.ckpt-10175.pkl or preload settings"
        )

    usr_conf, _usr_conf_file, _is_eval, _stage = Config.load_conf(logger)
    stage_conf = usr_conf.get(stage.name, {}) if isinstance(usr_conf, dict) else {}

    max_iterations = int(stage_conf.get("max_iterations", stage.max_iterations))
    num_steps_per_env = int(
        stage_conf.get("num_steps_per_env", stage.num_steps_per_env)
    )
    log_interval = int(stage_conf.get("log_interval", stage.log_interval))
    save_interval = int(
        stage_conf.get("save_interval", stage.model_save_interval)
    )
    student_drive = bool(stage_conf.get("student_drive", False))
    teacher_warmup_iterations = int(
        stage_conf.get("teacher_warmup_iterations", 0)
    )

    learning_rate = stage_conf.get("learning_rate")
    if learning_rate is not None:
        learning_rate = float(learning_rate)
        for group in algorithm.optimizer.param_groups:
            group["lr"] = learning_rate
        algorithm.learning_rate = learning_rate

    algorithm.action_loss_weight = float(
        stage_conf.get("action_loss_weight", algorithm.action_loss_weight)
    )
    algorithm.value_loss_weight = float(
        stage_conf.get("value_loss_weight", algorithm.value_loss_weight)
    )

    data = env.reset(usr_conf)
    if data is None:
        raise RuntimeError("[BehaviorDistill] env.reset returned None")
    obs, critic_obs = data
    obs = torch.as_tensor(obs).to(agent.device)
    critic_obs = torch.as_tensor(
        critic_obs if critic_obs is not None else obs
    ).to(agent.device)

    algorithm.train_mode()
    metric_windows = defaultdict(lambda: deque(maxlen=max(1, log_interval)))
    start_time = time.time()

    for iteration in range(max_iterations):
        algorithm.current_iteration = iteration
        drive_student = student_drive and iteration >= teacher_warmup_iterations

        for _step in range(num_steps_per_env):
            actions = (
                algorithm.act_student(obs)
                if drive_student
                else algorithm.act_teacher(obs)
            )
            metrics = algorithm.update(obs, critic_obs)
            for key, value in metrics.items():
                metric_windows[key].append(value)

            step_data = env.step(torch.clip(actions, -6.0, 6.0))
            if step_data is None:
                raise RuntimeError("[BehaviorDistill] env.step returned None")
            _frame_no, next_obs, _rewards, _terminated, _truncated, extra = step_data
            _infos, privileged_obs = extra
            obs = torch.as_tensor(next_obs).to(agent.device)
            critic_obs = torch.as_tensor(
                privileged_obs if privileged_obs is not None else next_obs
            ).to(agent.device)

        if iteration == 0 or (iteration + 1) % log_interval == 0:
            averages = {
                key: sum(values) / max(1, len(values))
                for key, values in metric_windows.items()
            }
            logger.info(
                f"[BehaviorDistill] iter={iteration + 1}/{max_iterations} "
                f"student_drive={drive_student} "
                f"loss={averages.get('loss', 0.0):.6f} "
                f"action_mse={averages.get('action_mse', 0.0):.6f} "
                f"value_mse={averages.get('value_mse', 0.0):.6f} "
                f"action_cos={averages.get('action_cos', 0.0):.4f} "
                f"grad={averages.get('grad_norm', 0.0):.3f}"
            )

        if save_interval > 0 and (iteration + 1) % save_interval == 0:
            agent.save_model(id=str(iteration + 1))

    agent.save_model(id=str(max_iterations))
    logger.info(
        f"[BehaviorDistill] finished in {time.time() - start_time:.1f}s, "
        f"total_steps={algorithm.total_steps}"
    )
    env.close()
