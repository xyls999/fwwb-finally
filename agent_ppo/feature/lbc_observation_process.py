# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
LBCObservationProcess — LBC 蒸馏阶段的 policy observation processor。

obs layout:
    standard: [proprio(45) | height_scan(256) | depth(57600)] = 57901 D
    track:    [proprio(45) | height_scan(256) | UWB goal(3) | depth(57600)] = 57904 D

  - proprio       → 直接喂 teacher_actor
  - height_scan   → teacher_encoder → loco_latent_T   (监督 target)
  - UWB goal      → 原样传给 TrackNav teacher_actor
  - depth         → student VisionEncoder → loco_latent_S

切分逻辑见 AlgorithmLBC._split_obs。
"""

from tools.base_env.observation_process import ObservationProcess

from agent_ppo.conf.conf import Config
from agent_ppo.feature.goal_features import build_track_goal_features
from agent_ppo.feature import nav_observation_utils


class LBCObservationProcess(ObservationProcess):
    """LBC 蒸馏阶段专用 policy 观测。"""

    target_group = "policy"

    def process(self):
        # default_observation() = [proprio | height_scan] by Isaac Lab ObsCfg
        obs = self.default_observation()
        goal_dim = getattr(Config.CURRENT, "num_goal_obs", 0)
        if goal_dim > 0:
            if hasattr(self, "goal_position_in_robot_frame"):
                self.goal_position_in_robot_frame()
            goal = build_track_goal_features(self.env, goal_dim)
            obs = self.concatenate_terms(obs, goal)
        depth = nav_observation_utils.depth_camera_image(self.env)   # (N, 57600)
        return self.concatenate_terms(obs, depth)
