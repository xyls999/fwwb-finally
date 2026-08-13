# -*- coding: UTF-8 -*-
###########################################################################
# Copyright  1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
RewardProcess  PPO locomotion and pure-RL maze navigation rewards.

The locomotion terms keep the pretrained gait stable.  The navigation terms
shape target-facing progress, completion, wall avoidance, and a very small
goal-directed exploration signal without using a hand-written planner.
"""

import torch

from tools.base_env.base_reward import RewardProcessBase


class RewardProcess(RewardProcessBase):

    def _tracking_command(self, command_name: str = "base_velocity"):
        return self.env.command_manager.get_command(command_name)

    def _terrain_difficulty(self) -> torch.Tensor:
        """Return a normalized per-environment Track difficulty in [0, 1].

        Track generators are not consistent about whether the L0-L9 row is
        exposed as ``terrain_levels`` or ``terrain_types``.  Prefer the tensor
        that actually varies so high-stair shaping works on both platform
        variants, and fall back to zero without making reset fragile.
        """
        terrain = getattr(getattr(self.env, "scene", None), "terrain", None)
        candidates = (
            getattr(terrain, "terrain_levels", None),
            getattr(terrain, "terrain_types", None),
        )
        fallback = None
        for value in candidates:
            if not isinstance(value, torch.Tensor) or value.numel() != self.env.num_envs:
                continue
            level = value.to(device=self.env.device).reshape(-1).float()
            fallback = level if fallback is None else fallback
            if bool((level.max() > level.min()).item()) or bool((level.max() > 0).item()):
                return torch.clamp(level, 0.0, 9.0) / 9.0
        if fallback is not None:
            return torch.clamp(fallback, 0.0, 9.0) / 9.0
        return torch.zeros(self.env.num_envs, device=self.env.device)

    @staticmethod
    def _quat_to_roll_pitch(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract roll and pitch from WXYZ quaternions, matching BaseScorer."""
        w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]

        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        roll = torch.atan2(sinr_cosp, cosr_cosp)

        sinp = 2.0 * (w * y - z * x)
        sinp = torch.clamp(sinp, -1.0, 1.0)
        pitch = torch.asin(sinp)
        return roll, pitch

    # -----------------------------------------------------------------------
    # Locomotion quality rewards
    # -----------------------------------------------------------------------

    def _reward_track_lin_vel_xy(self, std: float = 0.25, command_name: str = "base_velocity"):
        asset = self._get_robot_asset()
        cmd = self._tracking_command(command_name)
        error = cmd[:, :2] - asset.data.root_lin_vel_b[:, :2]
        return torch.exp(-torch.sum(torch.square(error), dim=1) / max(std * std, 1e-6))

    def _reward_flat_speed_lag(
        self,
        command_name: str = "base_velocity",
        deadband: float = 0.02,
        max_lag: float = 0.20,
        min_command: float = 0.10,
    ):
        """Penalize sluggish flat-ground response without rewarding overspeed.

        The stair gate removes this pressure near risers, where a deliberate
        foothold is preferable to charging forward.  On flat terrain this term
        teaches the policy to retain commanded speed despite actuator lag.
        """
        asset = self._get_robot_asset()
        cmd_vx = self._tracking_command(command_name)[:, 0]
        actual_vx = asset.data.root_lin_vel_b[:, 0]
        lag = torch.clamp(cmd_vx - actual_vx - float(deadband), min=0.0, max=float(max_lag))
        flat_gate = 1.0 - self._stair_context_gate()
        return flat_gate * (cmd_vx > float(min_command)).float() * torch.square(
            lag / max(float(max_lag), 1.0e-6)
        )

    def _reward_command_relative_overspeed(
        self,
        command_name: str = "base_velocity",
        deadband: float = 0.04,
        scale: float = 0.15,
        max_penalty: float = 4.0,
    ):
        """Penalize forward speed above the current command, including zero.

        A fixed absolute limit does not constrain a 0.20 m/s stair command when
        the policy runs at 0.55 m/s. Normalizing by ``command + scale`` keeps
        the cost smooth across stop, recovery, stair, and flat commands while
        remaining bounded under simulator impulses.
        """
        asset = self._get_robot_asset()
        command_vx = torch.clamp(
            self._tracking_command(command_name)[:, 0],
            min=0.0,
        )
        actual_vx = torch.clamp(asset.data.root_lin_vel_b[:, 0], min=0.0)
        excess = torch.relu(actual_vx - command_vx - float(deadband))
        relative = excess / torch.clamp(command_vx + float(scale), min=1.0e-6)
        # Rational saturation keeps a useful gradient after the first speed
        # violation instead of hard-clipping most zero-command impulses.
        relative_sq = torch.square(relative)
        return float(max_penalty) * relative_sq / (1.0 + relative_sq)

    def _reward_command_speed_advantage(
        self,
        command_name: str = "base_velocity",
        deadband: float = 0.03,
        surplus_scale: float = 0.35,
        lag_scale: float = 0.35,
        max_surplus: float = 0.60,
        max_lag: float = 0.60,
        lag_penalty_scale: float = 1.0,
        min_command: float = 0.10,
    ):
        """Signed forward-speed reward around the published command.

        If actual vx is below commanded vx, this returns a negative penalty.
        If actual vx is above commanded vx, this returns a positive reward that
        grows with surplus speed, with a cap to avoid overwhelming posture.
        """
        asset = self._get_robot_asset()
        cmd_vx = self._tracking_command(command_name)[:, 0]
        actual_vx = asset.data.root_lin_vel_b[:, 0]

        surplus = actual_vx - cmd_vx
        faster = torch.clamp(surplus - deadband, min=0.0, max=max_surplus) / max(surplus_scale, 1e-6)
        slower = torch.clamp(-surplus - deadband, min=0.0, max=max_lag) / max(lag_scale, 1e-6)
        active = cmd_vx > min_command
        return active.float() * (faster - lag_penalty_scale * slower)

    def _reward_track_ang_vel_z(self, std: float = 0.25, command_name: str = "base_velocity"):
        asset = self._get_robot_asset()
        cmd = self._tracking_command(command_name)
        error = cmd[:, 2] - asset.data.root_ang_vel_b[:, 2]
        return torch.exp(-torch.square(error / max(std, 1e-6)))

    def _reward_feet_air_time(self, command_name: str = "base_velocity", threshold: float = 0.5):
        """Reward long steps (feet air time above threshold when moving).


        Ref: Rudin et al., "Learning to Walk in Minutes", RSS 2022 (legged_gym).
        """
        sensor_cfg = self._get_foot_sensor_cfg()
        contact_sensor = self.env.scene.sensors[sensor_cfg.name]
        if contact_sensor.cfg.track_air_time is False:
            raise RuntimeError("Activate ContactSensor's track_air_time!")
        first_contact = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids] == 0.0
        last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
        reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
        is_moving = torch.norm(self._tracking_command(command_name)[:, :2], dim=1) > 0.1
        return reward * is_moving.float()

    def _reward_feet_clearance(
        self,
        command_name: str = "base_velocity",
        target_height: float = 0.08,
        std: float = 0.05,
        terrain_height_scale: float = 0.6,
        max_terrain_extra_height: float = 0.08,
        speed_height_scale: float = 0.01,
        body_y_start: int = 5,
        body_y_end: int = 11,
        near_x_start: int = 2,
        near_x_end: int = 10,
        delta_quantile: float = 0.85,
        high_difficulty_boost: float = 0.0,
        boost_start_level: float = 6.0,
        stair_context_boost: float = 0.0,
        front_foot_boost: float = 0.0,
    ):
        """Reward terrain-aware swing-foot clearance to reduce stair-edge tripping.

        Active only for moving commands and swing feet. The Gaussian target keeps
        the reward bounded: it encourages enough clearance to step over edges,
        but does not reward unnecessarily high, energy-wasting leg lifts.

        The dynamic target is based on local adjacent height-scan deltas, not a
        full-window max-min range, so several stair levels in the scan window are
        less likely to be accumulated into one exaggerated step height.
        """
        sensor_cfg = self._get_foot_sensor_cfg()
        asset_cfg = self._get_foot_asset_cfg()
        contact_sensor = self.env.scene.sensors[sensor_cfg.name]
        asset = self.env.scene[asset_cfg.name]

        # Current force exposes lift-off immediately; a history maximum keeps a
        # lifted foot marked as contacting during the crucial early swing.
        contact_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1)
        swing = contact_forces <= 1.0
        # Clearance must be measured from the support surface, not from the
        # robot base.  The old ``foot_z - root_z`` value is normally negative
        # (roughly -0.3 m on Go2), so a positive 0.1 m target was practically
        # unreachable and the reward stayed near zero.  The highest contacting
        # foot is a conservative local support-plane estimate at stair
        # transitions and does not require privileged terrain coordinates.
        foot_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]
        neg_inf = torch.full_like(foot_z, -torch.inf)
        support_z = torch.where(~swing, foot_z, neg_inf).max(dim=1).values
        no_support = ~torch.isfinite(support_z)
        support_z = torch.where(no_support, foot_z.max(dim=1).values, support_z)
        foot_height = foot_z - support_z.unsqueeze(1)
        command = self._tracking_command(command_name)
        command_speed = torch.norm(command[:, :2], dim=1)

        terrain_extra = torch.zeros(self.env.num_envs, device=self.env.device)
        height_scanner = self.env.scene.sensors.get("height_scanner")
        if height_scanner is not None:
            scan = height_scanner.data.pos_w[:, 2:3] - height_scanner.data.ray_hits_w[..., 2]
            grid = scan.view(self.env.num_envs, 16, 16)
            forward_window = grid[:, body_y_start:body_y_end, near_x_start:near_x_end]
            if forward_window.shape[-1] > 1 and forward_window.shape[1] > 0:
                step_deltas = torch.abs(forward_window[:, :, 1:] - forward_window[:, :, :-1]).flatten(1)
                local_step = torch.quantile(step_deltas, delta_quantile, dim=1)
                terrain_extra = torch.clamp(
                    terrain_height_scale * local_step,
                    0.0,
                    max_terrain_extra_height,
                )

        speed_extra = speed_height_scale * torch.clamp(command_speed, 0.0, 1.0)
        dynamic_target_height = target_height + terrain_extra + speed_extra
        # A one-sided saturated score keeps a useful gradient throughout the
        # clearance range and stops paying once the target is reached.  The old
        # Gaussian was almost flat at zero exactly when a foot was far below
        # the stair target, which made recovery from toe strikes difficult.
        target = torch.clamp(dynamic_target_height.unsqueeze(1), min=max(std, 1e-3))
        clearance_reward = torch.clamp(foot_height / target, min=0.0, max=1.0)
        is_moving = command_speed > 0.1
        # On a riser the front pair must establish support before the rear
        # pair can push the trunk upward.  Weight feet by their base-yaw-frame
        # x position instead of relying on a model-specific body-id order.
        root_xy = asset.data.root_pos_w[:, :2].unsqueeze(1)
        foot_delta_xy = asset.data.body_pos_w[:, asset_cfg.body_ids, :2] - root_xy
        quat = asset.data.root_quat_w
        w, x, y, z = quat.unbind(dim=1)
        cos_yaw = 1.0 - 2.0 * (y.square() + z.square())
        sin_yaw = 2.0 * (w * z + x * y)
        foot_x_body = (
            cos_yaw.unsqueeze(1) * foot_delta_xy[..., 0]
            + sin_yaw.unsqueeze(1) * foot_delta_xy[..., 1]
        )
        front_foot = (foot_x_body > 0.0).float()
        stair_gate = self._stair_context_gate().unsqueeze(1)
        foot_weight = 1.0 + stair_gate * (
            float(stair_context_boost) + float(front_foot_boost) * front_foot
        )
        reward = (
            torch.sum(clearance_reward * swing.float() * foot_weight, dim=1)
            * is_moving.float()
            / max(len(asset_cfg.body_ids), 1)
        )
        difficulty = self._terrain_difficulty()
        boost_gate = torch.clamp(
            (difficulty * 9.0 - float(boost_start_level))
            / max(9.0 - float(boost_start_level), 1.0),
            0.0,
            1.0,
        )
        return reward * (1.0 + float(high_difficulty_boost) * boost_gate)

    def _reward_feet_swing_forward(
        self,
        command_name: str = "base_velocity",
        target_forward: float = 0.10,
        std: float = 0.08,
        min_command: float = 0.10,
        high_difficulty_boost: float = 0.0,
        boost_start_level: float = 6.0,
        stair_context_boost: float = 0.0,
        front_foot_boost: float = 0.0,
    ):
        """Reward swing feet moving forward enough to follow the body on stairs.

        This complements feet_clearance: clearance helps the foot avoid stair
        edges vertically, while this term encourages the swing footespecially
        the rear feetto reach forward instead of taking a short high step that
        still lands on the stair edge.
        """
        sensor_cfg = self._get_foot_sensor_cfg()
        asset_cfg = self._get_foot_asset_cfg()
        contact_sensor = self.env.scene.sensors[sensor_cfg.name]
        asset = self.env.scene[asset_cfg.name]

        contact_forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1)
        swing = contact_forces <= 1.0
        # Reward actual forward swing relative to the trunk.  Absolute foot x
        # rewarded front feet even while stationary and disadvantaged rear feet.
        foot_rel_vel_w = (
            asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
            - asset.data.root_lin_vel_w[:, :2].unsqueeze(1)
        )
        quat = asset.data.root_quat_w
        w, x, y, z = quat.unbind(dim=1)
        cos_yaw = 1.0 - 2.0 * (y.square() + z.square())
        sin_yaw = 2.0 * (w * z + x * y)
        # World displacement rotated into the base-yaw frame.  Using world-x
        # made this reward change meaning whenever the robot turned.
        foot_forward_speed = (
            cos_yaw.unsqueeze(1) * foot_rel_vel_w[..., 0]
            + sin_yaw.unsqueeze(1) * foot_rel_vel_w[..., 1]
        )
        forward_reward = torch.clamp(
            foot_forward_speed / max(float(target_forward), 1.0e-3), min=0.0, max=1.0
        )

        command = self._tracking_command(command_name)
        has_forward_command = command[:, 0] > min_command
        foot_delta_xy = (
            asset.data.body_pos_w[:, asset_cfg.body_ids, :2]
            - asset.data.root_pos_w[:, :2].unsqueeze(1)
        )
        foot_x_body = (
            cos_yaw.unsqueeze(1) * foot_delta_xy[..., 0]
            + sin_yaw.unsqueeze(1) * foot_delta_xy[..., 1]
        )
        front_foot = (foot_x_body > 0.0).float()
        stair_gate = self._stair_context_gate().unsqueeze(1)
        foot_weight = 1.0 + stair_gate * (
            float(stair_context_boost) + float(front_foot_boost) * front_foot
        )
        reward = (
            torch.sum(forward_reward * swing.float() * foot_weight, dim=1)
            * has_forward_command.float()
            / max(len(asset_cfg.body_ids), 1)
        )
        difficulty = self._terrain_difficulty()
        boost_gate = torch.clamp(
            (difficulty * 9.0 - float(boost_start_level))
            / max(9.0 - float(boost_start_level), 1.0),
            0.0,
            1.0,
        )
        return reward * (1.0 + float(high_difficulty_boost) * boost_gate)

    def _reward_feet_slide(self):
        """Penalize feet sliding on the ground (velocity while in contact).


         net_forces_w_history  3D  +  max
        Ref: Miki et al., Science Robotics 2022.
        """
        sensor_cfg = self._get_foot_sensor_cfg()
        asset_cfg = self._get_foot_asset_cfg()
        contact_sensor = self.env.scene.sensors[sensor_cfg.name]
        asset = self.env.scene[asset_cfg.name]
        contacts = (
            contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
        )
        body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
        return torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)

    def _reward_joint_position_penalty(
        self,
        stand_still_scale: float = 5.0,
        velocity_threshold: float = 0.1,
        cmd_threshold: float = 0.1,
        ang_cmd_threshold: float = 0.2,
    ):
        """Penalize joint position deviation from default pose.


        Ref: Kumar et al., "RMA: Rapid Motor Adaptation", RSS 2021.

        Bug fix: original code used `cmd > 0.0` (exact-zero check).
        Since velocity commands are sampled from continuous distributions, the
        probability of all three components being EXACTLY 0.0 simultaneously is
        essentially zero  stand_still_scale never fired in practice.
        Fixed to use `cmd > cmd_threshold` (default 0.1 m/s equivalent) so the
        scale activates whenever the robot is genuinely commanded to stand still.

         `cmd > 0.0`
         0 stand_still_scale
         `cmd > cmd_threshold` 0.1

        Args:
            stand_still_scale: Penalty multiplier when standing still (cmd  0).
                               cmd  0
            velocity_threshold: Body velocity threshold to confirm robot is not moving (m/s).
                                 (m/s)
            cmd_threshold: Command norm threshold below which robot is "standing still" (m/s).
                            (m/s)
            ang_cmd_threshold: Yaw-rate command threshold below which robot is treated as not turning.

        """
        asset = self._get_robot_asset()
        cmd = self._tracking_command("base_velocity")
        cmd_xy = torch.linalg.norm(cmd[:, :2], dim=1)
        cmd_yaw = torch.abs(cmd[:, 2])
        body_vel = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
        deviation = torch.linalg.norm(asset.data.joint_pos - asset.data.default_joint_pos, dim=1)
        is_moving = torch.logical_or(
            torch.logical_or(cmd_xy > cmd_threshold, cmd_yaw > ang_cmd_threshold),
            body_vel > velocity_threshold,
        )
        return torch.where(
            is_moving,
            deviation,
            stand_still_scale * deviation,
        )

    def _reward_stand_still_motion(
        self,
        command_name: str = "base_velocity",
        lin_cmd_threshold: float = 0.15,
        ang_cmd_threshold: float = 0.2,
        vertical_vel_scale: float = 0.5,
        ang_vel_scale: float = 0.5,
        joint_vel_scale: float = 0.1,
    ):
        """Penalize body oscillation and leg fidgeting under near-zero commands.

         0
        /
        pitch/roll

        Args:
            lin_cmd_threshold: Near-zero threshold for XY linear command norm (m/s).
            ang_cmd_threshold: Near-zero threshold for yaw command magnitude (rad/s).
            vertical_vel_scale: Weight for vertical body velocity in the penalty.
            ang_vel_scale: Weight for pitch/roll angular velocity in the penalty.
            joint_vel_scale: Weight for mean absolute joint velocity in the penalty.
        """
        asset = self._get_robot_asset()
        cmd = self._tracking_command(command_name)

        near_zero_cmd = (
            torch.linalg.norm(cmd[:, :2], dim=1) < lin_cmd_threshold
        ) & (
            torch.abs(cmd[:, 2]) < ang_cmd_threshold
        )

        base_lin_vel = asset.data.root_lin_vel_b
        base_ang_vel = asset.data.root_ang_vel_b
        mean_abs_joint_vel = torch.mean(torch.abs(asset.data.joint_vel), dim=1)

        motion_penalty = (
            torch.linalg.norm(base_lin_vel[:, :2], dim=1)
            + vertical_vel_scale * torch.abs(base_lin_vel[:, 2])
            + ang_vel_scale * torch.linalg.norm(base_ang_vel[:, :2], dim=1)
            + joint_vel_scale * mean_abs_joint_vel
        )
        return near_zero_cmd.float() * motion_penalty

    def _reward_commanded_still_penalty(
        self,
        command_name: str = "base_velocity",
        cmd_threshold: float = 0.20,
        still_speed_threshold: float = 0.08,
    ):
        """Penalize staying nearly still when an XY velocity command is present."""
        asset = self._get_robot_asset()
        cmd = self._tracking_command(command_name)
        cmd_speed = torch.linalg.norm(cmd[:, :2], dim=1)
        body_speed = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1)

        commanded_to_move = cmd_speed > cmd_threshold
        stillness = torch.clamp(
            (still_speed_threshold - body_speed) / max(still_speed_threshold, 1e-6),
            min=0.0,
            max=1.0,
        )
        return commanded_to_move.float() * stillness

    def _reward_score_guidance(
        self,
        command_name: str = "base_velocity",
        min_command: float = 0.15,
        tracking_std: float = 0.35,
        posture_std: float = 0.25,
        power_scale: float = 35.0,
        posture_weight: float = 0.6,
    ):
        """Small bounded bonus aligned with time, posture, and energy scores.

        The tracking gate prevents the policy from earning the posture/energy bonus
        by standing still when it has a movement command.
        """
        asset = self._get_robot_asset()
        cmd = self._tracking_command(command_name)

        cmd_xy = cmd[:, :2]
        actual_xy = asset.data.root_lin_vel_b[:, :2]
        cmd_speed = torch.linalg.norm(cmd_xy, dim=1)
        moving_cmd = cmd_speed > min_command

        vel_error = torch.sum(torch.square(cmd_xy - actual_xy), dim=1)
        tracking_score = torch.exp(-vel_error / max(tracking_std * tracking_std, 1e-6))

        roll, pitch = self._quat_to_roll_pitch(asset.data.root_quat_w)
        pose_deviation = torch.abs(roll) + torch.abs(pitch)
        pose_deviation = torch.nan_to_num(pose_deviation, nan=0.0, posinf=0.0, neginf=0.0)
        posture_score = torch.exp(-5.0 * pose_deviation)

        power = torch.sum(torch.abs(asset.data.applied_torque * asset.data.joint_vel), dim=1)
        energy_score = torch.exp(-power / max(power_scale, 1e-6))

        posture_weight = min(max(posture_weight, 0.0), 1.0)
        score_hint = posture_weight * posture_score + (1.0 - posture_weight) * energy_score
        return moving_cmd.float() * tracking_score * score_hint

    def _reward_feet_stumble(self):
        """Penalize feet hitting vertical surfaces (stair edges, walls).

         > 5
         5  legged_gym
        """
        sensor_cfg = self._get_foot_sensor_cfg()
        contact_sensor = self.env.scene.sensors[sensor_cfg.name]
        forces_z = torch.abs(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2])
        forces_xy = torch.linalg.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :2], dim=2)
        return torch.any(forces_xy > 5 * forces_z, dim=1).float()

    def _stair_toe_reaction_state(
        self,
        command_name: str = "base_velocity",
        min_command: float = 0.10,
        horizontal_force_threshold: float = 8.0,
        horizontal_vertical_ratio: float = 3.0,
        min_stair_gate: float = 0.35,
        reaction_steps: int = 20,
    ):
        """Track a short per-foot recovery window after a stair-edge toe strike.

        The event uses contact force only at runtime-relevant timing.  The height
        scan is used solely as a training gate so ordinary flat-ground shear does
        not teach a high-stepping gait.  A cached state lets multiple reward terms
        consume the same event without advancing the timer more than once.
        """
        frame_key = self._reward_frame_key()
        cached = getattr(self.env, "_stair_toe_reaction_cache", None)
        if (
            frame_key is not None
            and cached is not None
            and getattr(self.env, "_stair_toe_reaction_frame", None) == frame_key
        ):
            return cached

        sensor_cfg = self._get_foot_sensor_cfg()
        asset_cfg = self._get_foot_asset_cfg()
        sensor = self.env.scene.sensors[sensor_cfg.name]
        asset = self.env.scene[asset_cfg.name]
        force = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
        force_xy = torch.linalg.norm(force[..., :2], dim=-1)
        force_z = torch.abs(force[..., 2])
        strike = (
            (force_xy > float(horizontal_force_threshold))
            & (force_xy > float(horizontal_vertical_ratio) * torch.clamp(force_z, min=1.0))
            & (self._stair_context_gate().unsqueeze(1) > float(min_stair_gate))
            & (self._tracking_command(command_name)[:, 0].unsqueeze(1) > float(min_command))
        )

        previous_strike = getattr(self.env, "_stair_toe_previous_strike", None)
        if previous_strike is None or previous_strike.shape != strike.shape:
            previous_strike = torch.zeros_like(strike)
        strike_event = strike & ~previous_strike

        remaining = getattr(self.env, "_stair_toe_reaction_steps", None)
        if remaining is None or remaining.shape != strike.shape:
            remaining = torch.zeros_like(strike, dtype=torch.long)
        remaining = torch.clamp(remaining - 1, min=0)
        remaining = torch.where(
            strike_event,
            torch.full_like(remaining, max(int(reaction_steps), 1)),
            remaining,
        )

        done = self._done_mask().unsqueeze(1)
        remaining = torch.where(done, torch.zeros_like(remaining), remaining)
        strike = strike & ~done
        self.env._stair_toe_previous_strike = strike.clone()
        self.env._stair_toe_reaction_steps = remaining.clone()

        foot_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]
        contact = torch.linalg.norm(force, dim=-1) > 1.0
        support_z = torch.where(
            contact,
            foot_z,
            torch.full_like(foot_z, -torch.inf),
        ).max(dim=1).values
        support_z = torch.where(
            torch.isfinite(support_z), support_z, foot_z.min(dim=1).values
        )
        clearance = torch.clamp(foot_z - support_z.unsqueeze(1), min=0.0)
        foot_vz = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, 2]
        root_vz = asset.data.root_lin_vel_w[:, 2].unsqueeze(1)
        relative_upward_speed = foot_vz - root_vz
        swing = ~contact

        result = (
            remaining > 0,
            clearance,
            relative_upward_speed,
            swing,
            strike_event,
        )
        self.env._stair_toe_reaction_cache = result
        self.env._stair_toe_reaction_frame = frame_key
        return result

    def _reward_stair_toe_reaction_lift(
        self,
        target_height: float = 0.20,
        target_upward_speed: float = 0.35,
        height_weight: float = 0.70,
        **kwargs,
    ):
        """Reward the struck foot for retracting high and fast in a short window."""
        reaction, clearance, upward_speed, swing, _ = self._stair_toe_reaction_state(
            **kwargs
        )
        active = reaction & swing
        height_score = torch.clamp(
            clearance / max(float(target_height), 1.0e-3), 0.0, 1.0
        )
        speed_score = torch.clamp(
            upward_speed / max(float(target_upward_speed), 1.0e-3), 0.0, 1.0
        )
        height_weight = min(max(float(height_weight), 0.0), 1.0)
        score = height_weight * height_score + (1.0 - height_weight) * speed_score
        return torch.where(active, score, torch.zeros_like(score)).max(dim=1).values

    def _reward_excessive_foot_lift(
        self,
        command_name: str = "base_velocity",
        min_command: float = 0.10,
        normal_max_height: float = 0.11,
        stair_extra_height: float = 0.02,
        reaction_max_height: float = 0.23,
        excess_scale: float = 0.06,
        **kwargs,
    ):
        """Penalize wasteful high stepping except during toe-strike recovery."""
        reaction, clearance, _, swing, _ = self._stair_toe_reaction_state(
            command_name=command_name,
            min_command=min_command,
            **kwargs,
        )
        stair_gate = self._stair_context_gate().unsqueeze(1)
        normal_limit = float(normal_max_height) + stair_gate * float(stair_extra_height)
        allowed = torch.where(
            reaction,
            torch.full_like(normal_limit, float(reaction_max_height)),
            normal_limit,
        )
        excess = torch.relu(clearance - allowed) / max(float(excess_scale), 1.0e-3)
        moving = self._tracking_command(command_name)[:, 0] > float(min_command)
        return (
            torch.square(excess) * swing.float()
        ).mean(dim=1) * moving.float()

    def _reward_termination(
        self,
        high_difficulty_scale: float = 0.0,
        scale_start_level: float = 6.0,
    ):
        """Penalize real failures (terminated AND NOT timed-out).

           legged_gym `reset_buf * ~time_out_buf`
        ""
        """
        term_mgr = self.env.termination_manager
        failure = term_mgr.terminated & ~term_mgr.time_outs
        try:
            if "goal_reached" in term_mgr.active_terms:
                failure = failure & ~term_mgr.get_term("goal_reached")
        except Exception:
            pass
        # RewardManager multiplies terms by step_dt.  Divide event terms here so
        # their TOML weight is an episode-level penalty instead of a tiny
        # one-frame penalty (e.g. -45 means -45, not -0.9 at dt=0.02).
        difficulty = self._terrain_difficulty()
        difficulty_gate = torch.clamp(
            (difficulty * 9.0 - float(scale_start_level))
            / max(9.0 - float(scale_start_level), 1.0),
            0.0,
            1.0,
        )
        failure_scale = 1.0 + float(high_difficulty_scale) * difficulty_gate
        return failure.float() * failure_scale / self._step_dt()

    def _step_dt(self) -> float:
        """Return the control step used by RewardManager."""
        return max(float(getattr(self.env, "step_dt", 0.02)), 1.0e-6)

    def _reward_frame_key(self):
        """Return a simulator-owned key shared by all reward terms this frame."""
        raw_step = getattr(self.env, "common_step_counter", None)
        try:
            step = int(raw_step) if raw_step is not None else -1
        except (TypeError, ValueError):
            step = -1
        if step >= 0:
            return step
        episode_buf = getattr(self.env, "episode_length_buf", None)
        if torch.is_tensor(episode_buf) and episode_buf.numel() > 0:
            return int(
                episode_buf.detach().to(device="cpu", dtype=torch.int64).sum().item()
            )
        return None

    def _done_mask(self):
        term_mgr = self.env.termination_manager
        return term_mgr.terminated | term_mgr.time_outs

    def _reward_action_smoothness(self, stair_relief: float = 0.65):
        """2nd-order action smoothness penalty (squared action acceleration).


        a_t - 2*a_{t-1} + a_{t-2}  action_rate
         env  prev_prev_action
        """
        curr = self.env.action_manager.action
        prev = self.env.action_manager.prev_action
        if not hasattr(self.env, "_smooth_prev_prev"):
            self.env._smooth_prev_prev = prev.clone()
        accel = curr - 2.0 * prev + self.env._smooth_prev_prev
        self.env._smooth_prev_prev = prev.clone()
        cost = torch.sum(torch.square(accel), dim=1)
        relief = 1.0 - torch.clamp(self._stair_context_gate() * float(stair_relief), 0.0, 0.90)
        return cost * relief

    def _reward_action_delta_limit(self, max_delta: float = 0.18, stair_max_delta: float = 0.34):
        """Penalize only per-step action changes above the desired limit."""
        curr = self.env.action_manager.action
        prev = self.env.action_manager.prev_action
        gate = self._stair_context_gate().unsqueeze(1)
        limit = float(max_delta) + gate * (float(stair_max_delta) - float(max_delta))
        excess = torch.relu(torch.abs(curr - prev) - torch.clamp(limit, min=0.0))
        return torch.sum(torch.square(excess), dim=1)

    def _reward_action_magnitude_limit(
        self,
        soft_limit: float = 2.5,
        hard_limit: float = 3.5,
        stair_soft_limit: float = 3.0,
        stair_hard_limit: float = 3.8,
    ):
        """Soft barrier against rare action tails that are unsafe on hardware."""
        action = self.env.action_manager.action
        gate = self._stair_context_gate().unsqueeze(1)
        soft_threshold = float(soft_limit) + gate * (float(stair_soft_limit) - float(soft_limit))
        hard_threshold = float(hard_limit) + gate * (float(stair_hard_limit) - float(hard_limit))
        soft = torch.relu(torch.abs(action) - soft_threshold)
        hard = torch.relu(torch.abs(action) - hard_threshold)
        return torch.sum(torch.square(soft) + 3.0 * torch.square(hard), dim=1)

    def _reward_adaptive_action_rate(self, stair_relief: float = 0.60):
        """First-order action penalty with extra bandwidth on stairs."""
        curr = self.env.action_manager.action
        prev = self.env.action_manager.prev_action
        cost = torch.sum(torch.square(curr - prev), dim=1)
        relief = 1.0 - torch.clamp(self._stair_context_gate() * float(stair_relief), 0.0, 0.90)
        return cost * relief

    def _reward_adaptive_lin_vel_z(self, stair_relief: float = 0.80):
        """Suppress flat-ground bouncing while allowing vertical stair motion."""
        asset = self._get_robot_asset()
        cost = torch.square(asset.data.root_lin_vel_b[:, 2])
        relief = 1.0 - torch.clamp(self._stair_context_gate() * float(stair_relief), 0.0, 0.95)
        return cost * relief

    def _reward_torque_margin(self, soft_ratio: float = 0.72, max_torque: float = 23.5):
        """Penalize sustained operation near the Go2 joint-torque envelope."""
        asset = self._get_robot_asset()
        ratio = torch.abs(asset.data.applied_torque) / max(float(max_torque), 1.0e-6)
        excess = torch.relu(ratio - float(soft_ratio)) / max(1.0 - float(soft_ratio), 1.0e-6)
        return torch.clamp(torch.mean(torch.square(excess), dim=1), max=1.0)

    def _reward_touchdown_impact(self, force_threshold: float = 100.0, force_scale: float = 180.0):
        """Bounded penalty for hard foot impacts on stairs, stones and drops."""
        sensor_cfg = self._get_foot_sensor_cfg()
        contact_sensor = self.env.scene.sensors[sensor_cfg.name]
        force = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
        peak = torch.linalg.norm(force, dim=-1).max(dim=1)[0]
        impact = torch.relu(peak - float(force_threshold)) / max(float(force_scale), 1.0e-6)
        return torch.clamp(impact, max=1.0).mean(dim=1)

    def _reward_tilt_recovery(
        self,
        trigger_roll: float = 0.22,
        trigger_pitch: float = 0.35,
        recovery_scale: float = 0.08,
    ):
        """Reward reducing tilt only after the robot becomes noticeably unsafe."""
        asset = self._get_robot_asset()
        roll, pitch = self._quat_to_roll_pitch(asset.data.root_quat_w)
        tilt = torch.abs(roll) + torch.abs(pitch)
        if not hasattr(self.env, "_real_prev_tilt") or self.env._real_prev_tilt.shape != tilt.shape:
            self.env._real_prev_tilt = tilt.clone()
            self.env._real_prev_tilt_valid = torch.zeros_like(tilt, dtype=torch.bool)
        previous = self.env._real_prev_tilt
        dangerous = (torch.abs(roll) > float(trigger_roll)) | (torch.abs(pitch) > float(trigger_pitch))
        recovery = torch.clamp(
            (previous - tilt) / (self._step_dt() * max(float(recovery_scale), 1.0e-6)),
            -1.0,
            1.0,
        )
        done = self._done_mask()
        recovery = torch.where(
            self.env._real_prev_tilt_valid & dangerous & ~done,
            recovery,
            torch.zeros_like(recovery),
        )
        self.env._real_prev_tilt = tilt.clone()
        self.env._real_prev_tilt_valid = ~done
        return recovery

    def _reward_base_speed_limit(
        self,
        max_forward_speed: float = 0.30,
        max_lateral_speed: float = 0.12,
        max_yaw_rate: float = 0.50,
    ):
        """Penalize measured planar and yaw speed above real-robot limits."""
        asset = self._get_robot_asset()
        velocity = asset.data.root_lin_vel_b
        forward_excess = torch.relu(torch.abs(velocity[:, 0]) - max(float(max_forward_speed), 0.0))
        lateral_excess = torch.relu(torch.abs(velocity[:, 1]) - max(float(max_lateral_speed), 0.0))
        yaw_excess = torch.relu(
            torch.abs(asset.data.root_ang_vel_b[:, 2]) - max(float(max_yaw_rate), 0.0)
        )
        return (
            torch.square(forward_excess)
            + torch.square(lateral_excess)
            + torch.square(yaw_excess)
        )

    def _reward_tilt_limit(
        self,
        max_roll_rad: float = 0.30,
        max_pitch_rad: float = 0.55,
    ):
        """Penalize unsafe roll while retaining pitch room for slopes/stairs."""
        asset = self._get_robot_asset()
        roll, pitch = self._quat_to_roll_pitch(asset.data.root_quat_w)
        roll_excess = torch.relu(torch.abs(roll) - max(float(max_roll_rad), 0.0))
        pitch_excess = torch.relu(torch.abs(pitch) - max(float(max_pitch_rad), 0.0))
        return torch.square(roll_excess) + torch.square(pitch_excess)

    def _reward_attitude_inertia_hazard(
        self,
        roll_angle_start: float = 0.11,
        roll_angle_full: float = 0.30,
        pitch_angle_start: float = 0.30,
        pitch_angle_full: float = 0.58,
        roll_rate_start: float = 0.55,
        roll_rate_full: float = 1.70,
        pitch_rate_start: float = 0.70,
        pitch_rate_full: float = 2.00,
        stair_pitch_relief: float = 0.65,
        cap: float = 2.5,
    ):
        """Expose recoverable attitude momentum before the hard fall boundary.

        Stair traversal legitimately needs body pitch, so the stair gate relaxes
        the pitch-angle part only. Roll and angular-rate hazards remain active;
        these provide a denser signal for step-down and edge-landing recovery.
        """
        asset = self._get_robot_asset()
        roll, pitch = self._quat_to_roll_pitch(asset.data.root_quat_w)
        angular_rate = asset.data.root_ang_vel_b

        def ramp(value, start, full):
            start = max(float(start), 0.0)
            width = max(float(full) - start, 1.0e-6)
            return torch.clamp((torch.abs(value) - start) / width, 0.0, 1.0)

        roll_angle = ramp(roll, roll_angle_start, roll_angle_full)
        pitch_angle = ramp(pitch, pitch_angle_start, pitch_angle_full)
        roll_momentum = ramp(angular_rate[:, 0], roll_rate_start, roll_rate_full)
        pitch_momentum = ramp(angular_rate[:, 1], pitch_rate_start, pitch_rate_full)

        stair_gate = torch.clamp(self._stair_context_gate(), 0.0, 1.0)
        pitch_scale = 1.0 - stair_gate * torch.clamp(
            torch.as_tensor(stair_pitch_relief, device=roll.device, dtype=roll.dtype),
            0.0,
            0.9,
        )
        hazard = (
            torch.square(roll_angle)
            + 0.55 * pitch_scale * torch.square(pitch_angle)
            + 0.35 * torch.square(roll_momentum)
            + 0.30 * torch.square(pitch_momentum)
        )
        return torch.clamp(
            torch.nan_to_num(hazard, nan=0.0, posinf=float(cap), neginf=0.0),
            0.0,
            max(float(cap), 0.0),
        )

    def _reward_energy(self, stair_relief: float = 0.50):
        """Energy penalty: sum of |torque  joint_velocity|.


         energy
        """
        asset = self._get_robot_asset()
        power = torch.sum(torch.abs(asset.data.applied_torque * asset.data.joint_vel), dim=1)
        relief = 1.0 - torch.clamp(self._stair_context_gate() * float(stair_relief), 0.0, 0.85)
        return power * relief

    def _reward_energy_score_formula(self):
        """Platform-aligned energy score: exp(-0.01 * sum(|torque  joint_vel|)).

         0.01  base_scorer.py
        energy_score = 100 * exp(-0.01 * mean_energy)
         (0, 1] 1
        """
        asset = self._get_robot_asset()
        power = torch.sum(torch.abs(asset.data.applied_torque * asset.data.joint_vel), dim=1)
        return torch.exp(-0.01 * power)

    def _reward_pose_score_formula(self):
        """Platform-aligned posture score: exp(-5 * (|roll| + |pitch|))."""
        asset = self._get_robot_asset()
        roll, pitch = self._quat_to_roll_pitch(asset.data.root_quat_w)
        pose_deviation = torch.abs(roll) + torch.abs(pitch)
        pose_deviation = torch.nan_to_num(pose_deviation, nan=0.0, posinf=0.0, neginf=0.0)
        return torch.exp(-5.0 * pose_deviation)

    def _reward_posture_stability(self):
        """Penalize rapid changes in roll and pitch (1st-order finite difference).

         roll/pitch



        roll/pitch
        """
        asset = self._get_robot_asset()
        roll, pitch = self._quat_to_roll_pitch(asset.data.root_quat_w)

        if not hasattr(self.env, "_posture_prev_roll") or self.env._posture_prev_roll.shape != roll.shape:
            self.env._posture_prev_roll = roll.clone()
            self.env._posture_prev_pitch = pitch.clone()

        roll_rate = torch.abs(roll - self.env._posture_prev_roll)
        pitch_rate = torch.abs(pitch - self.env._posture_prev_pitch)

        try:
            done = self.env.termination_manager.terminated | self.env.termination_manager.time_outs
            if done.any():
                roll_rate[done] = 0.0
                pitch_rate[done] = 0.0
        except Exception:
            pass

        self.env._posture_prev_roll = roll.clone()
        self.env._posture_prev_pitch = pitch.clone()

        return roll_rate + pitch_rate

    def _reward_correct_base_height(self, target_height: float = 0.38):
        """Penalize deviation of base height from target (squared).


         posture Go2   0.38 m

        Args:
            target_height: Target base height in meters. /
        """
        asset = self._get_robot_asset()
        sensor_cfg = self._get_foot_sensor_cfg()
        asset_cfg = self._get_foot_asset_cfg()
        contact_sensor = self.env.scene.sensors[sensor_cfg.name]
        contact_forces = (
            contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
            .norm(dim=-1)
            .max(dim=1)[0]
        )
        foot_z = asset.data.body_pos_w[:, asset_cfg.body_ids, 2]
        neg_inf = torch.full_like(foot_z, -torch.inf)
        # Base height is relative to the supporting surface, not world z=0.
        # The highest loaded foot is the local surface carrying the body while
        # crossing a riser; this avoids punishing normal upward stair progress.
        support_z = torch.where(contact_forces > 1.0, foot_z, neg_inf).max(dim=1).values
        support_z = torch.where(torch.isfinite(support_z), support_z, foot_z.max(dim=1).values)
        relative_height = asset.data.root_pos_w[:, 2] - support_z
        return torch.square(relative_height - target_height)

    def _reward_hip_to_default(self):
        """Penalize hip joint deviation from default angle (squared sum).


        Go2  0 FL=0, FR=3, RL=6, RR=9

        """
        asset = self._get_robot_asset()
        hip_idx = [0, 3, 6, 9]
        hip_dev = asset.data.joint_pos[:, hip_idx] - asset.data.default_joint_pos[:, hip_idx]
        return torch.sum(torch.square(hip_dev), dim=1)

    def _reward_front_hip_to_default(self):
        """Penalize front-hip splay (only FL=0, FR=3).



        """
        asset = self._get_robot_asset()
        front_hip_idx = [0, 3]
        front_hip_dev = asset.data.joint_pos[:, front_hip_idx] - asset.data.default_joint_pos[:, front_hip_idx]
        return torch.sum(torch.square(front_hip_dev), dim=1)

    # -----------------------------------------------------------------------
    # Gait quality rewards (Round-4 addition)
    # -----------------------------------------------------------------------

    def _reward_dof_vel(self, stair_relief: float = 0.45):
        """Penalize large joint velocities (L2 norm of joint velocity vector).

         L2
        ""
        Ref: baseline gait regularization reward design.
        """
        asset = self._get_robot_asset()
        cost = torch.sum(torch.square(asset.data.joint_vel), dim=1)
        relief = 1.0 - torch.clamp(self._stair_context_gate() * float(stair_relief), 0.0, 0.80)
        return cost * relief

    def _reward_base_lateral_vel(self, command_name: str = "base_velocity"):
        """Penalize untracked lateral (Y-axis) velocity to prevent crab walking.

        ****

         root_lin_vel_b[:,1] lin_vel_y
        [-0.3, 0.3]
        track_lin_vel_xy

         ( - )""
        0
        Ref: custom_rewards.py penalize_base_lat_vel_l2 (error-based variant)
        """
        asset = self._get_robot_asset()
        cmd_vy = self._tracking_command(command_name)[:, 1]
        actual_vy = asset.data.root_lin_vel_b[:, 1]
        return torch.square(actual_vy - cmd_vy)

    def _reward_uncommanded_yaw_rate(
        self,
        command_name: str = "base_velocity",
        yaw_cmd_threshold: float = 0.05,
        deadband: float = 0.05,
    ):
        """Penalize yaw rotation when the yaw command is near zero."""
        asset = self._get_robot_asset()
        cmd_yaw = self._tracking_command(command_name)[:, 2]
        yaw_rate = torch.abs(asset.data.root_ang_vel_b[:, 2])
        no_turn_cmd = torch.abs(cmd_yaw) < yaw_cmd_threshold
        excess_yaw = torch.clamp(yaw_rate - deadband, min=0.0)
        return no_turn_cmd.float() * torch.square(excess_yaw)

    def _reward_air_time_variance_penalty(self):
        """Penalize variance in per-foot air time to enforce gait rhythm symmetry.

         trot
         posture  energy
         clamp(max=0.5s)
        Ref: baseline gait regularization reward design.
        """
        sensor_cfg = self._get_foot_sensor_cfg()
        contact_sensor = self.env.scene.sensors[sensor_cfg.name]
        last_air_time = contact_sensor.data.last_air_time[:, sensor_cfg.body_ids]
        return torch.var(torch.clamp(last_air_time, max=0.5), dim=1)

    def _reward_flat_trot_pattern(
        self,
        command_name: str = "base_velocity",
        min_command: float = 0.12,
        stair_relief: float = 0.95,
    ):
        """Penalize non-diagonal two-foot support while moving on flat ground.

        A normal trot alternates FL+RR and FR+RL.  This term targets pacing,
        front-pair hopping and the observed front-leg catch-up pattern, but is
        almost disabled on stairs so the policy may place each foot freely.
        """
        sensor_cfg = self._get_foot_sensor_cfg()
        contact_sensor = self.env.scene.sensors[sensor_cfg.name]
        contact_forces = (
            contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
            .norm(dim=-1)
            .max(dim=1)[0]
        )
        contacts = contact_forces > 1.0
        if contacts.shape[1] < 4:
            return torch.zeros(self.env.num_envs, device=self.env.device)

        exactly_two = contacts[:, :4].sum(dim=1) == 2
        diagonal = (contacts[:, 0] & contacts[:, 3]) | (
            contacts[:, 1] & contacts[:, 2]
        )
        moving = torch.linalg.norm(
            self._tracking_command(command_name)[:, :2], dim=1
        ) > float(min_command)
        flat_gate = 1.0 - torch.clamp(
            self._stair_context_gate() * float(stair_relief), 0.0, 1.0
        )
        return (exactly_two & ~diagonal & moving).float() * flat_gate

    def _reward_pivot_turning(
        self,
        lin_vel_threshold: float = 0.2,
        ang_vel_threshold: float = 0.5,
        command_name: str = "base_velocity",
        yaw_cmd_threshold: float = 0.25,
    ):
        """Penalize uncommanded pivoting: rotating on the spot without lifting feet.

        < lin_vel_threshold
        > ang_vel_threshold yaw
        lift & place

        When the local navigator explicitly commands a large yaw rate, this
        penalty is gated off so emergency in-place turns do not fight the rule
        controller.
        Ref: custom_rewards.py penalize_pivot_turning

        Args:
            lin_vel_threshold: Max horizontal speed (m/s) for pivoting detection.
                                (m/s)
            ang_vel_threshold: Min yaw rate (rad/s) for pivoting detection.
                                (rad/s)
            command_name: Velocity command name.
            yaw_cmd_threshold: Yaw command above which pivoting is considered commanded.
        """
        asset = self._get_robot_asset()
        sensor_cfg = self._get_foot_sensor_cfg()
        contact_sensor = self.env.scene.sensors[sensor_cfg.name]
        cmd_yaw = torch.abs(self._tracking_command(command_name)[:, 2])

        base_lin_vel = asset.data.root_lin_vel_b
        base_ang_vel = asset.data.root_ang_vel_b

        horizontal_speed = torch.norm(base_lin_vel[:, :2], dim=1)
        commanded_turn = cmd_yaw > yaw_cmd_threshold
        is_pivoting = (horizontal_speed < lin_vel_threshold) & (
            torch.abs(base_ang_vel[:, 2]) > ang_vel_threshold
        ) & ~commanded_turn

        contact_forces = (
            contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
            .norm(dim=-1)
            .max(dim=1)[0]
        )
        feet_in_contact = contact_forces > 1.0
        num_contacting_feet = torch.sum(feet_in_contact.float(), dim=1)

        return num_contacting_feet * is_pivoting.float()

    # -----------------------------------------------------------------------
    # Goal-reaching rewards (activated only in track terrain)
    #  track
    # -----------------------------------------------------------------------

    def _goal_delta_body(self):
        if not hasattr(self.env, "goal_positions") or self.env.goal_positions is None:
            return torch.zeros(self.env.num_envs, 2, device=self.env.device), torch.zeros(
                self.env.num_envs,
                device=self.env.device,
            )

        try:
            robot = self.env.scene["robot"]
            root_pos_w = robot.data.root_pos_w
            quat = robot.data.root_quat_w
        except Exception:
            return torch.zeros(self.env.num_envs, 2, device=self.env.device), torch.zeros(
                self.env.num_envs,
                device=self.env.device,
            )

        delta_w = self.env.goal_positions[:, :2] - root_pos_w[:, :2]
        qw, qx, qy, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
        heading = torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        cos_h = torch.cos(-heading)
        sin_h = torch.sin(-heading)
        local_x = cos_h * delta_w[:, 0] - sin_h * delta_w[:, 1]
        local_y = sin_h * delta_w[:, 0] + cos_h * delta_w[:, 1]
        return torch.stack((local_x, local_y), dim=1), torch.linalg.norm(delta_w, dim=1)

    # -----------------------------------------------------------------------
    # Scan helper  pure height_scanner grid, no navigation.py dependency
    # -----------------------------------------------------------------------

    def _height_grid(self):
        scanner = self.env.scene.sensors.get("height_scanner")
        if scanner is None:
            return None
        scan = scanner.data.pos_w[:, 2:3] - scanner.data.ray_hits_w[..., 2]
        return scan.view(self.env.num_envs, 16, 16)

    def _stair_context_gate(
        self,
        body_y_start: int = 3,
        body_y_end: int = 13,
        near_x_start: int = 1,
        near_x_end: int = 9,
        step_threshold: float = 0.075,
        second_diff_threshold: float = 0.045,
        lateral_std_threshold: float = 0.20,
        temperature: float = 0.025,
    ):
        """Return a soft gate for stairs and their immediate transitions.

        Stair risers have repeated depth-axis height jumps that are nearly
        uniform across the track width.  Using a soft gate keeps the reward
        continuous at the flat/stair boundary and avoids treating maze walls
        or isolated stones as stairs.
        """
        raw_step_key = getattr(self.env, "common_step_counter", None)
        step_key = int(raw_step_key) if raw_step_key is not None else None
        if (
            step_key is not None
            and getattr(self.env, "_stair_gate_step", None) == step_key
            and hasattr(self.env, "_stair_gate_cache")
        ):
            return self.env._stair_gate_cache

        grid = self._height_grid()
        if grid is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)

        y0 = max(int(body_y_start), 0)
        y1 = min(int(body_y_end), grid.shape[1])
        x0 = max(int(near_x_start), 0)
        x1 = min(int(near_x_end), grid.shape[2])
        sector = grid[:, y0:y1, x0:x1]
        if sector.shape[1] == 0 or sector.shape[2] <= 1:
            return torch.zeros(self.env.num_envs, device=self.env.device)

        dx = sector[:, :, 1:] - sector[:, :, :-1]
        step_strength = torch.quantile(dx.abs().flatten(1), 0.85, dim=1)
        if dx.shape[2] > 1:
            second_diff = (dx[:, :, 1:] - dx[:, :, :-1]).abs().mean(dim=(1, 2))
        else:
            second_diff = torch.zeros_like(step_strength)
        lateral_std = sector.std(dim=1, unbiased=False).mean(dim=1)

        temp = max(float(temperature), 1.0e-6)
        edge_score = torch.maximum(
            step_strength - float(step_threshold),
            second_diff - float(second_diff_threshold),
        )
        edge_gate = torch.sigmoid(edge_score / temp)
        uniform_gate = torch.sigmoid((float(lateral_std_threshold) - lateral_std) / temp)
        gate = edge_gate * uniform_gate
        if step_key is not None:
            self.env._stair_gate_step = step_key
            self.env._stair_gate_cache = gate
        return gate

    def _goal_vector_body(self):
        local_goal, dist = self._goal_delta_body()
        denom = torch.clamp(dist, min=1e-6).unsqueeze(1)
        goal_dir = local_goal / denom
        return local_goal, dist, goal_dir

    def _wall_score_from_sector(
        self,
        sector: torch.Tensor,
        obstacle_threshold: float = -0.75,
        temperature: float = 0.18,
    ):
        if sector.shape[1] == 0 or sector.shape[2] == 0:
            return torch.zeros(sector.shape[0], device=sector.device)
        return torch.sigmoid((obstacle_threshold - sector) / max(temperature, 1e-6)).mean(dim=(1, 2))

    def _maze_context_gate(
        self,
        grid: torch.Tensor,
        goal_dist_gate: float = 14.0,
        require_goal_phase: bool = True,
        obstacle_threshold: float = -0.30,
        temperature: float = 0.18,
        front_cols: int = 10,
        side_width: int = 3,
        side_col_threshold: float = 0.28,
        side_depth_ratio: float = 0.45,
        front_col_threshold: float = 0.55,
        front_depth_ratio: float = 0.35,
        stair_uniformity_threshold: float = 0.16,
        stair_max_front_depth_ratio: float = 0.32,
    ):
        """Gate maze-only wall rewards away from slopes/stairs.

        Full track is ordered as slopes/stairs first and maze last.  Height scan
        alone is not semantic: stair risers can look like short front walls.  We
        therefore require both a late-track phase (close enough to final goal)
        and a maze-like wall pattern: continuous side walls or a thick front
        blocker.  Thin row-uniform bands are treated as stairs/slopes.
        """
        if grid is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)

        num_envs = grid.shape[0]
        cols = max(1, min(int(front_cols), grid.shape[2]))
        side = max(1, min(int(side_width), grid.shape[1] // 2))
        temp = max(temperature, 1e-6)

        wall_prob = torch.sigmoid((obstacle_threshold - grid[:, :, :cols]) / temp)

        left_cols = wall_prob[:, :side, :].mean(dim=1)
        right_cols = wall_prob[:, -side:, :].mean(dim=1)
        left_cont = (left_cols > side_col_threshold).float().mean(dim=1)
        right_cont = (right_cols > side_col_threshold).float().mean(dim=1)
        bilateral_corridor = (left_cont > side_depth_ratio) & (right_cont > side_depth_ratio)
        # A robot normally meets one wall before it is centered in a corridor.
        # Requiring both sides hid outer walls and dead-end corners completely.
        unilateral_wall = torch.maximum(left_cont, right_cont) > side_depth_ratio

        center = wall_prob[:, side:-side, :] if grid.shape[1] > 2 * side else wall_prob
        center_cols = center.mean(dim=1)
        dense_front_ratio = (center_cols > front_col_threshold).float().mean(dim=1)
        thick_front_wall = dense_front_ratio > front_depth_ratio

        # Stair/slope risers usually span almost the whole track width and only
        # occupy thin depth bands.  Maze walls are laterally localized or thick.
        raw_center = grid[:, side:-side, :cols] if grid.shape[1] > 2 * side else grid[:, :, :cols]
        lateral_uniformity = raw_center.std(dim=1).mean(dim=1)
        stair_or_slope_like = (
            (lateral_uniformity < stair_uniformity_threshold)
            & (dense_front_ratio < stair_max_front_depth_ratio)
        )

        # Keep the hard tests above for semantic rejection, but expose a
        # differentiable wall-confidence signal to the reward terms.  The old
        # boolean gate was exactly zero for most frames, so wall avoidance and
        # dead-end recovery appeared flat in the charts and provided no useful
        # gradient until a timeout was already inevitable.
        side_confidence = torch.clamp(
            torch.maximum(left_cont, right_cont) / max(float(side_depth_ratio), 1.0e-6),
            0.0,
            1.0,
        )
        front_confidence = torch.clamp(
            dense_front_ratio / max(float(front_depth_ratio), 1.0e-6),
            0.0,
            1.0,
        )
        visual_confidence = torch.maximum(side_confidence, front_confidence)
        # Retain strong suppression for thin, laterally uniform stair risers;
        # unlike a binary mask this still leaves a small signal for a genuine
        # wall when scan noise makes the classifier uncertain.
        visual_gate = torch.clamp(
            visual_confidence * (1.0 - 0.85 * stair_or_slope_like.float()),
            0.0,
            1.0,
        )

        if not require_goal_phase:
            return visual_gate

        if hasattr(self.env, "goal_positions") and self.env.goal_positions is not None:
            _, goal_dist = self._goal_delta_body()
            phase_gate = (goal_dist < goal_dist_gate).float()
        else:
            phase_gate = torch.ones(num_envs, device=grid.device)

        return phase_gate * visual_gate

    def _reward_maze_context_gate(
        self,
        goal_dist_gate: float = 14.0,
        obstacle_threshold: float = -0.30,
        temperature: float = 0.18,
        front_cols: int = 10,
    ):
        """Diagnostic only: 1 when wall rewards are allowed to behave as maze logic."""
        grid = self._height_grid()
        return self._maze_context_gate(
            grid,
            goal_dist_gate=goal_dist_gate,
            require_goal_phase=False,
            obstacle_threshold=obstacle_threshold,
            temperature=temperature,
            front_cols=front_cols,
        )

    def _reward_forward_heading_velocity(
        self,
        target_speed: float = 0.55,
        max_reward: float = 1.0,
    ):
        """Reward moving forward in the robot head/body direction."""
        robot = self._get_robot_asset()
        vx = robot.data.root_lin_vel_b[:, 0]
        return torch.clamp(vx / max(target_speed, 1e-6), min=0.0, max=max_reward)

    def _reward_backward_penalty(self, deadband: float = 0.03):
        """Penalize walking backward relative to the robot head direction."""
        robot = self._get_robot_asset()
        vx = robot.data.root_lin_vel_b[:, 0]
        return torch.clamp(-(vx + deadband), min=0.0)

    def _goal_obstacle_relief(
        self,
        obstacle_threshold: float = -0.16,
        lookahead_cols: int = 16,
        body_y_start: int = 3,
        body_y_end: int = 13,
        top_depth_fraction: float = 0.25,
        risk_threshold: float = 0.06,
        temperature: float = 0.20,
        maze_gate_obstacle_threshold: float = -0.30,
        relief_scale: float = 0.85,
    ):
        """Reduce target pressure when the target direction is visibly blocked.

        Goal rewards and the UWB heading command are useful in open space, but
        they can pull the policy into a wall when the shortest geometric route
        is not traversable.  This is a soft training signal: it does not choose
        a side and it leaves the visual policy responsible for the detour.
        """
        grid = self._height_grid()
        if grid is None:
            return torch.ones(self.env.num_envs, device=self.env.device)

        cols = max(2, min(int(lookahead_cols), int(grid.shape[2])))
        y0 = max(0, min(int(body_y_start), int(grid.shape[1]) - 1))
        y1 = max(y0 + 1, min(int(body_y_end), int(grid.shape[1])))
        sector = grid[:, y0:y1, :cols]
        wall_probability = torch.sigmoid(
            (float(obstacle_threshold) - sector) / max(float(temperature), 1.0e-6)
        )
        depth_risk = wall_probability.mean(dim=1)
        top_count = max(
            1,
            min(
                cols,
                int(round(cols * max(min(float(top_depth_fraction), 1.0), 0.05))),
            ),
        )
        trajectory_risk = torch.topk(depth_risk, k=top_count, dim=1).values.mean(dim=1)
        risk = torch.clamp(
            (trajectory_risk - float(risk_threshold))
            / max(1.0 - float(risk_threshold), 1.0e-6),
            0.0,
            1.0,
        )
        maze_gate = self._maze_context_gate(
            grid,
            require_goal_phase=False,
            obstacle_threshold=maze_gate_obstacle_threshold,
            temperature=temperature,
            front_cols=cols,
        )
        return 1.0 - torch.clamp(
            float(relief_scale) * risk * maze_gate,
            0.0,
            0.90,
        )

    def _reward_goal_heading_alignment(
        self,
        std: float = 0.75,
        obstacle_relief_scale: float = 0.85,
        obstacle_threshold: float = -0.16,
        lookahead_cols: int = 16,
        body_y_start: int = 3,
        body_y_end: int = 13,
        top_depth_fraction: float = 0.25,
        risk_threshold: float = 0.06,
        temperature: float = 0.20,
        maze_gate_obstacle_threshold: float = -0.30,
    ):
        """Reward facing the target, with relief when the direct path is blocked."""
        _, dist, goal_dir = self._goal_vector_body()
        # goal_dir[:, 0] = cos(target angle in body frame).
        angle_error = torch.atan2(goal_dir[:, 1], goal_dir[:, 0])
        score = torch.exp(-torch.square(angle_error / max(std, 1e-6)))
        relief = self._goal_obstacle_relief(
            obstacle_threshold=obstacle_threshold,
            lookahead_cols=lookahead_cols,
            body_y_start=body_y_start,
            body_y_end=body_y_end,
            top_depth_fraction=top_depth_fraction,
            risk_threshold=risk_threshold,
            temperature=temperature,
            maze_gate_obstacle_threshold=maze_gate_obstacle_threshold,
            relief_scale=obstacle_relief_scale,
        )
        return score * relief * (dist > 0.6).float()

    def _reward_goal_velocity_projection(
        self,
        max_speed: float = 0.55,
        command_name: str = "base_velocity",
        min_command: float = 0.08,
        obstacle_relief_scale: float = 0.85,
        obstacle_threshold: float = -0.16,
        lookahead_cols: int = 16,
        body_y_start: int = 3,
        body_y_end: int = 13,
        top_depth_fraction: float = 0.25,
        risk_threshold: float = 0.06,
        temperature: float = 0.20,
        maze_gate_obstacle_threshold: float = -0.30,
    ):
        """Reward target-directed motion only up to the command and free path."""
        robot = self._get_robot_asset()
        _, dist, goal_dir = self._goal_vector_body()
        body_xy = robot.data.root_lin_vel_b[:, :2]
        projection = torch.sum(body_xy * goal_dir, dim=1)
        command_vx = torch.clamp(
            self._tracking_command(command_name)[:, 0],
            min=0.0,
            max=float(max_speed),
        )
        normalized = projection / torch.clamp(command_vx, min=1.0e-6)
        active = (command_vx >= float(min_command)) & (dist > 0.6)
        relief = self._goal_obstacle_relief(
            obstacle_threshold=obstacle_threshold,
            lookahead_cols=lookahead_cols,
            body_y_start=body_y_start,
            body_y_end=body_y_end,
            top_depth_fraction=top_depth_fraction,
            risk_threshold=risk_threshold,
            temperature=temperature,
            maze_gate_obstacle_threshold=maze_gate_obstacle_threshold,
            relief_scale=obstacle_relief_scale,
        )
        return torch.clamp(normalized, min=-1.0, max=1.0) * relief * active.float()

    def _reward_goal_lateral_drift(
        self,
        command_name: str = "base_velocity",
        lateral_deadband: float = 0.04,
        lateral_scale: float = 0.18,
        yaw_relief_rate: float = 0.35,
        yaw_relief_min: float = 0.25,
        roll_scale: float = 0.30,
        pitch_scale: float = 0.40,
        obstacle_relief_scale: float = 0.75,
        obstacle_threshold: float = -0.16,
        lookahead_cols: int = 16,
        body_y_start: int = 3,
        body_y_end: int = 13,
        top_depth_fraction: float = 0.25,
        risk_threshold: float = 0.06,
        temperature: float = 0.20,
        maze_gate_obstacle_threshold: float = -0.30,
    ):
        """Keep target chasing from becoming uncommanded lateral body drift.

        Lateral motion is relaxed while the robot is actively turning or when
        an obstacle requires a detour.  Roll and pitch remain penalized, so the
        policy learns to turn with a stable gait instead of leaning into the
        goal vector.
        """
        robot = self._get_robot_asset()
        command = self._tracking_command(command_name)
        lateral = torch.relu(torch.abs(robot.data.root_lin_vel_b[:, 1]) - float(lateral_deadband))
        lateral = torch.square(lateral / max(float(lateral_scale), 1.0e-6))
        yaw = torch.abs(robot.data.root_ang_vel_b[:, 2])
        turn_ratio = torch.clamp(yaw / max(float(yaw_relief_rate), 1.0e-6), 0.0, 1.0)
        turn_gate = 1.0 - (1.0 - float(yaw_relief_min)) * turn_ratio
        command_lateral = torch.abs(command[:, 1])
        command_relief = torch.clamp(command_lateral / 0.12, 0.0, 1.0)
        lateral_gate = 1.0 - 0.80 * command_relief

        roll, pitch = self._quat_to_roll_pitch(robot.data.root_quat_w)
        posture = torch.square(roll / max(float(roll_scale), 1.0e-6))
        posture = posture + torch.square(pitch / max(float(pitch_scale), 1.0e-6))
        obstacle_relief = self._goal_obstacle_relief(
            obstacle_threshold=obstacle_threshold,
            lookahead_cols=lookahead_cols,
            body_y_start=body_y_start,
            body_y_end=body_y_end,
            top_depth_fraction=top_depth_fraction,
            risk_threshold=risk_threshold,
            temperature=temperature,
            maze_gate_obstacle_threshold=maze_gate_obstacle_threshold,
            relief_scale=obstacle_relief_scale,
        )
        # A blocked path should not teach the policy to freeze or refuse a
        # necessary detour; use the same relief to soften only the lateral term.
        return lateral * turn_gate * lateral_gate * obstacle_relief + 0.35 * posture

    def _reward_safe_path_progress(
        self,
        max_speed: float = 0.60,
        command_name: str = "base_velocity",
        command_margin: float = 0.04,
        negative_scale: float = 0.15,
        roll_scale: float = 0.30,
        pitch_scale: float = 0.55,
        slip_scale: float = 0.18,
        stair_pitch_scale: float = 0.80,
        stair_slip_scale: float = 0.28,
        stair_positive_boost: float = 0.65,
        high_difficulty_boost: float = 0.0,
        boost_start_level: float = 6.0,
    ):
        """Goal progress gated by posture and foot grip.

        Unsafe rushing cannot compensate for slipping or excessive tilt, while
        short negative progress remains cheap enough for maze detours.
        """
        _, distance = self._goal_delta_body()
        if not hasattr(self.env, "_safe_prev_goal_dist") or self.env._safe_prev_goal_dist.shape != distance.shape:
            self.env._safe_prev_goal_dist = distance.clone()
            self.env._safe_prev_goal_valid = torch.zeros_like(distance, dtype=torch.bool)
        done = self._done_mask()
        progress = (self.env._safe_prev_goal_dist - distance) / self._step_dt()
        progress = torch.where(progress < 0.0, progress * float(negative_scale), progress)
        progress = torch.clamp(progress, -float(max_speed), float(max_speed))
        command_vx = torch.clamp(
            self._tracking_command(command_name)[:, 0],
            min=0.0,
            max=float(max_speed),
        )
        positive_cap = torch.clamp(
            command_vx + float(command_margin),
            min=0.0,
            max=float(max_speed),
        )
        progress = torch.where(
            progress > 0.0,
            torch.minimum(progress, positive_cap),
            progress,
        )
        progress = torch.where(
            self.env._safe_prev_goal_valid & ~done,
            progress,
            torch.zeros_like(progress),
        )

        asset = self._get_robot_asset()
        roll, pitch = self._quat_to_roll_pitch(asset.data.root_quat_w)
        stair_gate = self._stair_context_gate()
        # A safe forward step on stairs is rarer and more valuable than the
        # same progress on flat ground.  Boost only positive progress so this
        # cannot reward falling or sliding backwards.
        difficulty = self._terrain_difficulty()
        difficulty_gate = torch.clamp(
            (difficulty * 9.0 - float(boost_start_level))
            / max(9.0 - float(boost_start_level), 1.0),
            0.0,
            1.0,
        )
        progress = torch.where(
            progress > 0.0,
            progress
            * (
                1.0
                + stair_gate
                * (
                    float(stair_positive_boost)
                    + float(high_difficulty_boost) * difficulty_gate
                )
            ),
            progress,
        )
        effective_pitch_scale = (
            float(pitch_scale)
            + stair_gate * (float(stair_pitch_scale) - float(pitch_scale))
        )
        posture_gate = torch.exp(
            -torch.square(roll / max(float(roll_scale), 1.0e-6))
            -torch.square(pitch / torch.clamp(effective_pitch_scale, min=1.0e-6))
        )
        slip = self._reward_feet_slide()
        effective_slip_scale = (
            float(slip_scale)
            + stair_gate * (float(stair_slip_scale) - float(slip_scale))
        )
        grip_gate = torch.exp(-slip / torch.clamp(effective_slip_scale, min=1.0e-6))

        self.env._safe_prev_goal_dist = distance.clone()
        self.env._safe_prev_goal_valid = ~done
        return progress * posture_gate * grip_gate

    def _reward_stair_height_progress(
        self,
        min_forward_speed: float = 0.04,
        target_vertical_speed: float = 0.12,
        vertical_std: float = 0.10,
        high_difficulty_boost: float = 1.0,
        boost_start_level: float = 6.0,
        body_y_start: int = 3,
        body_y_end: int = 13,
        near_x_end: int = 4,
        front_x_start: int = 4,
        front_x_end: int = 10,
    ):
        """Reward controlled body-height change while actually crossing stairs.

        Clearance alone can be maximized by lifting a foot in place.  This term
        pays only when the body is moving forward and its vertical velocity has
        the sign of the upcoming stair: up for an ascent and down for a descent.
        The Gaussian target discourages both stationary probing and jumping.
        """
        grid = self._height_grid()
        if grid is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)
        y0 = max(int(body_y_start), 0)
        y1 = min(int(body_y_end), grid.shape[1])
        nx = min(max(int(near_x_end), 1), grid.shape[2])
        fx0 = min(max(int(front_x_start), 0), grid.shape[2] - 1)
        fx1 = min(max(int(front_x_end), fx0 + 1), grid.shape[2])
        if y1 <= y0 or fx1 <= fx0:
            return torch.zeros(self.env.num_envs, device=self.env.device)

        near_height = grid[:, y0:y1, :nx].mean(dim=(1, 2))
        front_height = grid[:, y0:y1, fx0:fx1].mean(dim=(1, 2))
        # Height-grid values are sensor_z - ground_z, hence a negative delta
        # means the ground ahead is higher (an ascent).
        step_delta = front_height - near_height
        direction = -torch.sign(step_delta)
        asset = self._get_robot_asset()
        forward_speed = asset.data.root_lin_vel_b[:, 0]
        vertical_speed = asset.data.root_lin_vel_w[:, 2]
        moving_gate = torch.clamp(
            (forward_speed - float(min_forward_speed)) / 0.16,
            0.0,
            1.0,
        )
        target = direction * float(target_vertical_speed)
        controlled_vertical = torch.exp(
            -torch.square((vertical_speed - target) / max(float(vertical_std), 1.0e-6))
        )
        difficulty = self._terrain_difficulty()
        difficulty_gate = torch.clamp(
            (difficulty * 9.0 - float(boost_start_level))
            / max(9.0 - float(boost_start_level), 1.0),
            0.0,
            1.0,
        )
        stair_gate = self._stair_context_gate()
        valid_direction = (step_delta.abs() > 0.025).float()
        return (
            controlled_vertical
            * moving_gate
            * stair_gate
            * valid_direction
            * (1.0 + float(high_difficulty_boost) * difficulty_gate)
        )

    def _reward_stair_support_transfer(
        self,
        command_name: str = "base_velocity",
        min_command: float = 0.10,
        min_rise: float = 0.018,
        target_rise: float = 0.075,
        high_difficulty_boost: float = 2.0,
        boost_start_level: float = 6.0,
    ):
        """Pay only when a front foot establishes a genuinely higher support."""
        sensor_cfg = self._get_foot_sensor_cfg()
        asset_cfg = self._get_foot_asset_cfg()
        sensor = self.env.scene.sensors[sensor_cfg.name]
        asset = self.env.scene[asset_cfg.name]
        foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
        contact = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1) > 2.0

        quat = asset.data.root_quat_w
        w, x, y, z = quat.unbind(dim=1)
        cos_yaw = 1.0 - 2.0 * (y.square() + z.square())
        sin_yaw = 2.0 * (w * z + x * y)
        delta_xy = foot_pos[..., :2] - asset.data.root_pos_w[:, :2].unsqueeze(1)
        foot_x_body = cos_yaw.unsqueeze(1) * delta_xy[..., 0] + sin_yaw.unsqueeze(1) * delta_xy[..., 1]
        valid_front_support = contact & (foot_x_body > 0.0)
        front_support_z = torch.where(
            valid_front_support,
            foot_pos[..., 2],
            torch.full_like(foot_pos[..., 2], -torch.inf),
        ).max(dim=1).values

        stair_gate = self._stair_context_gate()
        commanded = self._tracking_command(command_name)[:, 0] > float(min_command)
        active = (stair_gate > 0.35) & commanded & torch.isfinite(front_support_z) & ~self._done_mask()
        previous = getattr(self.env, "_stair_peak_support_z", None)
        if previous is None or previous.shape != front_support_z.shape:
            previous = torch.where(torch.isfinite(front_support_z), front_support_z, torch.zeros_like(front_support_z))
            valid_previous = torch.zeros_like(active)
        else:
            valid_previous = getattr(self.env, "_stair_peak_support_valid", torch.zeros_like(active))

        rise = torch.where(active & valid_previous, front_support_z - previous, torch.zeros_like(front_support_z))
        useful_rise = torch.clamp(
            (rise - float(min_rise)) / max(float(target_rise) - float(min_rise), 1.0e-6),
            0.0,
            1.0,
        )
        updated_peak = torch.maximum(previous, torch.where(active, front_support_z, previous))
        self.env._stair_peak_support_z = torch.where(active, updated_peak, torch.zeros_like(updated_peak)).clone()
        self.env._stair_peak_support_valid = active.clone()

        difficulty = self._terrain_difficulty()
        difficulty_gate = torch.clamp(
            (difficulty * 9.0 - float(boost_start_level))
            / max(9.0 - float(boost_start_level), 1.0),
            0.0,
            1.0,
        )
        forward_gate = torch.clamp(asset.data.root_lin_vel_b[:, 0] / 0.12, 0.25, 1.0)
        return useful_rise * stair_gate * forward_gate * (
            1.0 + float(high_difficulty_boost) * difficulty_gate
        )

    def _reward_stair_step_commitment(
        self,
        command_name: str = "base_velocity",
        min_command: float = 0.10,
        target_clearance: float = 0.11,
        target_forward_speed: float = 0.30,
        high_difficulty_boost: float = 1.5,
        boost_start_level: float = 6.0,
    ):
        """Reward one front swing foot clearing and crossing a stair edge.

        Separate clearance and forward-swing terms can be collected by unrelated
        motions. Their geometric mean is dense, but only pays when the same foot
        performs both parts of a useful stair attempt.
        """
        sensor_cfg = self._get_foot_sensor_cfg()
        asset_cfg = self._get_foot_asset_cfg()
        sensor = self.env.scene.sensors[sensor_cfg.name]
        asset = self.env.scene[asset_cfg.name]
        foot_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
        force = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :].norm(dim=-1)
        contact = force > 1.0
        swing = ~contact

        quat = asset.data.root_quat_w
        w, x, y, z = quat.unbind(dim=1)
        cos_yaw = 1.0 - 2.0 * (y.square() + z.square())
        sin_yaw = 2.0 * (w * z + x * y)
        delta_xy = foot_pos[..., :2] - asset.data.root_pos_w[:, :2].unsqueeze(1)
        foot_x_body = cos_yaw.unsqueeze(1) * delta_xy[..., 0] + sin_yaw.unsqueeze(1) * delta_xy[..., 1]
        front_swing = swing & (foot_x_body > 0.0)

        support_z = torch.where(
            contact,
            foot_pos[..., 2],
            torch.full_like(foot_pos[..., 2], -torch.inf),
        ).max(dim=1).values
        support_z = torch.where(torch.isfinite(support_z), support_z, foot_pos[..., 2].min(dim=1).values)
        clearance = torch.clamp(
            (foot_pos[..., 2] - support_z.unsqueeze(1)) / max(float(target_clearance), 1.0e-3),
            0.0,
            1.0,
        )

        relative_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2] - asset.data.root_lin_vel_w[:, :2].unsqueeze(1)
        forward_speed = cos_yaw.unsqueeze(1) * relative_vel[..., 0] + sin_yaw.unsqueeze(1) * relative_vel[..., 1]
        reach = torch.clamp(forward_speed / max(float(target_forward_speed), 1.0e-3), 0.0, 1.0)
        coupled = torch.sqrt(torch.clamp(clearance * reach, min=0.0))
        coupled = torch.where(front_swing, coupled, torch.zeros_like(coupled)).max(dim=1).values

        stair_gate = self._stair_context_gate()
        commanded = (self._tracking_command(command_name)[:, 0] > float(min_command)).float()
        difficulty = self._terrain_difficulty()
        difficulty_gate = torch.clamp(
            (difficulty * 9.0 - float(boost_start_level))
            / max(9.0 - float(boost_start_level), 1.0),
            0.0,
            1.0,
        )
        return coupled * stair_gate * commanded * (
            1.0 + float(high_difficulty_boost) * difficulty_gate
        )

    def _reward_stair_traverse_event(
        self,
        command_name: str = "base_velocity",
        min_command: float = 0.10,
        min_forward_travel: float = 0.12,
        min_vertical_travel: float = 0.035,
        high_difficulty_boost: float = 4.0,
        boost_start_level: float = 6.0,
    ):
        """Reward a completed stair crossing, not merely a high foot lift."""
        grid = self._height_grid()
        asset = self._get_robot_asset()
        root_pos = asset.data.root_pos_w
        if grid is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)

        near_height = grid[:, 3:13, :4].mean(dim=(1, 2))
        front_height = grid[:, 3:13, 4:10].mean(dim=(1, 2))
        direction = -torch.sign(front_height - near_height)
        reference = getattr(self.env, "_stair_traverse_reference", None)
        if reference is None or reference.shape != root_pos.shape:
            reference = root_pos.clone()
        delta = root_pos - reference

        commanded = self._tracking_command(command_name)[:, 0] > float(min_command)
        stair_gate = self._stair_context_gate()
        active = (stair_gate > 0.35) & commanded & (direction.abs() > 0.5)
        crossed = (
            active
            & (delta[:, 0] > float(min_forward_travel))
            & (delta[:, 2] * direction > float(min_vertical_travel))
        )
        reset = crossed | ~active | self._done_mask()
        self.env._stair_traverse_reference = torch.where(
            reset.unsqueeze(1), root_pos, reference
        ).clone()

        difficulty = self._terrain_difficulty()
        difficulty_gate = torch.clamp(
            (difficulty * 9.0 - float(boost_start_level))
            / max(9.0 - float(boost_start_level), 1.0),
            0.0,
            1.0,
        )
        return crossed.float() * (1.0 + float(high_difficulty_boost) * difficulty_gate)

    def _reward_stair_blocked_duration(
        self,
        command_name: str = "base_velocity",
        min_command: float = 0.10,
        still_speed: float = 0.07,
        grace_steps: int = 18,
        ramp_steps: int = 45,
        high_difficulty_boost: float = 1.5,
        boost_start_level: float = 6.0,
    ):
        """Increasing cost for pushing against a stair without advancing."""
        asset = self._get_robot_asset()
        stair_gate = self._stair_context_gate()
        commanded = self._tracking_command(command_name)[:, 0] > float(min_command)
        slow = asset.data.root_lin_vel_b[:, 0] < float(still_speed)
        active = (stair_gate > 0.35) & commanded & slow & ~self._done_mask()
        steps = getattr(self.env, "_stair_blocked_steps", None)
        if steps is None or steps.shape != active.shape:
            steps = torch.zeros_like(active, dtype=torch.long)
        steps = torch.where(active, steps + 1, torch.zeros_like(steps))
        self.env._stair_blocked_steps = steps.clone()
        penalty = torch.clamp(
            torch.relu(steps.float() - float(grace_steps)) / max(float(ramp_steps), 1.0),
            0.0,
            1.0,
        )
        difficulty = self._terrain_difficulty()
        difficulty_gate = torch.clamp(
            (difficulty * 9.0 - float(boost_start_level))
            / max(9.0 - float(boost_start_level), 1.0),
            0.0,
            1.0,
        )
        return penalty * stair_gate * (1.0 + float(high_difficulty_boost) * difficulty_gate)

    def _reward_stair_transition_stability(
        self,
        lateral_deadband: float = 0.06,
        lateral_scale: float = 0.18,
        roll_deadband: float = 0.12,
        roll_scale: float = 0.24,
        yaw_deadband: float = 0.30,
        yaw_scale: float = 0.55,
        impact_weight: float = 0.35,
        incline_threshold: float = 0.08,
        transition_hold_steps: int = 30,
    ):
        """Penalize sideways drift and impact only around stair transitions.

        Pitch is intentionally not penalized here: a pronounced pitch response
        is necessary for climbing and descending.  The term instead targets
        the failure modes that transfer poorly to hardware: lateral slip,
        roll, abrupt yaw and hard landings at the first/last stair edge.
        """
        asset = self._get_robot_asset()
        gate = self._stair_context_gate()
        # A height scan stops reporting the ramp/stair as soon as the front of
        # the robot reaches flat ground, exactly when the hind legs are still
        # descending and the real robot is most likely to pitch forward.  Keep
        # a short, per-environment recovery gate after either a stair edge or a
        # measured incline.  This uses only proprioception available on the
        # robot and therefore does not introduce a privileged sim-only signal.
        projected_gravity = getattr(asset.data, "projected_gravity_b", None)
        if projected_gravity is not None:
            incline = torch.abs(projected_gravity[:, 0]) > float(incline_threshold)
        else:
            incline = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.env.device)
        active = (gate > 0.35) | incline
        hold = getattr(self.env, "_transition_recovery_hold", None)
        if hold is None or hold.shape[0] != self.env.num_envs:
            hold = torch.zeros(self.env.num_envs, dtype=torch.long, device=self.env.device)
        hold = torch.where(
            active,
            torch.full_like(hold, max(int(transition_hold_steps), 0)),
            torch.clamp(hold - 1, min=0),
        )
        hold = torch.where(self._done_mask(), torch.zeros_like(hold), hold)
        self.env._transition_recovery_hold = hold
        recovery_gate = hold.float() / max(float(transition_hold_steps), 1.0)
        gate = torch.maximum(gate, recovery_gate)
        roll, _ = self._quat_to_roll_pitch(asset.data.root_quat_w)
        lateral = torch.relu(torch.abs(asset.data.root_lin_vel_b[:, 1]) - float(lateral_deadband))
        lateral = torch.square(lateral / max(float(lateral_scale), 1.0e-6))
        roll_excess = torch.relu(torch.abs(roll) - float(roll_deadband))
        roll_excess = torch.square(roll_excess / max(float(roll_scale), 1.0e-6))
        yaw = torch.relu(torch.abs(asset.data.root_ang_vel_b[:, 2]) - float(yaw_deadband))
        yaw = torch.square(yaw / max(float(yaw_scale), 1.0e-6))
        impact = self._reward_touchdown_impact()
        penalty = lateral + roll_excess + yaw + float(impact_weight) * impact
        return gate * torch.clamp(penalty, max=3.0)

    def _reward_goal_braking(
        self,
        slow_radius: float = 1.5,
        stop_radius: float = 0.6,
        max_decel: float = 0.30,
    ):
        """Penalize entering the goal region too fast to stop safely."""
        asset = self._get_robot_asset()
        _, distance, direction = self._goal_vector_body()
        radial_speed = torch.sum(asset.data.root_lin_vel_b[:, :2] * direction, dim=1)
        remaining = torch.clamp(distance - float(stop_radius), min=0.0)
        allowed = torch.sqrt(2.0 * max(float(max_decel), 1.0e-6) * remaining)
        return (distance < float(slow_radius)).float() * torch.square(torch.relu(radial_speed - allowed))

    def _reward_goal_backtrack_penalty(
        self,
        deadband: float = 0.02,
        regression_scale: float = 1.5,
        max_regression_speed: float = 0.60,
        min_distance: float = 0.8,
        goal_switch_tolerance: float = 0.05,
    ):
        """Penalize both commanded-looking retreat and real distance regression.

        Velocity projection alone can be fooled by wall contact, lateral slip or
        circling.  The distance derivative makes the signal follow actual route
        progress while the validity mask prevents reset jumps from being scored.
        """
        robot = self._get_robot_asset()
        _, dist, goal_dir = self._goal_vector_body()
        projection = torch.sum(robot.data.root_lin_vel_b[:, :2] * goal_dir, dim=1)
        away_speed = torch.clamp(-(projection + float(deadband)), min=0.0)

        previous = getattr(self.env, "_goal_backtrack_prev_dist", None)
        valid = getattr(self.env, "_goal_backtrack_prev_valid", None)
        if previous is None or previous.shape != dist.shape:
            previous = dist.clone()
            valid = torch.zeros_like(dist, dtype=torch.bool)
        if valid is None or valid.shape != dist.shape:
            valid = torch.zeros_like(dist, dtype=torch.bool)

        # A track waypoint change can make the new distance jump even though the
        # robot moved correctly.  Never train that transition as backtracking.
        goal = getattr(self.env, "goal_positions", None)
        previous_goal = getattr(self.env, "_goal_backtrack_prev_goal", None)
        goal_changed = torch.zeros_like(dist, dtype=torch.bool)
        if isinstance(goal, torch.Tensor) and goal.shape[0] == dist.shape[0]:
            goal = goal[:, :2]
            if previous_goal is None or previous_goal.shape != goal.shape:
                goal_changed = torch.ones_like(dist, dtype=torch.bool)
            else:
                goal_changed = torch.norm(goal - previous_goal, dim=1) > float(goal_switch_tolerance)
            self.env._goal_backtrack_prev_goal = goal.clone()

        done = self._done_mask()
        sample_valid = valid & ~done & ~goal_changed
        regression_speed = torch.clamp(
            (dist - previous) / self._step_dt() - float(deadband),
            min=0.0,
            max=float(max_regression_speed),
        )
        regression_speed = torch.where(sample_valid, regression_speed, torch.zeros_like(regression_speed))
        away_speed = torch.where(sample_valid, away_speed, torch.zeros_like(away_speed))
        self.env._goal_backtrack_prev_dist = dist.clone()
        self.env._goal_backtrack_prev_valid = (~done).clone()

        penalty = torch.maximum(away_speed, float(regression_scale) * regression_speed)
        return penalty * (dist > float(min_distance)).float()

    def _reward_goal_distance(self, scale: float = 8.0):
        """Dense bounded reward that increases as the robot gets closer."""
        if not hasattr(self.env, "goal_positions") or self.env.goal_positions is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)
        _, dist = self._goal_delta_body()
        return torch.exp(-dist / max(scale, 1e-6))

    def _reward_task_complete(self, threshold: float = 0.6):
        """Large sparse completion reward aligned with the official goal radius."""
        if not hasattr(self.env, "goal_positions") or self.env.goal_positions is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)

        robot = self._get_robot_asset()
        robot_pos = robot.data.root_pos_w[:, :2]
        goal_pos = self.env.goal_positions[:, :2]
        dist = torch.norm(goal_pos - robot_pos, dim=1)
        inside = dist < threshold
        previous = getattr(self.env, "_task_complete_inside", torch.zeros_like(inside))
        event = inside & ~previous
        self.env._task_complete_inside = torch.where(self._done_mask(), torch.zeros_like(inside), inside)
        return event.float() / self._step_dt()

    def _reward_wall_proximity(
        self,
        obstacle_threshold: float = -0.20,
        front_cols: int = 7,
        body_y_start: int = 2,
        body_y_end: int = 14,
        wall_score_threshold: float = 0.18,
        temperature: float = 0.18,
        maze_goal_dist_gate: float = 14.0,
        maze_gate_obstacle_threshold: float = -0.30,
    ):
        """Small penalty for being close to wall-like geometry."""
        grid = self._height_grid()
        if grid is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)
        sector = grid[:, body_y_start:body_y_end, :front_cols]
        wall_score = self._wall_score_from_sector(sector, obstacle_threshold, temperature)
        gate = self._maze_context_gate(
            grid,
            goal_dist_gate=maze_goal_dist_gate,
            require_goal_phase=False,
            obstacle_threshold=maze_gate_obstacle_threshold,
            temperature=temperature,
        )
        return torch.clamp(wall_score - wall_score_threshold, min=0.0) * gate

    def _reward_wall_collision(
        self,
        obstacle_threshold: float = -0.35,
        front_cols: int = 3,
        body_y_start: int = 3,
        body_y_end: int = 13,
        wall_score_threshold: float = 0.55,
        temperature: float = 0.18,
        touch_penalty: float = 0.12,
        slow_speed: float = 0.15,
        impact_speed: float = 0.55,
        impact_penalty: float = 1.60,
        collision_penalty: float = 1.0,
        maze_goal_dist_gate: float = 14.0,
        maze_gate_obstacle_threshold: float = -0.30,
    ):
        """Speed-scaled wall penalty: touching slowly is cheap, ramming is expensive."""
        robot = self._get_robot_asset()
        grid = self._height_grid()
        if grid is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)
        sector = grid[:, body_y_start:body_y_end, :front_cols]
        wall_score = self._wall_score_from_sector(sector, obstacle_threshold, temperature)
        forward_speed = torch.clamp(robot.data.root_lin_vel_b[:, 0], min=0.0)
        wall_intensity = torch.clamp(
            (wall_score - wall_score_threshold) / max(1.0 - wall_score_threshold, 1e-6),
            min=0.0,
            max=1.0,
        )
        speed_ratio = torch.clamp(
            (forward_speed - slow_speed) / max(impact_speed - slow_speed, 1e-6),
            min=0.0,
            max=1.0,
        )
        penalty = (
            max(float(collision_penalty), float(touch_penalty))
            + max(float(impact_penalty), 0.0) * torch.square(speed_ratio)
        )
        gate = self._maze_context_gate(
            grid,
            goal_dist_gate=maze_goal_dist_gate,
            require_goal_phase=False,
            obstacle_threshold=maze_gate_obstacle_threshold,
            temperature=temperature,
        )
        # Strong close-range evidence must remain costly even when the visual
        # maze/stair classifier is uncertain. The gate only scales confidence.
        return wall_intensity * penalty * (0.25 + 0.75 * gate)

    def _reward_wall_stall_penalty(
        self,
        obstacle_threshold: float = -0.25,
        front_cols: int = 5,
        body_y_start: int = 3,
        body_y_end: int = 13,
        wall_score_threshold: float = 0.38,
        temperature: float = 0.18,
        still_speed: float = 0.12,
        goal_dist_threshold: float = 0.8,
        maze_goal_dist_gate: float = 14.0,
        maze_gate_obstacle_threshold: float = -0.30,
    ):
        """Penalty for waiting near a clear front wall or pillar.

        Slow contact is still allowed by wall_collision. This term only fires
        when the scan sees a strong blocker ahead and the body is barely moving,
        which matches the observed wall/pillar timeout failure mode.
        """
        robot = self._get_robot_asset()
        grid = self._height_grid()
        if grid is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)

        front_cols = max(1, min(int(front_cols), grid.shape[2]))
        sector = grid[:, body_y_start:body_y_end, :front_cols]
        wall_score = self._wall_score_from_sector(sector, obstacle_threshold, temperature)
        wall_intensity = torch.clamp(
            (wall_score - wall_score_threshold) / max(1.0 - wall_score_threshold, 1e-6),
            min=0.0,
            max=1.0,
        )

        body_speed = torch.linalg.norm(robot.data.root_lin_vel_b[:, :2], dim=1)
        _, goal_dist = self._goal_delta_body()
        stall_gate = (body_speed < still_speed).float() * (goal_dist > goal_dist_threshold).float()
        maze_gate = self._maze_context_gate(
            grid,
            goal_dist_gate=maze_goal_dist_gate,
            require_goal_phase=False,
            obstacle_threshold=maze_gate_obstacle_threshold,
            temperature=temperature,
        )
        # Keep a quarter-strength signal when the semantic maze classifier is
        # uncertain. A robot that is stationary against a close wall still
        # needs to learn that idling is unsafe, even if the wall is not yet a
        # clean corridor/dead-end pattern.
        return wall_intensity * stall_gate * (0.25 + 0.75 * maze_gate)

    def _persistent_side_block_state(
        self,
        obstacle_threshold: float = -0.22,
        lookahead_cols: int = 12,
        side_width: int = 3,
        wall_score_threshold: float = 0.12,
        temperature: float = 0.18,
        min_command: float = 0.10,
        still_speed: float = 0.08,
        min_progress: float = 0.002,
        context_threshold: float = 0.05,
        maze_gate_obstacle_threshold: float = -0.30,
        clearance_improvement: float = 0.04,
        grace_steps: int = 12,
    ):
        """Detect a commanded robot pinned against either side wall.

        Instantaneous proximity is intentionally insufficient.  The state only
        accumulates when a non-zero forward command produces neither body motion
        nor goal progress, so stopping safely beside a wall remains cheap while
        persistent side contact receives a clear learning signal.
        """
        frame_key = self._reward_frame_key()
        cached = getattr(self.env, "_persistent_side_block_cache", None)
        if (
            frame_key is not None
            and cached is not None
            and getattr(self.env, "_persistent_side_block_frame", None) == frame_key
        ):
            return cached

        grid = self._height_grid()
        _, distance = self._goal_delta_body()
        zeros = torch.zeros_like(distance)
        if grid is None:
            result = (zeros, zeros, zeros, zeros, zeros, zeros)
            self.env._persistent_side_block_cache = result
            self.env._persistent_side_block_frame = frame_key
            return result

        cols = max(2, min(int(lookahead_cols), int(grid.shape[2])))
        side = max(1, min(int(side_width), max(int(grid.shape[1]) // 2, 1)))
        wall_probability = torch.sigmoid(
            (float(obstacle_threshold) - grid[:, :, :cols])
            / max(float(temperature), 1.0e-6)
        )
        left_score = wall_probability[:, :side, :].mean(dim=(1, 2))
        right_score = wall_probability[:, -side:, :].mean(dim=(1, 2))
        side_delta = left_score - right_score
        raw_intensity = torch.maximum(left_score, right_score)
        intensity = torch.clamp(
            (raw_intensity - float(wall_score_threshold))
            / max(1.0 - float(wall_score_threshold), 1.0e-6),
            0.0,
            1.0,
        )

        robot = self._get_robot_asset()
        command = self._tracking_command("base_velocity")
        body_speed = torch.linalg.norm(robot.data.root_lin_vel_b[:, :2], dim=1)
        previous_distance = getattr(self.env, "_side_block_prev_distance", None)
        if previous_distance is None or previous_distance.shape != distance.shape:
            previous_distance = distance.clone()
        progress = previous_distance - distance

        previous_intensity = getattr(self.env, "_side_block_prev_intensity", None)
        if previous_intensity is None or previous_intensity.shape != intensity.shape:
            previous_intensity = intensity.clone()
        clearance_gain = previous_intensity - intensity

        counter = getattr(self.env, "_persistent_side_block_steps", None)
        if counter is None or counter.shape != distance.shape:
            counter = torch.zeros_like(distance, dtype=torch.long)
        previous_counter = counter.clone()
        done = self._done_mask()
        wall_context = self._maze_context_gate(
            grid,
            require_goal_phase=False,
            obstacle_threshold=float(maze_gate_obstacle_threshold),
            temperature=float(temperature),
            front_cols=cols,
        )
        active = (
            (command[:, 0] > float(min_command))
            & (body_speed < float(still_speed))
            & (progress < float(min_progress))
            & (intensity > 0.0)
            & (wall_context > float(context_threshold))
            & ~done
        )
        counter = torch.where(active, counter + 1, torch.zeros_like(counter))
        counter = torch.where(done, torch.zeros_like(counter), counter)

        escape_pulse = (
            (previous_counter > int(grace_steps))
            & (counter <= 1)
            & (
                (progress > max(float(min_progress), 0.004))
                | (clearance_gain > float(clearance_improvement))
            )
            & ~done
        ).float()

        self.env._side_block_prev_distance = distance.clone()
        self.env._side_block_prev_intensity = intensity.clone()
        self.env._persistent_side_block_steps = counter.clone()
        result = (
            intensity * wall_context,
            counter.float(),
            side_delta,
            progress,
            clearance_gain,
            escape_pulse,
        )
        self.env._persistent_side_block_cache = result
        self.env._persistent_side_block_frame = frame_key
        return result

    def _reward_side_wall_stuck(
        self,
        grace_steps: int = 12,
        ramp_steps: int = 50,
        penalty_floor: float = 0.25,
        **kwargs,
    ):
        """Apply a delayed, increasing cost only to confirmed side-wall stalls."""
        intensity, blocked_steps, _, _, _, _ = self._persistent_side_block_state(
            grace_steps=grace_steps,
            **kwargs,
        )
        persistence = torch.clamp(
            torch.relu(blocked_steps - float(grace_steps))
            / max(float(ramp_steps), 1.0),
            0.0,
            1.0,
        )
        confirmed = (blocked_steps > float(grace_steps)).float()
        severity = float(penalty_floor) + (1.0 - float(penalty_floor)) * intensity
        return confirmed * persistence * severity

    def _reward_side_wall_escape(
        self,
        grace_steps: int = 12,
        target_yaw_rate: float = 0.40,
        yaw_sigma: float = 0.30,
        progress_scale: float = 0.012,
        clearance_scale: float = 0.06,
        release_bonus: float = 0.75,
        **kwargs,
    ):
        """Reward a learned turn away from the pinning wall and real release."""
        intensity, blocked_steps, side_delta, progress, clearance_gain, escape_pulse = (
            self._persistent_side_block_state(grace_steps=grace_steps, **kwargs)
        )
        desired_yaw = -torch.sign(side_delta) * float(target_yaw_rate)
        actual_yaw = self._get_robot_asset().data.root_ang_vel_b[:, 2]
        turn_tracking = torch.exp(
            -torch.square(actual_yaw - desired_yaw)
            / max(float(yaw_sigma) ** 2, 1.0e-6)
        )
        progress_signal = torch.clamp(
            progress / max(float(progress_scale), 1.0e-4), 0.0, 1.0
        )
        clearance_signal = torch.clamp(
            clearance_gain / max(float(clearance_scale), 1.0e-4), 0.0, 1.0
        )
        confirmed = (blocked_steps > float(grace_steps)).float()
        dense = confirmed * intensity * turn_tracking * (
            0.15 + 0.40 * progress_signal + 0.45 * clearance_signal
        )
        return dense + escape_pulse * float(release_bonus) * turn_tracking

    def _persistent_front_block_state(
        self,
        obstacle_threshold: float = -0.30,
        front_cols: int = 7,
        body_y_start: int = 3,
        body_y_end: int = 13,
        wall_score_threshold: float = 0.24,
        temperature: float = 0.18,
        min_command: float = 0.10,
        slow_speed: float = 0.16,
        min_progress: float = 0.002,
        context_threshold: float = 0.05,
        maze_gate_obstacle_threshold: float = -0.30,
    ):
        """Detect persistent wall pushing without treating stairs as walls."""
        # Some Kaiwu/Isaac wrappers do not expose ``common_step_counter`` (or
        # keep it at -1).  Using that value as the cache key freezes the
        # detector after its first call, while incrementing a local tick on
        # every call advances it three times per simulator step (the three
        # reward terms call this routine).  Prefer a simulator-owned episode
        # counter so all callers see the same frame and distance progress is
        # not averaged away.
        raw_step = getattr(self.env, "common_step_counter", None)
        try:
            step = int(raw_step) if raw_step is not None else -1
        except (TypeError, ValueError):
            step = -1
        if step < 0:
            episode_buf = getattr(self.env, "episode_length_buf", None)
            if torch.is_tensor(episode_buf) and episode_buf.numel() > 0:
                # The sum is stable for all reward calls in one frame and
                # changes monotonically even with vectorised environments.
                step = int(episode_buf.detach().to(device="cpu", dtype=torch.int64).sum().item())
            else:
                raw_alt = getattr(self.env, "_step_count", None)
                try:
                    step = int(raw_alt) if raw_alt is not None else -1
                except (TypeError, ValueError):
                    step = -1
        if step < 0:
            # Last-resort compatibility path.  Keep a stable cache for the
            # current call group rather than changing the key on every term.
            step = int(getattr(self.env, "_persistent_front_block_tick", 0))
        cached = getattr(self.env, "_persistent_front_block_cache", None)
        if cached is not None and getattr(self.env, "_persistent_front_block_step", None) == step:
            return cached

        grid = self._height_grid()
        _, distance = self._goal_delta_body()
        zeros = torch.zeros_like(distance)
        if grid is None:
            result = (zeros, zeros, zeros, zeros)
            self.env._persistent_front_block_progress = zeros.clone()
            self.env._persistent_front_block_cache = result
            self.env._persistent_front_block_step = step
            return result

        robot = self._get_robot_asset()
        cols = max(1, min(int(front_cols), grid.shape[2]))
        sector = grid[:, body_y_start:body_y_end, :cols]
        wall_score = self._wall_score_from_sector(sector, obstacle_threshold, temperature)
        wall_intensity = torch.clamp(
            (wall_score - float(wall_score_threshold)) / max(1.0 - float(wall_score_threshold), 1.0e-6),
            0.0,
            1.0,
        )
        command = self._tracking_command("base_velocity")
        body_speed = torch.linalg.norm(robot.data.root_lin_vel_b[:, :2], dim=1)
        previous = getattr(self.env, "_persistent_block_prev_distance", None)
        if previous is None or previous.shape != distance.shape:
            previous = distance.clone()
        progress = previous - distance
        # Keep the measured goal-distance progress available to the recovery
        # terms.  A one-shot transition signal is too sparse to teach escape
        # behaviour; the continuous signal below is still grounded in actual
        # progress, so spinning in place cannot earn it.
        self.env._persistent_front_block_progress = progress.clone()
        previous_counter = getattr(self.env, "_persistent_front_block_steps", None)
        if previous_counter is None or previous_counter.shape != distance.shape:
            previous_counter = torch.zeros_like(distance, dtype=torch.long)
        done = self._done_mask()
        self.env._persistent_block_prev_distance = distance.clone()

        # Use the same wall-shape classifier as the proximity brake.  The old
        # ``1 - stair_gate`` path could classify a wall as a stair and suppress
        # the counter forever, which made all persistent-block rewards zero.
        wall_context = self._maze_context_gate(
            grid,
            require_goal_phase=False,
            obstacle_threshold=float(maze_gate_obstacle_threshold),
            temperature=float(temperature),
            front_cols=max(int(front_cols), 10),
        )
        active = (
            (command[:, 0] > float(min_command))
            & (body_speed < float(slow_speed))
            & (progress < float(min_progress))
            & (wall_intensity > 0.0)
            & ~done
        )
        active_strength = active.float() * wall_intensity * wall_context
        counter = getattr(self.env, "_persistent_front_block_steps", None)
        if counter is None or counter.shape != distance.shape:
            counter = torch.zeros_like(distance, dtype=torch.long)
        counter = torch.where(
            active_strength > float(context_threshold),
            counter + 1,
            torch.zeros_like(counter),
        )
        counter = torch.where(done, torch.zeros_like(counter), counter)
        self.env._persistent_front_block_steps = counter.clone()

        # Emit a one-step transition signal when the policy actually escapes a
        # confirmed block.  This is deliberately based on distance progress,
        # not merely on yaw, so spinning in front of a wall cannot earn the
        # same credit as moving out of the dead-end.
        escape_pulse = (
            (previous_counter > 8)
            & (counter <= 1)
            & (progress > max(float(min_progress), 0.004))
            & ~done
        ).float()

        result = (active_strength, counter.float(), torch.abs(command[:, 2]), escape_pulse)
        self.env._persistent_front_block_cache = result
        self.env._persistent_front_block_step = step
        return result

    def _reward_persistent_wall_push(
        self,
        grace_steps: int = 12,
        ramp_steps: int = 55,
        penalty_floor: float = 0.20,
        **kwargs,
    ):
        """Strongly penalize continuing to push a wall after a reaction window."""
        intensity, blocked_steps, _, _ = self._persistent_front_block_state(**kwargs)
        persistence = torch.clamp(
            torch.relu(blocked_steps - float(grace_steps)) / max(float(ramp_steps), 1.0),
            0.0,
            1.0,
        )
        # Do not multiply the whole penalty by the (often very small) batch
        # averaged wall score.  Once the temporal detector has confirmed a
        # persistent block, impose a useful minimum learning signal and retain
        # intensity only as the severity modulation.
        confirmed = (blocked_steps > float(grace_steps)).float()
        severity = float(penalty_floor) + (1.0 - float(penalty_floor)) * intensity
        return confirmed * persistence * severity

    def _reward_blocked_turn_recovery(
        self,
        grace_steps: int = 12,
        target_yaw_rate: float = 0.55,
        yaw_sigma: float = 0.35,
        min_turn_command: float = 0.12,
        reward_floor: float = 0.20,
        recovery_bonus: float = 0.35,
        progress_bonus: float = 0.80,
        progress_scale: float = 0.012,
        **kwargs,
    ):
        """Reward a controlled escape turn only when navigation requests it."""
        intensity, blocked_steps, turn_command, escape_pulse = self._persistent_front_block_state(**kwargs)
        actual_yaw = torch.abs(self._get_robot_asset().data.root_ang_vel_b[:, 2])
        target = torch.clamp(turn_command, min=float(min_turn_command), max=float(target_yaw_rate))
        tracking = torch.exp(-torch.square(actual_yaw - target) / max(float(yaw_sigma) ** 2, 1.0e-6))
        gate = (blocked_steps > float(grace_steps)).float() * (turn_command > float(min_turn_command)).float()
        strength = float(reward_floor) + (1.0 - float(reward_floor)) * intensity
        progress = getattr(self.env, "_persistent_front_block_progress", torch.zeros_like(blocked_steps))
        progress_signal = torch.clamp(progress / max(float(progress_scale), 1.0e-4), 0.0, 1.0)
        # Do not wait for a positive distance delta before giving any credit:
        # a blocked robot must first turn, then make progress.  The progress
        # term still dominates once it starts escaping, while the small base
        # signal teaches the first controlled turn instead of leaving this
        # reward effectively zero (as seen in the training charts).
        turn_signal = 0.20 + 0.80 * progress_signal
        dense_escape = gate * strength * tracking * turn_signal
        return dense_escape * float(progress_bonus) + escape_pulse * float(recovery_bonus) * tracking

    def _reward_deadend_escape(
        self,
        grace_steps: int = 12,
        target_yaw_rate: float = 0.55,
        yaw_sigma: float = 0.35,
        max_forward_speed: float = 0.12,
        reward_floor: float = 0.25,
        recovery_bonus: float = 0.60,
        progress_bonus: float = 1.20,
        progress_scale: float = 0.012,
        **kwargs,
    ):
        """Reward an in-place escape turn after persistent frontal blockage.

        Unlike ``blocked_turn_recovery``, this term does not wait for the
        navigation command to request yaw.  That makes a dead-end recoverable
        when the high-level command is still incorrectly pointing into a wall.
        The stair-context rejection in ``_persistent_front_block_state`` keeps
        this behaviour disabled on genuine stair approaches.
        """
        intensity, blocked_steps, _, escape_pulse = self._persistent_front_block_state(**kwargs)
        robot = self._get_robot_asset()
        actual_yaw = torch.abs(robot.data.root_ang_vel_b[:, 2])
        forward_speed = torch.clamp(robot.data.root_lin_vel_b[:, 0], min=0.0)
        yaw_tracking = torch.exp(
            -torch.square(actual_yaw - float(target_yaw_rate))
            / max(float(yaw_sigma) ** 2, 1.0e-6)
        )
        forward_gate = torch.exp(
            -torch.square(forward_speed / max(float(max_forward_speed), 1.0e-3))
        )
        persistence = torch.clamp(
            torch.relu(blocked_steps - float(grace_steps)) / max(float(grace_steps), 1.0),
            0.0,
            1.0,
        )
        strength = float(reward_floor) + (1.0 - float(reward_floor)) * intensity
        progress = getattr(self.env, "_persistent_front_block_progress", torch.zeros_like(blocked_steps))
        progress_signal = torch.clamp(progress / max(float(progress_scale), 1.0e-4), 0.0, 1.0)
        # A dead-end needs an initial turn before distance can improve.  Give a
        # bounded initiation signal, then increase it with measured progress;
        # this avoids both zero-gradient spinning and rewarding idle yaw.
        turn_signal = 0.15 + 0.85 * progress_signal
        dense_escape = persistence * strength * yaw_tracking * forward_gate * turn_signal
        return dense_escape * float(progress_bonus) + escape_pulse * float(recovery_bonus) * yaw_tracking

    def _reward_wall_proximity_brake(
        self,
        obstacle_threshold: float = -0.20,
        front_cols: int = 10,
        body_y_start: int = 2,
        body_y_end: int = 14,
        wall_score_threshold: float = 0.12,
        temperature: float = 0.18,
        safe_speed: float = 0.18,
        maze_goal_dist_gate: float = 20.0,
        maze_gate_obstacle_threshold: float = -0.30,
    ):
        """Penalize excessive forward speed near wall-like geometry.

        This is deliberately a speed penalty, not a turning heuristic: distant
        geometry first causes braking, while the persistent-block terms decide
        whether an escape turn is needed. Stair-shaped scans are rejected by
        the shared maze context gate.
        """
        robot = self._get_robot_asset()
        grid = self._height_grid()
        if grid is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)
        cols = max(1, min(int(front_cols), grid.shape[2]))
        sector = grid[:, body_y_start:body_y_end, :cols]
        wall_score = self._wall_score_from_sector(sector, obstacle_threshold, temperature)
        wall_intensity = torch.clamp(
            (wall_score - float(wall_score_threshold))
            / max(1.0 - float(wall_score_threshold), 1.0e-6),
            0.0,
            1.0,
        )
        gate = self._maze_context_gate(
            grid,
            goal_dist_gate=maze_goal_dist_gate,
            require_goal_phase=False,
            obstacle_threshold=maze_gate_obstacle_threshold,
            temperature=temperature,
        )
        forward_speed = torch.clamp(robot.data.root_lin_vel_b[:, 0], min=0.0)
        # Normalize so a realistic 0.3--0.5 m/s approach produces an O(1)
        # learning signal instead of the previous ~1e-5 chart values.
        overspeed = torch.clamp(
            torch.relu(forward_speed - float(safe_speed))
            / max(float(safe_speed), 0.05),
            0.0,
            1.0,
        )
        overspeed = torch.square(overspeed)
        return wall_intensity * overspeed * gate

    def _reward_obstacle_clearance(
        self,
        obstacle_threshold: float = -0.24,
        front_cols: int = 12,
        body_y_start: int = 2,
        body_y_end: int = 14,
        wall_score_threshold: float = 0.10,
        temperature: float = 0.20,
        safe_speed: float = 0.16,
        impact_speed: float = 0.52,
        maze_goal_dist_gate: float = 20.0,
        maze_gate_obstacle_threshold: float = -0.30,
    ):
        """Dense near-obstacle shaping for learning to turn before contact.

        The old collision/stall terms only fired after contact or after a long
        timeout.  This term is continuous: a wall-like front sector produces a
        small penalty that grows with forward speed.  The soft maze gate keeps
        stair geometry from being treated as a wall while still preserving a
        useful gradient in front of real obstacles.
        """
        robot = self._get_robot_asset()
        grid = self._height_grid()
        if grid is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)

        cols = max(1, min(int(front_cols), int(grid.shape[2])))
        y0 = max(0, min(int(body_y_start), int(grid.shape[1]) - 1))
        y1 = max(y0 + 1, min(int(body_y_end), int(grid.shape[1])))
        sector = grid[:, y0:y1, :cols]
        wall_score = self._wall_score_from_sector(sector, obstacle_threshold, temperature)
        wall_intensity = torch.clamp(
            (wall_score - float(wall_score_threshold))
            / max(1.0 - float(wall_score_threshold), 1.0e-6),
            0.0,
            1.0,
        )
        speed = torch.clamp(robot.data.root_lin_vel_b[:, 0], min=0.0)
        speed_ratio = torch.clamp(
            (speed - float(safe_speed))
            / max(float(impact_speed) - float(safe_speed), 0.05),
            0.0,
            1.0,
        )
        # Preserve a small gradient even while slowing down; otherwise the
        # policy can learn to freeze in front of a wall.
        speed_factor = 0.20 + 0.80 * torch.square(speed_ratio)
        gate = self._maze_context_gate(
            grid,
            goal_dist_gate=maze_goal_dist_gate,
            require_goal_phase=False,
            obstacle_threshold=maze_gate_obstacle_threshold,
            temperature=temperature,
            front_cols=max(cols, 10),
        )
        return wall_intensity * speed_factor * (0.25 + 0.75 * gate)

    def _reward_anticipatory_wall_risk(
        self,
        obstacle_threshold: float = -0.16,
        lookahead_cols: int = 16,
        body_y_start: int = 3,
        body_y_end: int = 13,
        top_depth_fraction: float = 0.25,
        risk_threshold: float = 0.06,
        temperature: float = 0.20,
        safe_speed: float = 0.10,
        impact_speed: float = 0.45,
        maze_gate_obstacle_threshold: float = -0.30,
        front_col_threshold: float = 0.40,
        front_depth_ratio: float = 0.20,
    ):
        """Dense cost for a wall entering the current forward trajectory.

        Averaging an entire scan hides a wall until it fills most near cells.
        This term averages across the body corridor first, then uses the
        strongest depth bands over the full look-ahead range. It therefore
        exposes risk while there is still room to turn, without prescribing a
        left/right steering rule.
        """
        robot = self._get_robot_asset()
        grid = self._height_grid()
        if grid is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)

        cols = max(2, min(int(lookahead_cols), int(grid.shape[2])))
        y0 = max(0, min(int(body_y_start), int(grid.shape[1]) - 1))
        y1 = max(y0 + 1, min(int(body_y_end), int(grid.shape[1])))
        sector = grid[:, y0:y1, :cols]
        wall_probability = torch.sigmoid(
            (float(obstacle_threshold) - sector) / max(float(temperature), 1.0e-6)
        )
        depth_risk = wall_probability.mean(dim=1)
        top_count = max(
            1,
            min(
                cols,
                int(round(cols * max(min(float(top_depth_fraction), 1.0), 0.05))),
            ),
        )
        trajectory_risk = torch.topk(depth_risk, k=top_count, dim=1).values.mean(dim=1)
        risk = torch.clamp(
            (trajectory_risk - float(risk_threshold))
            / max(1.0 - float(risk_threshold), 1.0e-6),
            0.0,
            1.0,
        )

        speed = torch.clamp(robot.data.root_lin_vel_b[:, 0], min=0.0)
        speed_ratio = torch.clamp(
            (speed - float(safe_speed))
            / max(float(impact_speed) - float(safe_speed), 0.05),
            0.0,
            1.0,
        )
        speed_factor = 0.20 + 0.80 * torch.square(speed_ratio)
        wall_gate = self._maze_context_gate(
            grid,
            require_goal_phase=False,
            obstacle_threshold=maze_gate_obstacle_threshold,
            temperature=temperature,
            front_cols=cols,
            front_col_threshold=front_col_threshold,
            front_depth_ratio=front_depth_ratio,
        )
        return risk * speed_factor * wall_gate

    def _reward_anticipatory_wall_turn(
        self,
        obstacle_threshold: float = -0.16,
        lookahead_cols: int = 16,
        body_y_start: int = 3,
        body_y_end: int = 13,
        side_band: int = 3,
        side_asymmetry_threshold: float = 0.08,
        temperature: float = 0.20,
        risk_threshold: float = 0.06,
        safe_speed: float = 0.10,
        target_yaw_rate: float = 0.35,
        yaw_sigma: float = 0.30,
        min_command: float = 0.10,
        maze_gate_obstacle_threshold: float = -0.30,
        front_col_threshold: float = 0.40,
        front_depth_ratio: float = 0.20,
    ):
        """Reward turning toward the more open side before front-wall contact.

        This is a signed, differentiable teaching signal rather than a runtime
        steering rule.  It activates only when the center trajectory is blocked
        and the left/right scan has a usable clearance difference.  If both
        sides are blocked, it provides no turn preference and the recovery
        rewards handle the dead end.
        """
        robot = self._get_robot_asset()
        grid = self._height_grid()
        if grid is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)

        cols = max(2, min(int(lookahead_cols), int(grid.shape[2])))
        y0 = max(0, min(int(body_y_start), int(grid.shape[1]) - 1))
        y1 = max(y0 + 1, min(int(body_y_end), int(grid.shape[1])))
        sector = grid[:, y0:y1, :cols]
        wall_probability = torch.sigmoid(
            (float(obstacle_threshold) - sector) / max(float(temperature), 1.0e-6)
        )
        depth_risk = wall_probability.mean(dim=1)
        top_count = max(1, min(cols, int(round(cols * 0.25))))
        trajectory_risk = torch.topk(depth_risk, k=top_count, dim=1).values.mean(dim=1)
        risk = torch.clamp(
            (trajectory_risk - float(risk_threshold))
            / max(1.0 - float(risk_threshold), 1.0e-6),
            0.0,
            1.0,
        )

        rows = sector.shape[1]
        band = max(1, min(int(side_band), max(rows // 2, 1)))
        left_wall = wall_probability[:, :band, :].mean(dim=(1, 2))
        right_wall = wall_probability[:, -band:, :].mean(dim=(1, 2))
        # Isaac body coordinates use +y to the left and +yaw to turn left.
        # Therefore a stronger left wall selects a negative yaw target.
        side_delta = left_wall - right_wall
        side_strength = torch.clamp(
            (torch.abs(side_delta) - float(side_asymmetry_threshold))
            / max(1.0 - float(side_asymmetry_threshold), 1.0e-6),
            0.0,
            1.0,
        )
        desired_yaw = -torch.sign(side_delta) * float(target_yaw_rate)

        wall_gate = self._maze_context_gate(
            grid,
            require_goal_phase=False,
            obstacle_threshold=maze_gate_obstacle_threshold,
            temperature=temperature,
            front_cols=cols,
            front_col_threshold=front_col_threshold,
            front_depth_ratio=front_depth_ratio,
        )
        command = self._tracking_command("base_velocity")
        forward_gate = (command[:, 0] >= float(min_command)).float()
        speed = torch.clamp(robot.data.root_lin_vel_b[:, 0], min=0.0)
        speed_gate = torch.clamp(
            (speed - float(safe_speed)) / max(float(safe_speed), 0.05),
            0.0,
            1.0,
        )
        actual_yaw = robot.data.root_ang_vel_b[:, 2]
        tracking = torch.exp(
            -torch.square(actual_yaw - desired_yaw)
            / max(float(yaw_sigma) ** 2, 1.0e-6)
        )
        return (
            risk
            * side_strength
            * wall_gate
            * forward_gate
            * (0.20 + 0.80 * speed_gate)
            * tracking
        )

    def _reward_safe_motion_commitment(
        self,
        command_name: str = "base_velocity",
        min_command: float = 0.10,
        min_expected_speed: float = 0.08,
        max_expected_speed: float = 0.16,
        turn_relief_wz: float = 0.30,
        turn_min_scale: float = 0.25,
        stair_min_scale: float = 0.50,
        max_tilt: float = 0.38,
        tilt_temperature: float = 0.05,
        goal_radius: float = 0.80,
        obstacle_threshold: float = -0.20,
        front_cols: int = 9,
        body_y_start: int = 4,
        body_y_end: int = 12,
        wall_score_threshold: float = 0.08,
        temperature: float = 0.18,
        maze_gate_obstacle_threshold: float = -0.30,
    ):
        """Penalize idling only while forward motion is currently safe.

        The policy must keep moving under a valid forward command, but this
        pressure is removed near a front wall and reduced while turning,
        placing a stair foothold, or recovering posture.  It therefore cannot
        be optimized by pushing harder into an obstacle.
        """
        robot = self._get_robot_asset()
        command = self._tracking_command(command_name)
        command_vx = torch.clamp(command[:, 0], min=0.0)
        actual_vx = robot.data.root_lin_vel_b[:, 0]

        expected = torch.clamp(
            command_vx,
            min=float(min_expected_speed),
            max=float(max_expected_speed),
        )
        turn_ratio = torch.clamp(
            torch.abs(command[:, 2]) / max(float(turn_relief_wz), 1.0e-6),
            0.0,
            1.0,
        )
        turn_scale = 1.0 - (1.0 - float(turn_min_scale)) * turn_ratio
        stair_gate = torch.clamp(self._stair_context_gate(), 0.0, 1.0)
        stair_scale = 1.0 - (1.0 - float(stair_min_scale)) * stair_gate
        expected = expected * turn_scale * stair_scale
        motion_pressure = turn_scale * stair_scale

        grid = self._height_grid()
        if grid is None:
            clear_gate = torch.ones(self.env.num_envs, device=self.env.device)
        else:
            cols = max(1, min(int(front_cols), int(grid.shape[2])))
            y0 = max(0, min(int(body_y_start), int(grid.shape[1]) - 1))
            y1 = max(y0 + 1, min(int(body_y_end), int(grid.shape[1])))
            wall_score = self._wall_score_from_sector(
                grid[:, y0:y1, :cols], obstacle_threshold, temperature
            )
            wall_intensity = torch.clamp(
                (wall_score - float(wall_score_threshold))
                / max(1.0 - float(wall_score_threshold), 1.0e-6),
                0.0,
                1.0,
            )
            maze_gate = self._maze_context_gate(
                grid,
                require_goal_phase=False,
                obstacle_threshold=maze_gate_obstacle_threshold,
                temperature=temperature,
                front_cols=max(cols, 10),
            )
            obstacle_risk = wall_intensity * (0.35 + 0.65 * maze_gate)
            clear_gate = 1.0 - torch.clamp(obstacle_risk, 0.0, 1.0)

        roll, pitch = self._quat_to_roll_pitch(robot.data.root_quat_w)
        tilt = torch.maximum(torch.abs(roll), torch.abs(pitch))
        posture_gate = torch.sigmoid(
            (float(max_tilt) - tilt) / max(float(tilt_temperature), 1.0e-6)
        )
        _, goal_distance = self._goal_delta_body()
        active = (
            (command_vx >= float(min_command))
            & (goal_distance > float(goal_radius))
            & ~self._done_mask()
        ).float()
        deficit = torch.clamp(
            (expected - actual_vx) / torch.clamp(expected, min=0.03),
            0.0,
            1.0,
        )
        return (
            torch.square(deficit)
            * active
            * clear_gate
            * posture_gate
            * motion_pressure
        )

    def _reward_open_space(
        self,
        obstacle_threshold: float = -0.35,
        front_cols: int = 8,
        body_y_start: int = 1,
        body_y_end: int = 15,
        maze_goal_dist_gate: float = 14.0,
        maze_gate_obstacle_threshold: float = -0.80,
    ):
        """Tiny reward for staying in locally open space."""
        grid = self._height_grid()
        if grid is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)
        sector = grid[:, body_y_start:body_y_end, :front_cols]
        gate = self._maze_context_gate(
            grid,
            goal_dist_gate=maze_goal_dist_gate,
            obstacle_threshold=maze_gate_obstacle_threshold,
        )
        return (sector > obstacle_threshold).float().mean(dim=(1, 2)) * gate

    def _reward_corridor_centering(
        self,
        obstacle_threshold: float = -0.55,
        front_cols: int = 8,
        wall_score_threshold: float = 0.20,
        temperature: float = 0.18,
        center_band_half_width: int = 1,
        maze_goal_dist_gate: float = 14.0,
        maze_gate_obstacle_threshold: float = -0.80,
    ):
        """Penalize off-center walking only when both corridor walls are visible."""
        grid = self._height_grid()
        if grid is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)

        front_cols = max(1, min(int(front_cols), grid.shape[2]))
        row_wall_score = torch.sigmoid(
            (obstacle_threshold - grid[:, :, :front_cols]) / max(temperature, 1e-6)
        ).mean(dim=2)

        num_rows = row_wall_score.shape[1]
        row_idx = torch.arange(num_rows, device=grid.device, dtype=grid.dtype)
        center = 0.5 * float(num_rows - 1)
        half_width = max(float(center_band_half_width), 0.0)
        left_mask = row_idx < center - half_width
        right_mask = row_idx > center + half_width

        left_score = torch.where(left_mask.unsqueeze(0), row_wall_score, torch.zeros_like(row_wall_score))
        right_score = torch.where(right_mask.unsqueeze(0), row_wall_score, torch.zeros_like(row_wall_score))
        left_strength = left_score.max(dim=1).values
        right_strength = right_score.max(dim=1).values
        corridor_gate = ((left_strength > wall_score_threshold) & (right_strength > wall_score_threshold)).float()

        dist_to_center = torch.abs(row_idx - center).unsqueeze(0)
        left_weight = left_score * left_score
        right_weight = right_score * right_score
        left_dist = torch.sum(left_weight * dist_to_center, dim=1) / torch.clamp(
            left_weight.sum(dim=1), min=1e-6
        )
        right_dist = torch.sum(right_weight * dist_to_center, dim=1) / torch.clamp(
            right_weight.sum(dim=1), min=1e-6
        )
        imbalance = torch.abs(left_dist - right_dist) / torch.clamp(left_dist + right_dist, min=1e-6)
        maze_gate = self._maze_context_gate(
            grid,
            goal_dist_gate=maze_goal_dist_gate,
            obstacle_threshold=maze_gate_obstacle_threshold,
            temperature=temperature,
        )
        return corridor_gate * imbalance * maze_gate

    def _reward_directed_exploration(
        self,
        radius: float = 0.55,
        memory_size: int = 96,
        goal_heading_std: float = 1.0,
    ):
        """Tiny novelty reward, gated by target-facing direction.

        This prevents the policy from getting paid for random wandering away
        from the maze goal.
        """
        robot = self._get_robot_asset()
        pos = robot.data.root_pos_w[:, :2]
        num_envs = self.env.num_envs
        device = self.env.device

        if (
            not hasattr(self.env, "_rl_nav_visit_pos")
            or self.env._rl_nav_visit_pos.shape[0] != num_envs
            or self.env._rl_nav_visit_pos.shape[1] != memory_size
        ):
            self.env._rl_nav_visit_pos = torch.zeros(num_envs, memory_size, 2, device=device)
            self.env._rl_nav_visit_valid = torch.zeros(num_envs, memory_size, dtype=torch.bool, device=device)
            self.env._rl_nav_visit_ptr = torch.zeros(num_envs, dtype=torch.long, device=device)

        visit_pos = self.env._rl_nav_visit_pos
        valid = self.env._rl_nav_visit_valid
        dist_to_seen = torch.linalg.norm(visit_pos - pos.unsqueeze(1), dim=2)
        dist_to_seen = torch.where(valid, dist_to_seen, torch.full_like(dist_to_seen, 1e6))
        novel = dist_to_seen.min(dim=1).values > radius

        _, goal_dist, goal_dir = self._goal_vector_body()
        angle_error = torch.atan2(goal_dir[:, 1], goal_dir[:, 0])
        toward_goal_gate = torch.exp(-torch.square(angle_error / max(goal_heading_std, 1e-6)))
        # A maze often requires a short detour away from the direct bearing.
        # Keep a target-facing preference, but never suppress useful novelty.
        direction_gate = 0.25 + 0.75 * toward_goal_gate
        reward = novel.float() * direction_gate * (goal_dist > 1.0).float()

        ptr = self.env._rl_nav_visit_ptr
        env_ids = torch.arange(num_envs, device=device)
        if novel.any():
            add_ids = env_ids[novel]
            add_ptr = ptr[novel]
            visit_pos[add_ids, add_ptr] = pos[novel]
            valid[add_ids, add_ptr] = True
            ptr[novel] = (add_ptr + 1) % memory_size

        try:
            done = self.env.termination_manager.terminated | self.env.termination_manager.time_outs
            if done.any():
                visit_pos[done] = 0.0
                valid[done] = False
                ptr[done] = 0
        except Exception:
            pass

        return reward

    def _reward_maze_no_progress(
        self,
        improvement_epsilon: float = 0.18,
        grace_steps: int = 80,
        ramp_steps: int = 120,
        reset_steps: int = 300,
        goal_radius: float = 1.0,
        min_motion_speed: float = 0.10,
        goal_switch_tolerance: float = 0.05,
    ):
        """Penalize persistent physical stalls without punishing valid detours.

        Euclidean goal distance is not monotonic in a maze: a correct corridor
        can initially lead away from the goal.  Distance regression therefore
        must not be used as a large direct penalty.  This timer grows only when
        the robot is both not improving and barely moving; directed exploration
        supplies the separate incentive to choose new corridors.
        """
        _, distance = self._goal_delta_body()
        robot = self._get_robot_asset()
        planar_speed = torch.norm(robot.data.root_lin_vel_w[:, :2], dim=1)
        done = self._done_mask()
        best = getattr(self.env, "_maze_best_goal_distance", None)
        steps = getattr(self.env, "_maze_no_progress_steps", None)
        if best is None or best.shape != distance.shape:
            best = distance.clone()
        if steps is None or steps.shape != distance.shape:
            steps = torch.zeros_like(distance, dtype=torch.long)

        goal = getattr(self.env, "goal_positions", None)
        previous_goal = getattr(self.env, "_maze_no_progress_goal", None)
        goal_changed = torch.zeros_like(distance, dtype=torch.bool)
        if isinstance(goal, torch.Tensor) and goal.shape[0] == distance.shape[0]:
            goal = goal[:, :2]
            if previous_goal is None or previous_goal.shape != goal.shape:
                goal_changed = torch.ones_like(distance, dtype=torch.bool)
            else:
                goal_changed = torch.norm(goal - previous_goal, dim=1) > float(goal_switch_tolerance)
            self.env._maze_no_progress_goal = goal.clone()

        improved = distance < (best - float(improvement_epsilon))
        reset = improved | done | goal_changed
        stalled = (planar_speed < float(min_motion_speed)) & ~reset
        # Decay rather than instantly clear on a single noisy velocity sample.
        decayed = torch.clamp(steps - 2, min=0)
        steps = torch.where(reset, torch.zeros_like(steps), torch.where(stalled, steps + 1, decayed))
        periodic_reset = steps >= int(reset_steps)
        rebase = reset | periodic_reset
        best = torch.where(rebase, distance, torch.minimum(best, distance))
        steps = torch.where(periodic_reset, torch.zeros_like(steps), steps)
        self.env._maze_best_goal_distance = best.clone()
        self.env._maze_no_progress_steps = steps.clone()

        # Loops can occur before the final maze as well.  Stair traversal is
        # excluded because safe climbing need not reduce planar distance every
        # few frames.
        route_gate = 1.0 - torch.clamp(self._stair_context_gate(), 0.0, 1.0)
        penalty = torch.clamp(
            torch.relu(steps.float() - float(grace_steps)) / max(float(ramp_steps), 1.0),
            0.0,
            1.0,
        )
        return penalty * route_gate * (distance > float(goal_radius)).float()

    def _reward_wall_buffer(
        self,
        obstacle_threshold: float = -0.75,
        front_rows: int = 5,
        body_y_start: int = 3,
        body_y_end: int = 13,
        wall_score_threshold: float = 0.35,
        temperature: float = 0.18,
    ):
        """Penalize only clear wall-like front blocks.

        height_scan is not semantic: stairs and slopes also create height
        changes. This term therefore uses a stricter wall score instead of
        punishing every non-flat or narrow patch.
        """
        grid = self._height_grid()
        if grid is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)
        near = grid[:, body_y_start:body_y_end, :front_rows]
        wall_score = torch.sigmoid((obstacle_threshold - near) / max(temperature, 1e-6)).mean(dim=(1, 2))
        return torch.clamp(wall_score - wall_score_threshold, min=0.0)

    def _reward_forward_free_space(self, obstacle_threshold: float = -0.30, front_rows: int = 6,
                                   body_y_start: int = 3, body_y_end: int = 13):
        """Reward forward velocity scaled by front openness.

        When the path ahead is clear the robot gets full credit for forward
        speed; when blocked the reward is suppressed, discouraging wall-
        hugging that occasionally yields approach_goal progress.

        Pure visual gating  no nav_route_info.

        """
        robot = self._get_robot_asset()
        grid = self._height_grid()
        forward_speed = robot.data.root_lin_vel_b[:, 0].clamp(min=0.0)
        if grid is None:
            return forward_speed
        near = grid[:, body_y_start:body_y_end, :front_rows]
        open_score = (near > obstacle_threshold).float().mean(dim=(1, 2))
        return forward_speed * open_score

    def _reward_approach_goal(self):
        if not hasattr(self.env, "goal_positions") or self.env.goal_positions is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)

        _, current_dist = self._goal_delta_body()
        if (
            not hasattr(self.env, "_nav_previous_goal_dist")
            or self.env._nav_previous_goal_dist.shape != current_dist.shape
        ):
            self.env._nav_previous_goal_dist = current_dist.clone()
            self.env._nav_previous_goal_valid = torch.zeros(
                self.env.num_envs, dtype=torch.bool, device=self.env.device
            )

        if (
            not hasattr(self.env, "_nav_previous_goal_valid")
            or self.env._nav_previous_goal_valid.shape != current_dist.shape
        ):
            self.env._nav_previous_goal_valid = torch.zeros(
                self.env.num_envs, dtype=torch.bool, device=self.env.device
            )

        delta = current_dist - self.env._nav_previous_goal_dist
        term_mgr = self.env.termination_manager
        reset_mask = term_mgr.terminated | term_mgr.time_outs
        valid_mask = self.env._nav_previous_goal_valid & ~reset_mask
        delta = torch.where(valid_mask, delta, torch.zeros_like(delta))
        self.env._nav_previous_goal_dist = current_dist.clone()
        self.env._nav_previous_goal_valid = ~reset_mask
        return -delta

    def _reward_stuck_penalty(self, min_command: float = 0.15, still_speed: float = 0.08):
        robot = self._get_robot_asset()
        _, dist = self._goal_delta_body()
        cmd = self._tracking_command("base_velocity")
        cmd_speed = torch.linalg.norm(cmd[:, :2], dim=1)
        body_speed = torch.linalg.norm(robot.data.root_lin_vel_b[:, :2], dim=1)
        return ((cmd_speed > min_command) & (body_speed < still_speed) & (dist > 0.8)).float()

    def _reward_stuck_duration(
        self,
        min_command: float = 0.10,
        still_speed: float = 0.08,
        grace_steps: int = 25,
        ramp_steps: int = 75,
        stair_grace_steps: int = 12,
        stair_ramp_steps: int = 45,
        goal_radius: float = 0.8,
    ):
        """Increasing cost for sustained stalls, ignoring brief careful footholds."""
        asset = self._get_robot_asset()
        _, distance = self._goal_delta_body()
        command = self._tracking_command("base_velocity")
        commanded = torch.linalg.norm(command[:, :2], dim=1) > float(min_command)
        stopped = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1) < float(still_speed)
        active = commanded & stopped & (distance > float(goal_radius)) & ~self._done_mask()
        if not hasattr(self.env, "_real_stuck_steps") or self.env._real_stuck_steps.shape != distance.shape:
            self.env._real_stuck_steps = torch.zeros_like(distance, dtype=torch.long)
        self.env._real_stuck_steps = torch.where(
            active,
            self.env._real_stuck_steps + 1,
            torch.zeros_like(self.env._real_stuck_steps),
        )
        stair_gate = self._stair_context_gate()
        effective_grace = float(grace_steps) + stair_gate * (float(stair_grace_steps) - float(grace_steps))
        effective_ramp = float(ramp_steps) + stair_gate * (float(stair_ramp_steps) - float(ramp_steps))
        excess = torch.relu(self.env._real_stuck_steps.float() - effective_grace)
        return torch.clamp(excess / torch.clamp(effective_ramp, min=1.0), max=1.0)

    def _reward_navigation_time(self):
        return torch.ones(self.env.num_envs, device=self.env.device)

    def _reward_reach_goal(self, threshold: float = 0.6):
        """Reward for reaching the maze exit (returns 1.0 when distance < 0.6 m).
        distance < 0.6 m  1.0

        Note:
            The threshold must match the threshold of _goal_reached_termination
            in tools/unitree_rl_lab/.../velocity_env_cfg.py (currently 0.6 m),
            otherwise a "termination-reward dead zone" will appear.
            threshold  tools/unitree_rl_lab/.../velocity_env_cfg.py
            _goal_reached_termination  threshold  0.6 m
            "-"
        """
        if not hasattr(self.env, "goal_positions") or self.env.goal_positions is None:
            return torch.zeros(self.env.num_envs, device=self.env.device)

        robot = self._get_robot_asset()
        robot_pos = robot.data.root_pos_w[:, :2]
        goal_pos = self.env.goal_positions[:, :2]
        dist = torch.norm(goal_pos - robot_pos, dim=1)
        return (dist < threshold).float()
