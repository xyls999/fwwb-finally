#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace isaaclab
{

struct GoalCommandConfig181984
{
    bool enabled = true;
    float min_vx = 0.35f;
    float max_vx = 0.75f;
    float max_vy = 0.0f;
    float max_wz = 0.40f;
    float yaw_kp = 0.80f;
    float yaw_deadband_rad = 0.06f;
    float yaw_ema_alpha = 0.22f;
    float stop_distance = 0.20f;
    float stop_exit_distance = 0.50f;
    float slow_distance = 1.20f;
    float heading_slow_angle_rad = 0.90f;
    float min_heading_scale = 0.15f;
    bool distance_slow_enabled = false;
    bool heading_slow_enabled = false;
    float maze_goal_distance_m = 0.0f;
    float maze_max_vx = 0.75f;
    float goal_distance_feature_max_m = 20.0f;
};

// Stateful scalar equivalent of the GoalCommandAdapter saved in checkpoint
// 181984. The same accepted UWB sample must feed both this adapter and the
// ONNX goal port so the actor sees the goal/command correlation from training.
class GoalCommandAdapter181984
{
public:
    GoalCommandAdapter181984() = default;

    explicit GoalCommandAdapter181984(const GoalCommandConfig181984& config)
    {
        configure(config);
    }

    void configure(const GoalCommandConfig181984& config)
    {
        if (config.min_vx < 0.0f || config.min_vx > config.max_vx ||
            config.max_vx < 0.0f || config.max_vy < 0.0f ||
            config.max_wz < 0.0f || config.yaw_kp < 0.0f)
            throw std::invalid_argument("181984 command limits must be non-negative");
        if (config.yaw_ema_alpha < 0.0f || config.yaw_ema_alpha > 1.0f)
            throw std::invalid_argument("181984 yaw_ema_alpha must be in [0,1]");
        if (config.stop_exit_distance < config.stop_distance + 0.05f)
            throw std::invalid_argument("181984 stop exit distance is too small");
        if (config.slow_distance <= config.stop_distance)
            throw std::invalid_argument("181984 slow distance must exceed stop distance");
        if (config.heading_slow_angle_rad <= 0.0f)
            throw std::invalid_argument("181984 heading slow angle must be positive");
        if (config.min_heading_scale < 0.0f || config.min_heading_scale > 1.0f)
            throw std::invalid_argument("181984 min heading scale must be in [0,1]");
        if (config.maze_max_vx > config.max_vx)
            throw std::invalid_argument("181984 maze speed cannot exceed max_vx");
        if (config.goal_distance_feature_max_m <= 0.0f)
            throw std::invalid_argument("181984 goal distance scale must be positive");
        config_ = config;
        reset();
    }

    void reset()
    {
        goal_hold_ = false;
        yaw_command_ = 0.0f;
    }

    std::array<float, 3> update(float bearing_rad,
                                float planar_distance_m,
                                bool valid)
    {
        if (!config_.enabled || !valid || !std::isfinite(bearing_rad) ||
            !std::isfinite(planar_distance_m))
            return {0.0f, 0.0f, 0.0f};

        // Mirror the ONNX export wrapper exactly: XY features clamp
        // independently from raw planar range, while only the third feature
        // caps distance at 20 m.
        const float planar_distance = std::max(0.0f, planar_distance_m);
        const float distance = std::min(
            planar_distance, config_.goal_distance_feature_max_m);
        const float local_x_feature = std::clamp(
            planar_distance * std::cos(bearing_rad) / 10.0f, -1.0f, 1.0f);
        const float local_y_feature = std::clamp(
            planar_distance * std::sin(bearing_rad) / 10.0f, -1.0f, 1.0f);
        const float feature_bearing = std::atan2(local_y_feature,
                                                 local_x_feature);

        if (distance <= config_.stop_distance)
            goal_hold_ = true;
        else if (distance >= config_.stop_exit_distance)
            goal_hold_ = false;

        const float distance_scale = config_.distance_slow_enabled
            ? std::clamp(
                  (distance - config_.stop_distance) /
                      (config_.slow_distance - config_.stop_distance),
                  0.0f, 1.0f)
            : 1.0f;
        const float heading_scale = config_.heading_slow_enabled
            ? std::clamp(
                  1.0f - std::fabs(feature_bearing) /
                             config_.heading_slow_angle_rad,
                  config_.min_heading_scale, 1.0f)
            : 1.0f;
        const float speed_limit = distance < config_.maze_goal_distance_m
                                      ? config_.maze_max_vx
                                      : config_.max_vx;

        const float yaw_target =
            std::fabs(feature_bearing) <= config_.yaw_deadband_rad
                                     ? 0.0f
                                     : std::clamp(config_.yaw_kp * feature_bearing,
                                                  -config_.max_wz,
                                                  config_.max_wz);
        yaw_command_ += config_.yaw_ema_alpha * (yaw_target - yaw_command_);

        if (goal_hold_)
            return {0.0f, 0.0f, 0.0f};

        const float vx = std::clamp(
            speed_limit * distance_scale * heading_scale,
            config_.min_vx, speed_limit);
        const float vy = std::clamp(config_.max_vy * std::sin(feature_bearing),
                                    -config_.max_vy,
                                    config_.max_vy);
        return {vx, vy, yaw_command_};
    }

    bool goal_hold() const { return goal_hold_; }
    float yaw_command() const { return yaw_command_; }
    const GoalCommandConfig181984& config() const { return config_; }

private:
    GoalCommandConfig181984 config_{};
    bool goal_hold_ = false;
    float yaw_command_ = 0.0f;
};

} // namespace isaaclab
