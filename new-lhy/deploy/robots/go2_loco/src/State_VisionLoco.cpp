// Copyright (c) 2026.
// State_VisionLoco 实现，见同名头文件说明。
//
// 与 State_VisionNav.cpp 逐行一致，仅把推理核换成 LocoRunner / LocoOutput，
// 日志标签改为 [VisionLoco]。obs 装配、UWB、command_for_frame、诊断 CSV 全保留。

#include "State_VisionLoco.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <ctime>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <unistd.h>
#include <spdlog/spdlog.h>

namespace
{
constexpr int kDepthHeight = 180;
constexpr int kDepthWidth = 320;

inline long long unix_time_ms()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

inline std::string session_timestamp(std::time_t value)
{
    std::tm local{};
    localtime_r(&value, &local);
    char text[32];
    std::strftime(text, sizeof(text), "%Y%m%d_%H%M%S", &local);
    return text;
}

inline std::string json_escape(const std::string& value)
{
    std::string escaped;
    escaped.reserve(value.size() + 8);
    for (char c : value) {
        switch (c) {
        case '\\': escaped += "\\\\"; break;
        case '"': escaped += "\\\""; break;
        case '\n': escaped += "\\n"; break;
        case '\r': escaped += "\\r"; break;
        case '\t': escaped += "\\t"; break;
        default: escaped += c; break;
        }
    }
    return escaped;
}

inline std::string csv_escape(const std::string& value)
{
    if (value.find_first_of(",\"\r\n") == std::string::npos) return value;
    std::string escaped = "\"";
    for (char c : value) {
        if (c == '"') escaped += '"';
        escaped += c;
    }
    escaped += '"';
    return escaped;
}

// 安全检查：翻倒（与 isaaclab::mdp::bad_orientation 同式，基于 body 系投影重力 z 分量）
inline bool bad_orientation(const Eigen::Vector3f& proj_g, float limit_angle = 1.0f)
{
    const float z = std::clamp(-proj_g[2], -1.0f, 1.0f);
    return std::fabs(std::acos(z)) > limit_angle;
}

template <typename T>
T yaml_get(const YAML::Node& n, const char* key, T fallback)
{
    try { if (n[key]) return n[key].as<T>(); } catch (...) {}
    return fallback;
}

inline bool finite_and_bounded(const std::vector<float>& values, float abs_limit)
{
    for (float value : values)
        if (!std::isfinite(value) || std::fabs(value) > abs_limit) return false;
    return true;
}

inline float wrap_pi(float x)
{
    constexpr float kPi = 3.14159265358979323846f;
    while (x > kPi) x -= 2.0f * kPi;
    while (x < -kPi) x += 2.0f * kPi;
    return x;
}

inline float smooth_angle(float prev, float next, float alpha)
{
    return wrap_pi(prev + alpha * wrap_pi(next - prev));
}

template <typename Container>
void write_values(std::ofstream& out, const Container& values)
{
    for (const auto& value : values) out << ',' << value;
}

// 深度统计（归一化 [0,1]，0=无效/远；front box=中下方中央 96x72）
struct DepthStats { float invalid_frac, mean_valid, front_invalid, front_min, front_mean; };
inline DepthStats depth_stats(const std::vector<float>& d)
{
    const int H = 180, W = 320;
    long n_inval = 0, n_val = 0; double sum = 0;
    for (float v : d) { if (v <= 0.f) ++n_inval; else { sum += v; ++n_val; } }
    long fn = 0, finval = 0, fval = 0; double fsum = 0; float fmin = 1e9f;
    for (int y = 72; y < 144; ++y)
        for (int x = 112; x < 208; ++x) {
            float v = d[(size_t)y * W + x]; ++fn;
            if (v <= 0.f) ++finval; else { fsum += v; ++fval; if (v < fmin) fmin = v; }
        }
    (void)H;
    DepthStats r;
    r.invalid_frac  = d.empty() ? 0.f : (float)n_inval / d.size();
    r.mean_valid    = n_val ? (float)(sum / n_val) : 0.f;
    r.front_invalid = fn ? (float)finval / fn : 0.f;
    r.front_min     = fval ? fmin : 0.f;
    r.front_mean    = fval ? (float)(fsum / fval) : 0.f;
    return r;
}

// Persistent wall/dead-end detector. It observes the upper-middle image so
// lower stair risers are not confused with a vertical wall. Depth is d / 5 m.
struct EscapeDepthStats {
    bool front_warning = false;
    bool front_wall = false;
    float turn_sign = 1.0f;
    float warning_strength = 0.0f;
    float near_ratio = 0.0f;
    float core_near_ratio = 0.0f;
    float left_clear = 0.0f;
    float right_clear = 0.0f;
};
inline EscapeDepthStats escape_depth_stats(const std::vector<float>& d)
{
    constexpr int H = 180, W = 320;
    if (d.size() != static_cast<size_t>(H * W))
        return {};
    long front_n = 0, front_warning = 0, front_near = 0;
    long core_n = 0, core_warning = 0, core_near = 0;
    long left_n = 0, right_n = 0;
    double left_sum = 0.0, right_sum = 0.0;
    for (int y = 42; y < 118; ++y) {
        for (int x = 72; x < 248; ++x) {
            const float v = d[static_cast<size_t>(y) * W + x];
            if (v <= 0.015f) continue;
            if (x >= 112 && x < 208) {
                ++front_n;
                // Start slowing at roughly 1.10 m. This is deliberately an
                // occupancy test, so sparse depth noise cannot steer the dog.
                if (v < 0.22f) ++front_warning;
                // Depth is normalized by 5 m.  Detect a broad surface at
                // about 0.70 m, early enough to finish braking from 0.30 m/s.
                // The upper-middle ROI still excludes most floor/stair pixels.
                if (v < 0.14f) ++front_near;
            }
            // A box can be much narrower than a wall and never occupy 45% of
            // the wide front ROI.  Use an additional central collision lane,
            // with a slightly longer 0.80 m look-ahead distance.
            if (y >= 45 && y < 118 && x >= 132 && x < 188) {
                ++core_n;
                if (v < 0.20f) ++core_warning;
                if (v < 0.16f) ++core_near;
            }
            if (x < 150) { left_sum += v; ++left_n; }
            else if (x >= 170) { right_sum += v; ++right_n; }
        }
    }
    const float near_ratio = front_n ? static_cast<float>(front_near) / front_n : 0.0f;
    const float warning_ratio =
        front_n ? static_cast<float>(front_warning) / front_n : 0.0f;
    const float core_near_ratio =
        core_n ? static_cast<float>(core_near) / core_n : 0.0f;
    const float core_warning_ratio =
        core_n ? static_cast<float>(core_warning) / core_n : 0.0f;
    const float left_clear = left_n ? static_cast<float>(left_sum / left_n) : 0.0f;
    const float right_clear = right_n ? static_cast<float>(right_sum / right_n) : 0.0f;
    // log9 showed that the former 68% occupancy gate missed most obstacles.
    // Requiring 45% still rejects isolated near pixels, while detecting a wall
    // that occupies only part of the central image.
    const bool broad_wall = front_n > 1200 && near_ratio > 0.45f;
    const bool central_box = core_n > 700 && core_near_ratio > 0.30f;
    const bool broad_warning = front_n > 1200 && warning_ratio > 0.28f;
    const bool central_warning = core_n > 700 && core_warning_ratio > 0.18f;
    const float broad_strength = std::clamp(
        (warning_ratio - 0.20f) / 0.35f, 0.0f, 1.0f);
    const float central_strength = std::clamp(
        (core_warning_ratio - 0.12f) / 0.33f, 0.0f, 1.0f);
    return {broad_warning || central_warning,
            broad_wall || central_box,
            left_clear >= right_clear ? 1.0f : -1.0f,
            std::max(broad_strength, central_strength), near_ratio,
            core_near_ratio, left_clear, right_clear};
}
} // namespace

State_VisionLoco::State_VisionLoco(int state_mode, std::string state_string)
: FSMState(state_mode, state_string)
{
    auto cfg = param::config["FSM"][state_string];
    auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());

    // ---------- 读 deploy.yaml ----------
    auto dy = YAML::LoadFile((policy_dir / "params" / "deploy.yaml").string());

    joint_ids_map_     = dy["joint_ids_map"].as<std::vector<int>>();
    default_joint_pos_ = dy["default_joint_pos"].as<std::vector<float>>();
    stiffness_         = dy["stiffness"].as<std::vector<float>>();
    damping_           = dy["damping"].as<std::vector<float>>();
    step_dt_           = dy["step_dt"].as<float>();
    if (joint_ids_map_.size() != 12 || default_joint_pos_.size() != 12 ||
        stiffness_.size() != 12 || damping_.size() != 12) {
        throw std::runtime_error("deploy.yaml 的 Go2 关节数组必须全部为 12 维");
    }
    std::vector<int> ids = joint_ids_map_;
    std::sort(ids.begin(), ids.end());
    for (int i = 0; i < 12; ++i)
        if (ids[i] != i) throw std::runtime_error("joint_ids_map 必须是 0..11 的排列");

    // 动作 term
    auto ja = dy["actions"]["JointPositionAction"];
    try { act_scale_ = ja["scale"].as<float>(); }
    catch (...) { try { act_scale_ = ja["scale"][0].as<float>(); } catch (...) {} }
    try { act_offset_ = ja["offset"].as<std::vector<float>>(); }
    catch (...) { act_offset_ = default_joint_pos_; }
    if (act_offset_.size() != 12) act_offset_ = default_joint_pos_;
    try {
        auto c = ja["clip"].as<std::vector<float>>();
        if (c.size() >= 2) { act_clip_lo_ = c[0]; act_clip_hi_ = c[1]; }
    } catch (...) {}
    raw_action_clip_ = std::max(
        0.1f, yaml_get<float>(ja, "raw_clip", raw_action_clip_));

    target_lower_.assign(12, act_clip_lo_);
    target_upper_.assign(12, act_clip_hi_);
    if (cfg["safety"]) {
        auto safety = cfg["safety"];
        action_safety_enabled_ = yaml_get<bool>(
            safety, "enabled", action_safety_enabled_);
        raw_action_soft_limit_ = std::max(
            0.1f, yaml_get<float>(
                safety, "raw_action_soft_limit", raw_action_soft_limit_));
        raw_action_delta_limit_ = std::max(
            0.01f, yaml_get<float>(
                safety, "raw_action_delta_limit", raw_action_delta_limit_));
        bool have_lower = false;
        bool have_upper = false;
        try {
            auto values = safety["target_lower"].as<std::vector<float>>();
            if (values.size() == 12) {
                target_lower_ = values;
                have_lower = true;
            }
        } catch (...) {}
        try {
            auto values = safety["target_upper"].as<std::vector<float>>();
            if (values.size() == 12) {
                target_upper_ = values;
                have_upper = true;
            }
        } catch (...) {}
        if (action_safety_enabled_ && (!have_lower || !have_upper))
            throw std::runtime_error("VisionLoco safety target limits must have 12 values");
    }
    if (action_safety_enabled_) {
        for (int i = 0; i < 12; ++i)
            if (target_lower_[i] >= target_upper_[i])
                throw std::runtime_error("VisionLoco safety target lower must be below upper");
    }

    if (cfg["stair_recovery"]) {
        const auto r = cfg["stair_recovery"];
        auto& c = stair_recovery_config_;
        c.enabled = yaml_get<bool>(r, "enabled", c.enabled);
        c.min_command_vx = std::clamp(
            yaml_get<float>(r, "min_command_vx", c.min_command_vx), 0.05f, 0.50f);
        c.max_abs_wz = std::clamp(
            yaml_get<float>(r, "max_abs_wz", c.max_abs_wz), 0.05f, 1.0f);
        c.low_speed_vx = std::clamp(
            yaml_get<float>(r, "low_speed_vx", c.low_speed_vx), 0.005f, 0.15f);
        c.speed_filter_tau_s = std::clamp(
            yaml_get<float>(r, "speed_filter_tau_s", c.speed_filter_tau_s), 0.05f, 1.0f);
        c.startup_grace_s = std::clamp(
            yaml_get<float>(r, "startup_grace_s", c.startup_grace_s), 0.2f, 5.0f);
        c.blocked_confirm_s = std::clamp(
            yaml_get<float>(r, "blocked_confirm_s", c.blocked_confirm_s), 0.30f, 2.0f);
        c.blocked_max_progress_m = std::clamp(yaml_get<float>(
            r, "blocked_max_progress_m", c.blocked_max_progress_m), 0.005f, 0.10f);
        c.evidence_confirm_s = std::clamp(
            yaml_get<float>(r, "evidence_confirm_s", c.evidence_confirm_s), 0.06f, 1.0f);
        c.front_tracking_error_rad = std::clamp(yaml_get<float>(
            r, "front_tracking_error_rad", c.front_tracking_error_rad), 0.05f, 0.50f);
        c.front_force_threshold = std::max(1.0f, yaml_get<float>(
            r, "front_force_threshold", c.front_force_threshold));
        c.front_torque_threshold_nm = std::clamp(yaml_get<float>(
            r, "front_torque_threshold_nm", c.front_torque_threshold_nm), 5.0f, 50.0f);
        c.retract_s = std::clamp(
            yaml_get<float>(r, "retract_s", c.retract_s), 0.20f, 1.0f);
        c.settle_min_s = std::clamp(
            yaml_get<float>(r, "settle_min_s", c.settle_min_s), 0.10f, 1.0f);
        c.settle_timeout_s = std::clamp(yaml_get<float>(
            r, "settle_timeout_s", c.settle_timeout_s), c.settle_min_s, 2.0f);
        c.settle_joint_speed_rad_s = std::clamp(yaml_get<float>(
            r, "settle_joint_speed_rad_s", c.settle_joint_speed_rad_s), 0.10f, 3.0f);
        c.settle_max_joint_speed_rad_s = std::clamp(yaml_get<float>(
            r, "settle_max_joint_speed_rad_s", c.settle_max_joint_speed_rad_s),
            c.settle_joint_speed_rad_s, 5.0f);
        c.settle_max_tracking_error_rad = std::clamp(yaml_get<float>(
            r, "settle_max_tracking_error_rad", c.settle_max_tracking_error_rad),
            0.05f, c.emergency_tracking_error_rad);
        c.settle_body_ang_speed_rad_s = std::clamp(yaml_get<float>(
            r, "settle_body_ang_speed_rad_s", c.settle_body_ang_speed_rad_s),
            0.05f, 1.0f);
        c.settle_tilt = std::clamp(
            yaml_get<float>(r, "settle_tilt", c.settle_tilt), 0.05f, 0.40f);
        c.settle_min_support_feet = std::clamp(yaml_get<int>(
            r, "settle_min_support_feet", c.settle_min_support_feet), 2, 4);
        c.retry_vx = std::clamp(
            yaml_get<float>(r, "retry_vx", c.retry_vx), c.min_command_vx, 0.30f);
        c.retry_max_abs_wz = std::clamp(yaml_get<float>(
            r, "retry_max_abs_wz", c.retry_max_abs_wz), 0.02f, c.max_abs_wz);
        c.retry_grace_s = std::clamp(
            yaml_get<float>(r, "retry_grace_s", c.retry_grace_s), 0.10f, 1.0f);
        c.retry_timeout_s = std::clamp(yaml_get<float>(
            r, "retry_timeout_s", c.retry_timeout_s), c.retry_grace_s + 0.2f, 4.0f);
        c.retry_success_vx = std::clamp(yaml_get<float>(
            r, "retry_success_vx", c.retry_success_vx), c.low_speed_vx, 0.20f);
        c.retry_success_confirm_s = std::clamp(yaml_get<float>(
            r, "retry_success_confirm_s", c.retry_success_confirm_s), 0.10f, 1.0f);
        c.retry_success_distance_m = std::clamp(yaml_get<float>(
            r, "retry_success_distance_m", c.retry_success_distance_m), 0.02f, 0.30f);
        c.retry_blend_s = std::clamp(
            yaml_get<float>(r, "retry_blend_s", c.retry_blend_s), 0.10f, 0.60f);
        c.retry_thigh_gain = std::clamp(yaml_get<float>(
            r, "retry_thigh_gain", c.retry_thigh_gain), 1.0f, 1.10f);
        c.retry_calf_gain = std::clamp(yaml_get<float>(
            r, "retry_calf_gain", c.retry_calf_gain), 1.0f, 1.10f);
        c.release_s = std::clamp(
            yaml_get<float>(r, "release_s", c.release_s), 0.20f, 1.0f);
        c.rearm_progress_s = std::clamp(yaml_get<float>(
            r, "rearm_progress_s", c.rearm_progress_s), 1.0f, 10.0f);
        c.emergency_tracking_grace_s = std::clamp(yaml_get<float>(
            r, "emergency_tracking_grace_s", c.emergency_tracking_grace_s),
            0.20f, 3.0f);
        c.emergency_tracking_error_rad = std::clamp(yaml_get<float>(
            r, "emergency_tracking_error_rad", c.emergency_tracking_error_rad),
            c.front_tracking_error_rad + 0.05f, 0.80f);
        c.emergency_tracking_torque_nm = std::clamp(yaml_get<float>(
            r, "emergency_tracking_torque_nm", c.emergency_tracking_torque_nm),
            c.front_torque_threshold_nm, 50.0f);
        c.emergency_hard_tracking_error_rad = std::clamp(yaml_get<float>(
            r, "emergency_hard_tracking_error_rad",
            c.emergency_hard_tracking_error_rad),
            c.emergency_tracking_error_rad + 0.10f, 1.50f);
        c.emergency_torque_nm = std::clamp(yaml_get<float>(
            r, "emergency_torque_nm", c.emergency_torque_nm),
            c.emergency_tracking_torque_nm + 2.0f, 60.0f);
        c.emergency_tilt = std::clamp(yaml_get<float>(
            r, "emergency_tilt", c.emergency_tilt), c.settle_tilt + 0.05f, 0.70f);
        c.emergency_confirm_s = std::clamp(yaml_get<float>(
            r, "emergency_confirm_s", c.emergency_confirm_s), 0.04f, 0.50f);
        c.emergency_temperature_c = std::clamp(yaml_get<int>(
            r, "emergency_temperature_c", c.emergency_temperature_c), 50, 90);
        recovery_thigh_retract_delta_ = std::clamp(yaml_get<float>(
            r, "thigh_retract_delta_rad", recovery_thigh_retract_delta_), 0.05f, 0.35f);
        recovery_calf_flex_delta_ = std::clamp(yaml_get<float>(
            r, "calf_flex_delta_rad", recovery_calf_flex_delta_), 0.08f, 0.45f);
        recovery_support_force_threshold_ = std::max(1.0f, yaml_get<float>(
            r, "support_force_threshold", recovery_support_force_threshold_));
    }
    stair_recovery_.configure(stair_recovery_config_);

    // proprio 缩放
    auto ps = dy["proprio_scales"];
    if (ps) {
        sc_ang_vel_ = yaml_get(ps, "ang_vel", sc_ang_vel_);
        sc_proj_g_  = yaml_get(ps, "projected_gravity", sc_proj_g_);
        sc_velcmd_  = yaml_get(ps, "vel_cmd", sc_velcmd_);
        sc_jpos_    = yaml_get(ps, "joint_pos_rel", sc_jpos_);
        sc_jvel_    = yaml_get(ps, "joint_vel_rel", sc_jvel_);
        sc_lastact_ = yaml_get(ps, "last_action", sc_lastact_);
    }
    try {
        auto pc = dy["proprio_clip"].as<std::vector<float>>();
        if (pc.size() >= 2) proprio_clip_ = std::max(std::fabs(pc[0]), std::fabs(pc[1]));
    } catch (...) {}

    // ---------- goal / 外部命令源（config.yaml）----------
    goal_ = {0.0f, 0.0f, 2.0f, 0.0f};
    try { if (cfg["goal"]) goal_ = cfg["goal"].as<std::vector<float>>(); } catch (...) {}
    if (goal_.size() != 4) goal_ = {0.0f, 0.0f, 2.0f, 0.0f};
    command_source_ = yaml_get<std::string>(cfg, "command_source", "fixed");
    if (command_source_ != "fixed" && command_source_ != "uwb" &&
        command_source_ != "nav")
        throw std::runtime_error("command_source 必须是 fixed、uwb 或 nav");
    try {
        auto c = cfg["fixed_cmd"].as<std::vector<float>>();
        if (c.size() == 3) std::copy(c.begin(), c.end(), fixed_cmd_.begin());
    } catch (...) {}
    if (cfg["uwb"]) {
        auto u = cfg["uwb"];
        uwb_topic_ = yaml_get<std::string>(u, "topic", uwb_topic_);
        sport_topic_ = yaml_get<std::string>(u, "sport_state_topic", sport_topic_);
        goal_command_config_.enabled = yaml_get<bool>(
            u, "command_contract_enabled", goal_command_config_.enabled);
        goal_command_config_.max_vx = std::clamp(
            yaml_get<float>(u, "max_vx", goal_command_config_.max_vx), 0.0f, 0.80f);
        goal_command_config_.max_vy = std::clamp(
            yaml_get<float>(u, "max_vy", goal_command_config_.max_vy), 0.0f, 0.15f);
        goal_command_config_.max_wz = std::clamp(
            yaml_get<float>(u, "max_wz", goal_command_config_.max_wz), 0.0f, 1.0f);
        goal_command_config_.yaw_kp = std::max(
            0.0f, yaml_get<float>(u, "yaw_kp", goal_command_config_.yaw_kp));
        goal_command_config_.yaw_deadband_rad = std::clamp(
            yaml_get<float>(u, "yaw_deadband_rad",
                            goal_command_config_.yaw_deadband_rad),
            0.0f, 0.5f);
        goal_command_config_.yaw_ema_alpha = std::clamp(
            yaml_get<float>(u, "yaw_ema_alpha",
                            goal_command_config_.yaw_ema_alpha),
            0.0f, 1.0f);
        goal_command_config_.stop_distance = std::max(
            0.0f, yaml_get<float>(u, "stop_distance",
                                  goal_command_config_.stop_distance));
        goal_command_config_.stop_exit_distance = std::max(
            goal_command_config_.stop_distance + 0.05f,
            yaml_get<float>(u, "stop_exit_distance",
                            goal_command_config_.stop_exit_distance));
        goal_command_config_.slow_distance = std::max(
            goal_command_config_.stop_distance + 0.05f,
            yaml_get<float>(u, "slow_distance",
                            goal_command_config_.slow_distance));
        goal_command_config_.heading_slow_angle_rad = std::max(
            1.0e-3f, yaml_get<float>(u, "heading_slow_angle_rad",
                                    goal_command_config_.heading_slow_angle_rad));
        goal_command_config_.min_heading_scale = std::clamp(
            yaml_get<float>(u, "min_heading_scale",
                            goal_command_config_.min_heading_scale),
            0.0f, 1.0f);
        goal_command_config_.maze_goal_distance_m = std::max(
            0.0f, yaml_get<float>(u, "maze_goal_distance_m",
                                  goal_command_config_.maze_goal_distance_m));
        goal_command_config_.maze_max_vx = std::clamp(
            yaml_get<float>(u, "maze_max_vx", goal_command_config_.maze_max_vx),
            0.0f, goal_command_config_.max_vx);
        goal_command_config_.goal_distance_feature_max_m = std::max(
            0.1f, yaml_get<float>(u, "goal_distance_feature_max_m",
                                  goal_command_config_.goal_distance_feature_max_m));
        goal_command_adapter_.configure(goal_command_config_);

        // Mirrors retained for diagnostics and the disabled legacy controller.
        max_vx_ = goal_command_config_.max_vx;
        max_vy_ = goal_command_config_.max_vy;
        max_wz_ = goal_command_config_.max_wz;
        yaw_kp_ = goal_command_config_.yaw_kp;
        yaw_deadband_ = goal_command_config_.yaw_deadband_rad;
        uwb_bearing_alpha_ = std::clamp(
            yaml_get<float>(u, "bearing_filter_alpha", uwb_bearing_alpha_),
            0.02f, 1.0f);
        uwb_sign_flip_guard_ = std::clamp(
            yaml_get<float>(u, "sign_flip_guard", uwb_sign_flip_guard_),
            0.0f, 0.35f);
        stop_distance_ = goal_command_config_.stop_distance;
        stop_release_distance_ = goal_command_config_.stop_exit_distance;
        slow_distance_ = goal_command_config_.slow_distance;
        stop_joint_slew_rate_ = std::max(
            0.05f, yaml_get<float>(u, "stop_joint_slew_rate", stop_joint_slew_rate_));
        forward_posture_enabled_ = yaml_get<bool>(
            u, "forward_posture_enabled", forward_posture_enabled_);
        forward_posture_min_vx_ = std::clamp(yaml_get<float>(
            u, "forward_posture_min_vx", forward_posture_min_vx_), 0.05f, 0.8f);
        forward_posture_max_wz_ = std::clamp(yaml_get<float>(
            u, "forward_posture_max_wz", forward_posture_max_wz_), 0.02f, 0.8f);
        forward_posture_max_tilt_ = std::clamp(yaml_get<float>(
            u, "forward_posture_max_tilt", forward_posture_max_tilt_), 0.02f, 0.3f);
        forward_posture_blend_rate_ = std::clamp(yaml_get<float>(
            u, "forward_posture_blend_rate", forward_posture_blend_rate_), 0.1f, 5.0f);
        // Learned policy owns obstacle and stair decisions. Deployment must
        // not replace its goal or velocity command from depth heuristics.
        depth_escape_enabled_ = false;
        depth_warning_min_speed_scale_ = std::clamp(yaml_get<float>(
            u, "depth_warning_min_speed_scale", depth_warning_min_speed_scale_),
            0.10f, 0.80f);
        depth_warning_max_wz_ = std::clamp(yaml_get<float>(
            u, "depth_warning_max_wz", depth_warning_max_wz_), 0.02f, 0.20f);
        depth_escape_pivot_wz_ = std::clamp(yaml_get<float>(
            u, "depth_escape_pivot_wz", depth_escape_pivot_wz_), 0.10f, 0.35f);
        depth_escape_flip_s_ = std::clamp(yaml_get<float>(
            u, "depth_escape_flip_s", depth_escape_flip_s_), 0.80f, 4.00f);
        depth_escape_timeout_s_ = std::clamp(yaml_get<float>(
            u, "depth_escape_timeout_s", depth_escape_timeout_s_),
            depth_escape_flip_s_ + 1.0f, 8.0f);
        depth_escape_release_s_ = std::clamp(yaml_get<float>(
            u, "depth_escape_release_s", depth_escape_release_s_), 0.10f, 0.80f);
        policy_start_pose_gate_enabled_ = yaml_get<bool>(
            u, "policy_start_pose_gate_enabled", policy_start_pose_gate_enabled_);
        policy_start_pose_max_error_rad_ = std::clamp(yaml_get<float>(
            u, "policy_start_pose_max_error_rad", policy_start_pose_max_error_rad_),
            0.10f, 0.80f);
        policy_start_pose_max_tilt_ = std::clamp(yaml_get<float>(
            u, "policy_start_pose_max_tilt", policy_start_pose_max_tilt_),
            0.05f, 0.30f);
        policy_start_pose_confirm_s_ = std::clamp(yaml_get<float>(
            u, "policy_start_pose_confirm_s", policy_start_pose_confirm_s_),
            0.10f, 1.00f);
        policy_start_pose_timeout_s_ = std::clamp(yaml_get<float>(
            u, "policy_start_pose_timeout_s", policy_start_pose_timeout_s_),
            1.00f, 6.00f);
        policy_start_pose_hard_error_rad_ = std::clamp(yaml_get<float>(
            u, "policy_start_pose_hard_error_rad", policy_start_pose_hard_error_rad_),
            policy_start_pose_max_error_rad_ + 0.10f, 1.50f);
        policy_start_pose_hard_tilt_ = std::clamp(yaml_get<float>(
            u, "policy_start_pose_hard_tilt", policy_start_pose_hard_tilt_),
            policy_start_pose_max_tilt_ + 0.05f, 0.60f);
        try {
            auto offsets = u["forward_posture_offsets"].as<std::vector<float>>();
            if (offsets.size() == forward_posture_offsets_.size())
                std::copy(offsets.begin(), offsets.end(), forward_posture_offsets_.begin());
        } catch (...) {}
        turn_in_place_angle_ = std::clamp(
            yaml_get<float>(u, "turn_in_place_angle", turn_in_place_angle_),
            0.1f, 3.1415926f);
        uwb_stale_timeout_s_ = std::max(
            0.1f, yaml_get<float>(u, "stale_timeout", uwb_stale_timeout_s_));
        uwb_diagnostic_feedback_ =
            yaml_get<bool>(u, "diagnostic_feedback", uwb_diagnostic_feedback_);
        uwb_velocity_alpha_ = std::clamp(
            yaml_get<float>(u, "velocity_filter_alpha", uwb_velocity_alpha_),
            0.01f, 1.0f);
        uwb_goal_alpha_ = std::clamp(
            yaml_get<float>(u, "position_filter_alpha", uwb_goal_alpha_),
            0.01f, 1.0f);
        uwb_dropout_hold_s_ = std::max(
            0.0f, yaml_get<float>(u, "dropout_hold_s", uwb_dropout_hold_s_));
        uwb_initial_timeout_s_ = std::max(
            uwb_stale_timeout_s_,
            yaml_get<float>(u, "initial_signal_timeout_s", uwb_initial_timeout_s_));
        uwb_initial_valid_samples_ = yaml_get<int>(
            u, "initial_valid_samples", uwb_initial_valid_samples_);
        if (uwb_initial_valid_samples_ < 1 || uwb_initial_valid_samples_ > 100)
            throw std::runtime_error(
                "VisionLoco uwb.initial_valid_samples must be in [1, 100]");
        try {
            auto rates = u["cmd_slew_rate"].as<std::vector<float>>();
            if (rates.size() == 3)
                for (int i = 0; i < 3; ++i) cmd_slew_rate_[i] = std::max(0.01f, rates[i]);
        } catch (...) {}
    }

    // ---------- articulation（复用官方读取，已按策略序映射）----------
    robot_ = std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate);
    robot_->data.joint_ids_map.assign(joint_ids_map_.begin(), joint_ids_map_.end()); // vector<float>
    robot_->data.joint_pos.resize(joint_ids_map_.size());
    robot_->data.joint_vel.resize(joint_ids_map_.size());
    robot_->data.default_joint_pos =
        Eigen::VectorXf::Map(default_joint_pos_.data(), default_joint_pos_.size());
    robot_->data.joint_stiffness = stiffness_;
    robot_->data.joint_damping   = damping_;

    // ---------- ONNX runner ----------
    runner_ = std::make_unique<isaaclab::LocoRunner>(
        (policy_dir / "exported" / "policy.onnx").string());

    // ---------- 深度源 ----------
    std::string dsrc = "constant";
    float dval = 1.0f;
    if (cfg["depth"]) {
        dsrc = yaml_get<std::string>(cfg["depth"], "source", "constant");
        dval = yaml_get<float>(cfg["depth"], "constant_value", 1.0f);
        depth_max_age_s_ = std::max(
            0.05f, yaml_get<float>(cfg["depth"], "max_age_s", depth_max_age_s_));
        depth_initial_timeout_s_ = std::max(
            depth_max_age_s_,
            yaml_get<float>(cfg["depth"], "initial_timeout_s", depth_initial_timeout_s_));
    }
    if (dsrc == "realsense") {
#ifdef USE_REALSENSE
        depth_ = std::make_unique<vision_nav::RealSenseDepth>();
#else
        spdlog::critical("[VisionLoco] depth.source=realsense 但未编译 USE_REALSENSE；"
                         "拒绝启动策略。请打开 -DUSE_REALSENSE=ON 并安装 librealsense2-dev。");
        throw std::runtime_error(
            "VisionLoco depth.source=realsense requires a build with USE_REALSENSE");
#endif
    } else {
        depth_ = std::make_unique<vision_nav::ConstantDepth>(dval);
    }

    // SportModeState 只作为实际运动反馈；控制安全不依赖它是否发布。
    sport_sub_ = std::make_shared<
        unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::SportModeState_>>(sport_topic_);
    sport_sub_->InitChannel([this](const void* msg) { on_sport_state(msg); }, 1);

    if (command_source_ == "uwb" || uwb_diagnostic_feedback_) {
        uwb_sub_ = std::make_shared<
            unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::UwbState_>>(uwb_topic_);
        uwb_sub_->InitChannel([this](const void* msg) { on_uwb(msg); }, 1);
        utrack_ = std::make_unique<unitree::robot::go2::UtrackClient>();
        utrack_->SetTimeout(3.0f);
        utrack_->Init();
    }

    log_dir_ = (policy_dir / "logs").string();
    if (cfg["logging"]) {
        logging_enabled_ = yaml_get<bool>(cfg["logging"], "enabled", true);
        log_flush_every_ = std::max(1, yaml_get<int>(cfg["logging"], "flush_every", 50));
        telemetry_frame_hz_ = std::clamp(
            yaml_get<float>(cfg["logging"], "telemetry_frame_hz", telemetry_frame_hz_),
            1.0f, std::max(1.0f, 1.0f / step_dt_));
        depth_preview_hz_ = std::clamp(
            yaml_get<float>(cfg["logging"], "depth_preview_hz", depth_preview_hz_),
            0.1f, 10.0f);
        depth_preview_height_ = std::clamp(
            yaml_get<int>(cfg["logging"], "depth_preview_height", depth_preview_height_),
            8, kDepthHeight);
        depth_preview_width_ = std::clamp(
            yaml_get<int>(cfg["logging"], "depth_preview_width", depth_preview_width_),
            8, kDepthWidth);
        telemetry_retention_sessions_ = std::max(
            1, yaml_get<int>(cfg["logging"], "retention_sessions",
                             telemetry_retention_sessions_));
        telemetry_max_session_mb_ = std::max(
            64, yaml_get<int>(cfg["logging"], "max_session_mb",
                              telemetry_max_session_mb_));
        telemetry_model_label_ = yaml_get<std::string>(
            cfg["logging"], "model_label", telemetry_model_label_);
        telemetry_model_sha256_ = yaml_get<std::string>(
            cfg["logging"], "model_sha256", telemetry_model_sha256_);
        max_consecutive_errors_ =
            std::max(1, yaml_get<int>(cfg["logging"], "max_consecutive_errors", 5));
        max_raw_action_abs_ =
            std::max(1.0f, yaml_get<float>(cfg["logging"], "max_raw_action_abs", 20.0f));
    }
    telemetry_log_every_n_ = std::max(
        1, static_cast<int>(std::lround(1.0f / (step_dt_ * telemetry_frame_hz_))));
    telemetry_root_ = (std::filesystem::path(log_dir_) / "telemetry").string();

    // ---------- 安全转移：翻倒 → Passive ----------
    this->registered_checks.emplace_back(std::make_pair(
        [this]() -> bool {
            return orientation_bad_.load();
        },
        FSMStringMap.right.at("Passive")));
    this->registered_checks.emplace_back(std::make_pair(
        [this]() -> bool {
            return policy_fault_.load() &&
                   target_publish_sequence_.load() >=
                       policy_fault_after_publish_sequence_.load();
        },
        FSMStringMap.right.at("FixStand")));

    spdlog::info("[VisionLoco] 就绪：step_dt={:.3f}s scale={:.3f} source={} "
                 "goal=[{:.2f},{:.2f},{:.2f},{:.2f}] depth={} logging={}",
                 step_dt_, act_scale_, command_source_,
                 goal_[0], goal_[1], goal_[2], goal_[3],
                 dsrc, logging_enabled_);
    spdlog::info("[VisionLoco] depth watchdog: max_age={:.3f}s "
                 "initial_timeout={:.3f}s; runtime stale -> FixStand",
                 depth_max_age_s_, depth_initial_timeout_s_);
    if (command_source_ == "uwb") {
        spdlog::info(
            "[VisionLoco] initial UWB gate: {} consecutive valid callbacks; "
            "warning_after={:.3f}s (warning only)",
            uwb_initial_valid_samples_, uwb_initial_timeout_s_);
        spdlog::info(
            "[VisionLoco] 193386 command contract: max_vx={:.2f} maze_vx={:.2f} "
            "max_wz={:.2f} stop={:.2f}/{:.2f} slow={:.2f} yaw_ema={:.2f}",
            goal_command_config_.max_vx, goal_command_config_.maze_max_vx,
            goal_command_config_.max_wz, goal_command_config_.stop_distance,
            goal_command_config_.stop_exit_distance,
            goal_command_config_.slow_distance,
            goal_command_config_.yaw_ema_alpha);
    }
    if (action_safety_enabled_) {
        spdlog::info("[VisionLoco] action safety: raw_limit=+/-{:.2f} "
                     "raw_delta/frame={:.2f} physical_target_limits=enabled",
                     raw_action_soft_limit_, raw_action_delta_limit_);
    }
    spdlog::info(
        "[VisionLoco] entry/wall safety: pose_gate={} max_err={:.2f}rad "
        "hard_err={:.2f}rad max_tilt={:.2f} hard_tilt={:.2f} "
        "depth_escape={} warn_scale>={:.2f} warn_wz={:.2f} pivot_wz={:.2f} "
        "flip={:.1f}s timeout={:.1f}s release={:.2f}s",
        policy_start_pose_gate_enabled_, policy_start_pose_max_error_rad_,
        policy_start_pose_hard_error_rad_, policy_start_pose_max_tilt_,
        policy_start_pose_hard_tilt_, depth_escape_enabled_,
        depth_warning_min_speed_scale_, depth_warning_max_wz_,
        depth_escape_pivot_wz_, depth_escape_flip_s_,
        depth_escape_timeout_s_, depth_escape_release_s_);
    spdlog::info(
        "[VisionLoco] stair recovery: enabled={} block={:.2f}s vx<{:.3f} "
        "evidence_track>{:.2f}rad emergency_track>{:.2f}rad+tau>{:.1f}Nm "
        "hard>{:.2f}rad retract={:.2f}s retry={:.2f}m/s x1",
        stair_recovery_config_.enabled, stair_recovery_config_.blocked_confirm_s,
        stair_recovery_config_.low_speed_vx,
        stair_recovery_config_.front_tracking_error_rad,
        stair_recovery_config_.emergency_tracking_error_rad,
        stair_recovery_config_.emergency_tracking_torque_nm,
        stair_recovery_config_.emergency_hard_tracking_error_rad,
        stair_recovery_config_.retract_s, stair_recovery_config_.retry_vx);
    open_telemetry_session();
    update_telemetry_operation(
        isaaclab::TelemetryOperation::Inactive,
        "controller initialized; VisionLoco has not been entered");
    log_telemetry_event(
        "INFO", "CONTROLLER_START", "VisionLoco model and subscribers initialized",
        isaaclab::TelemetryOperation::Inactive);
}

State_VisionLoco::~State_VisionLoco()
{
    running_ = false;
    if (policy_thread_.joinable()) policy_thread_.join();
    if (depth_) depth_->stop();
    if (uwb_sub_) uwb_sub_->CloseChannel();
    if (sport_sub_) sport_sub_->CloseChannel();
    close_telemetry_session("destructor");
}

void State_VisionLoco::prune_telemetry_sessions()
{
    try {
        const std::filesystem::path root(telemetry_root_);
        if (!std::filesystem::exists(root)) return;
        std::vector<std::filesystem::path> sessions;
        for (const auto& entry : std::filesystem::directory_iterator(root)) {
            if (entry.is_directory() &&
                entry.path().filename().string().rfind("session_", 0) == 0)
                sessions.push_back(entry.path());
        }
        std::sort(sessions.begin(), sessions.end());
        while (sessions.size() >=
               static_cast<std::size_t>(telemetry_retention_sessions_)) {
            std::filesystem::remove_all(sessions.front());
            sessions.erase(sessions.begin());
        }
    } catch (const std::exception& e) {
        spdlog::warn("[VisionLoco] telemetry retention cleanup failed: {}", e.what());
    }
}

void State_VisionLoco::open_telemetry_session()
{
    if (!logging_enabled_) return;
    close_telemetry_session("reopened");
    try {
        std::filesystem::create_directories(telemetry_root_);
        prune_telemetry_sessions();

        const std::time_t now = std::time(nullptr);
        const std::string base = "session_" + session_timestamp(now) + "_pid" +
                                 std::to_string(static_cast<long long>(getpid()));
        telemetry_session_id_ = base;
        std::filesystem::path session =
            std::filesystem::path(telemetry_root_) / telemetry_session_id_;
        int suffix = 1;
        while (std::filesystem::exists(session)) {
            telemetry_session_id_ = base + "_" + std::to_string(suffix++);
            session = std::filesystem::path(telemetry_root_) / telemetry_session_id_;
        }
        std::filesystem::create_directories(session);
        telemetry_session_dir_ = session.string();
        telemetry_started_at_ = std::chrono::steady_clock::now();
        last_depth_preview_at_ = {};
        telemetry_rows_ = 0;
        telemetry_events_ = 0;
        telemetry_depth_frames_ = 0;
        last_depth_preview_sequence_ = 0;
        have_last_operation_ = false;

        diag_path_ = (session / "telemetry.csv").string();
        diag_.open(diag_path_, std::ios::out | std::ios::trunc);
        events_.open((session / "events.csv").string(), std::ios::out | std::ios::trunc);
        depth_preview_.open(
            (session / "depth_preview_u8.bin").string(),
            std::ios::out | std::ios::binary | std::ios::trunc);
        depth_index_.open(
            (session / "depth_index.csv").string(), std::ios::out | std::ios::trunc);
        if (!diag_ || !events_ || !depth_preview_ || !depth_index_)
            throw std::runtime_error("one or more telemetry files could not be opened");

        diag_ << "schema_version,frame,unix_ms,t_ms,operation_code,operation,"
                 "loop_ms,inference_ms,deadline_misses,consecutive_errors,publish_seq,"
                 "vx,vy,wz,vx_raw,vy_raw,wz_raw,"
                 "theory_vx,theory_vy,theory_wz,cmd_source,"
                 "uwb_beta,uwb_pitch,uwb_distance,uwb_yaw,"
                 "uwb_raw_beta,uwb_raw_pitch,uwb_raw_distance,uwb_raw_yaw,"
                 "uwb_valid,uwb_age_s,uwb_error,uwb_enabled,uwb_channel,"
                 "uwb_received,uwb_received_age_s,uwb_received_seq,uwb_initial_streak,"
                 "uwb_raw_planar_distance,uwb_base_yaw_valid,uwb_base_yaw,"
                 "uwb_velocity_valid,uwb_velocity_age_s,uwb_body_vx,uwb_body_vy,"
                 "uwb_control_active,uwb_stop_latched,uwb_closing,expected_closing,"
                 "closing_error,sport_valid,sport_age_s,sport_vx,sport_vy,sport_vz,"
                 "sport_wz,sport_err_vx,sport_err_vy,sport_err_wz,"
                 "feedback_source,feedback_valid,feedback_age_s,feedback_vx,feedback_vy,"
                 "feedback_vz,feedback_wz,feedback_err_vx,feedback_err_vy,feedback_err_wz,"
                 "clr_L,clr_F,clr_R,dep_inval,dep_meanv,front_inval,front_min,front_mean,"
                 "depth_fresh,depth_age_s,depth_seq,depth_restart_attempts,"
                 "depth_raw_valid_frac,depth_frame_number,raw_clip_count,"
                 "raw_rate_clip_count,target_clip_count,avx,avy,avz,pgx,pgy,pgz,"
                 "recovery_phase,recovery_retry,recovery_filtered_vx,"
                 "recovery_front_track_err,recovery_front_force,recovery_front_tau,"
                 "recovery_max_tau,recovery_max_temp,recovery_evidence,"
                 "recovery_policy_blend,recovery_gain_blend,recovery_blocked_leg,"
                 "recovery_support_feet";
        for (int i = 0; i < 4; ++i) diag_ << ",foot_force" << i;
        for (int i = 0; i < 4; ++i) diag_ << ",foot_force_est" << i;
        for (int i = 0; i < 12; ++i) diag_ << ",q" << i;
        for (int i = 0; i < 12; ++i) diag_ << ",dq" << i;
        for (int i = 0; i < 12; ++i) diag_ << ",tau_est" << i;
        for (int i = 0; i < 12; ++i) diag_ << ",temperature" << i;
        for (int i = 0; i < 12; ++i) diag_ << ",action" << i;
        for (int i = 0; i < 12; ++i) diag_ << ",safe_action" << i;
        for (int i = 0; i < 12; ++i) diag_ << ",target" << i;
        for (int i = 0; i < 12; ++i) diag_ << ",sent_target" << i;
        for (int i = 0; i < 12; ++i) diag_ << ",tracking_error" << i;
        for (int i = 0; i < 45; ++i) diag_ << ",proprio" << i;
        diag_ << '\n' << std::fixed << std::setprecision(6);

        events_ << "schema_version,unix_ms,t_ms,frame,severity,event,operation,detail\n"
                << std::fixed << std::setprecision(3);
        bool uwb_open_ok = false;
        {
            std::lock_guard<std::mutex> lk(sensor_mtx_);
            uwb_packets_.open(
                (session / "uwb_packets.csv").string(),
                std::ios::out | std::ios::trunc);
            uwb_packets_ << "schema_version,unix_ms,callback_seq,error,enabled,channel,"
                            "raw_beta,raw_pitch,raw_distance,raw_yaw,filtered_beta,"
                            "filtered_pitch,filtered_distance,filtered_yaw,"
                            "raw_planar_distance,initial_valid_streak,base_yaw_valid,"
                            "base_yaw,velocity_valid,body_vx,body_vy,closing_speed\n"
                         << std::fixed << std::setprecision(6);
            uwb_open_ok = static_cast<bool>(uwb_packets_);
        }
        if (!uwb_open_ok)
            throw std::runtime_error("UWB telemetry file could not be opened");
        depth_index_ << "schema_version,record,unix_ms,t_ms,frame,operation,"
                        "depth_sequence,depth_age_s,offset_bytes,length_bytes,height,width,"
                        "encoding\n"
                     << std::fixed << std::setprecision(6);

        std::ofstream manifest(session / "manifest.json", std::ios::out | std::ios::trunc);
        manifest << "{\n"
                 << "  \"schema_version\": 2,\n"
                 << "  \"session_id\": \"" << json_escape(telemetry_session_id_) << "\",\n"
                 << "  \"start_unix_ms\": " << unix_time_ms() << ",\n"
                 << "  \"pid\": " << static_cast<long long>(getpid()) << ",\n"
                 << "  \"model_label\": \"" << json_escape(telemetry_model_label_) << "\",\n"
                 << "  \"model_sha256\": \"" << json_escape(telemetry_model_sha256_) << "\",\n"
                 << "  \"command_source\": \"" << json_escape(command_source_) << "\",\n"
                 << "  \"control_hz\": " << (1.0f / step_dt_) << ",\n"
                 << "  \"telemetry_hz\": " << (1.0f / (step_dt_ * telemetry_log_every_n_)) << ",\n"
                 << "  \"depth_preview_hz\": " << depth_preview_hz_ << ",\n"
                 << "  \"depth_preview_height\": " << depth_preview_height_ << ",\n"
                 << "  \"depth_preview_width\": " << depth_preview_width_ << ",\n"
                 << "  \"max_session_mb\": " << telemetry_max_session_mb_ << ",\n"
                 << "  \"depth_encoding\": \"normalized_depth_over_5m_u8_zero_invalid\",\n"
                 << "  \"joint_ids_map\": [";
        for (std::size_t i = 0; i < joint_ids_map_.size(); ++i) {
            if (i) manifest << ',';
            manifest << joint_ids_map_[i];
        }
        manifest << "],\n  \"files\": [\"telemetry.csv\", \"events.csv\", "
                    "\"uwb_packets.csv\", \"depth_index.csv\", "
                    "\"depth_preview_u8.bin\"]\n}\n";

        spdlog::info("[VisionLoco] telemetry session: {}", telemetry_session_dir_);
    } catch (const std::exception& e) {
        spdlog::error("[VisionLoco] telemetry session open failed: {}", e.what());
        close_telemetry_session("open_failed");
    }
}

void State_VisionLoco::close_telemetry_session(const char* status)
{
    if (telemetry_session_dir_.empty()) return;
    const auto elapsed_ms = telemetry_started_at_ == std::chrono::steady_clock::time_point{}
        ? 0LL
        : std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - telemetry_started_at_).count();
    if (events_) {
        log_telemetry_event("INFO", "SESSION_END", status ? status : "unknown",
                            last_operation_);
    }
    if (diag_) { diag_.flush(); diag_.close(); }
    if (events_) { events_.flush(); events_.close(); }
    {
        std::lock_guard<std::mutex> lk(sensor_mtx_);
        if (uwb_packets_) { uwb_packets_.flush(); uwb_packets_.close(); }
    }
    if (depth_preview_) { depth_preview_.flush(); depth_preview_.close(); }
    if (depth_index_) { depth_index_.flush(); depth_index_.close(); }

    try {
        std::ofstream summary(
            std::filesystem::path(telemetry_session_dir_) / "summary.json",
            std::ios::out | std::ios::trunc);
        summary << "{\n"
                << "  \"schema_version\": 2,\n"
                << "  \"session_id\": \"" << json_escape(telemetry_session_id_) << "\",\n"
                << "  \"status\": \"" << json_escape(status ? status : "unknown") << "\",\n"
                << "  \"end_unix_ms\": " << unix_time_ms() << ",\n"
                << "  \"duration_ms\": " << elapsed_ms << ",\n"
                << "  \"telemetry_rows\": " << telemetry_rows_ << ",\n"
                << "  \"events\": " << telemetry_events_ << ",\n"
                << "  \"depth_frames\": " << telemetry_depth_frames_ << "\n"
                << "}\n";
    } catch (const std::exception& e) {
        spdlog::warn("[VisionLoco] telemetry summary write failed: {}", e.what());
    }
    spdlog::info("[VisionLoco] telemetry saved: {}", telemetry_session_dir_);
    telemetry_session_dir_.clear();
    telemetry_session_id_.clear();
}

void State_VisionLoco::log_telemetry_event(
    const char* severity,
    const char* event,
    const std::string& detail,
    isaaclab::TelemetryOperation operation)
{
    if (!events_) return;
    const long long t_ms = telemetry_started_at_ == std::chrono::steady_clock::time_point{}
        ? 0LL
        : std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - telemetry_started_at_).count();
    events_ << 2 << ',' << unix_time_ms() << ',' << t_ms << ',' << frame_ << ','
            << (severity ? severity : "INFO") << ',' << (event ? event : "EVENT") << ','
            << isaaclab::telemetry_operation_name(operation) << ','
            << csv_escape(detail) << '\n';
    events_.flush();
    ++telemetry_events_;
}

void State_VisionLoco::update_telemetry_operation(
    isaaclab::TelemetryOperation operation,
    const std::string& detail)
{
    if (have_last_operation_ && operation == last_operation_) return;
    const std::string previous = have_last_operation_
        ? isaaclab::telemetry_operation_name(last_operation_) : "NONE";
    last_operation_ = operation;
    have_last_operation_ = true;
    log_telemetry_event(
        operation == isaaclab::TelemetryOperation::Failsafe ? "ERROR" : "INFO",
        "OPERATION_CHANGE",
        previous + " -> " + isaaclab::telemetry_operation_name(operation) +
            (detail.empty() ? "" : "; " + detail),
        operation);
}

void State_VisionLoco::write_depth_preview(
    const std::vector<float>& depth,
    std::uint64_t depth_sequence,
    float depth_age_s,
    isaaclab::TelemetryOperation operation,
    bool force)
{
    if (!depth_preview_ || !depth_index_ || depth_sequence == 0 ||
        depth_sequence == last_depth_preview_sequence_ ||
        depth.size() != static_cast<std::size_t>(kDepthHeight * kDepthWidth))
        return;
    const auto now = std::chrono::steady_clock::now();
    const float interval_s = 1.0f / depth_preview_hz_;
    if (!force && last_depth_preview_at_ != std::chrono::steady_clock::time_point{} &&
        std::chrono::duration<float>(now - last_depth_preview_at_).count() < interval_s)
        return;

    const auto preview = isaaclab::downsample_depth_u8(
        depth, kDepthHeight, kDepthWidth,
        depth_preview_height_, depth_preview_width_);
    if (preview.empty()) return;
    const auto offset = static_cast<long long>(depth_preview_.tellp());
    depth_preview_.write(
        reinterpret_cast<const char*>(preview.data()),
        static_cast<std::streamsize>(preview.size()));
    if (!depth_preview_) return;
    const long long t_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        now - telemetry_started_at_).count();
    depth_index_ << 2 << ',' << telemetry_depth_frames_ << ',' << unix_time_ms()
                 << ',' << t_ms << ',' << frame_ << ','
                 << isaaclab::telemetry_operation_name(operation)
                 << ',' << depth_sequence << ',' << depth_age_s << ',' << offset
                 << ',' << preview.size() << ',' << depth_preview_height_
                 << ',' << depth_preview_width_ << ",u8_normalized_depth_over_5m\n";
    ++telemetry_depth_frames_;
    last_depth_preview_sequence_ = depth_sequence;
    last_depth_preview_at_ = now;
    if ((telemetry_depth_frames_ % 5) == 0) {
        depth_preview_.flush();
        depth_index_.flush();
    }
}

void State_VisionLoco::maybe_rotate_telemetry_session(
    isaaclab::TelemetryOperation operation)
{
    if (telemetry_session_dir_.empty() || !diag_) return;
    const auto stream_size = [](std::ofstream& stream) -> std::uint64_t {
        const auto position = stream.tellp();
        if (position == std::streampos(-1)) return 0U;
        return static_cast<std::uint64_t>(
            static_cast<std::streamoff>(position));
    };
    std::uint64_t uwb_bytes = 0;
    {
        std::lock_guard<std::mutex> lk(sensor_mtx_);
        uwb_bytes = stream_size(uwb_packets_);
    }
    const std::uint64_t total_bytes =
        stream_size(diag_) + stream_size(events_) + uwb_bytes +
        stream_size(depth_preview_) + stream_size(depth_index_);
    const std::uint64_t limit_bytes =
        static_cast<std::uint64_t>(telemetry_max_session_mb_) * 1024U * 1024U;
    if (total_bytes < limit_bytes) return;

    log_telemetry_event(
        "INFO", "SESSION_ROTATE",
        "size limit reached at " + std::to_string(total_bytes) + " bytes",
        operation);
    close_telemetry_session("size_rotation");
    open_telemetry_session();
    update_telemetry_operation(
        operation, "continued after size-based telemetry rotation");
}

void State_VisionLoco::on_uwb(const void* message)
{
    const std::uint64_t callback_sequence =
        uwb_callback_sequence_.fetch_add(1) + 1;
    const auto* msg = static_cast<const unitree_go::msg::dds_::UwbState_*>(message);
    const std::array<float, 4> next{
        msg->orientation_est(), msg->pitch_est(), msg->distance_est(), msg->yaw_est()};

    std::lock_guard<std::mutex> lk(sensor_mtx_);
    // The subscriber exists outside VisionLoco. A callback that started before
    // enter() may acquire this mutex after the per-entry reset; reject it, and
    // also reject callbacks that complete out of arrival order.
    if (callback_sequence < uwb_min_accepted_sequence_ ||
        callback_sequence <= uwb_.received_sequence)
        return;
    // Take the timestamp after sequence/order admission. This keeps accepted
    // timestamps monotonic even if the SDK invokes callbacks concurrently.
    const auto now = std::chrono::steady_clock::now();
    uwb_.raw_goal = next;
    float closing = uwb_.closing_speed;
    bool velocity_valid = false;
    std::array<float, 2> body_velocity = uwb_.body_velocity;
    std::array<float, 4> filtered_goal = uwb_.goal;
    // Only the three values consumed by the Track control contract decide
    // whether a sample is usable. yaw_est/base_yaw remain diagnostics and may
    // be absent without stopping an otherwise valid bearing/range update.
    const bool current_valid =
        msg->error_state() == 0 && msg->enabled_from_app() == 1 &&
        std::isfinite(next[0]) && std::isfinite(next[1]) &&
        std::isfinite(next[2]) && next[2] >= 0.0f;
    const bool initial_streak_continues =
        current_valid && uwb_.initial_valid_streak > 0 &&
        uwb_.channel == msg->channel() &&
        std::chrono::duration<float>(
            now - uwb_.valid_received_at).count() <= uwb_stale_timeout_s_;
    if (current_valid) {
        uwb_.initial_valid_streak = initial_streak_continues
            ? std::min(uwb_initial_valid_samples_,
                       uwb_.initial_valid_streak + 1)
            : 1;
    } else {
        uwb_.initial_valid_streak = 0;
    }
    const bool previous_valid =
        initial_streak_continues && uwb_.filtered_goal_valid &&
        std::isfinite(uwb_.goal[0]) &&
        std::isfinite(uwb_.goal[1]) && std::isfinite(uwb_.goal[2]) &&
        uwb_.goal[2] >= 0.0f;
    if (current_valid) {
        if (!previous_valid) {
            // Invalid packets, channel changes and long gaps define a new
            // stream. Do not blend a new target or velocity derivative with
            // history from the old stream.
            closing = 0.0f;
            body_velocity = {0.0f, 0.0f};
        }
        if (previous_valid) {
            const float alpha = uwb_goal_alpha_;
            filtered_goal[0] = smooth_angle(
                uwb_.goal[0], next[0], uwb_bearing_alpha_);
            filtered_goal[1] = (1.0f - alpha) * uwb_.goal[1] + alpha * next[1];
            filtered_goal[2] = std::max(0.0f, (1.0f - alpha) * uwb_.goal[2] + alpha * next[2]);
            if (std::isfinite(next[3])) {
                filtered_goal[3] = std::isfinite(uwb_.goal[3])
                    ? smooth_angle(uwb_.goal[3], next[3], alpha) : next[3];
            } else if (!std::isfinite(filtered_goal[3])) {
                filtered_goal[3] = 0.0f;
            }
        } else {
            filtered_goal = next;
            if (!std::isfinite(filtered_goal[3])) filtered_goal[3] = 0.0f;
        }

        const float dt = previous_valid
            ? std::chrono::duration<float>(now - uwb_.valid_received_at).count()
            : 0.0f;
        if (dt >= 0.03f && dt <= 1.0f && uwb_.base_yaw_valid &&
            std::isfinite(msg->base_yaw())) {
            const float instantaneous = std::clamp(
                (uwb_.goal[2] - filtered_goal[2]) / dt, -2.0f, 2.0f);
            closing = 0.8f * closing + 0.2f * instantaneous;

            // 将“机器人到静止 UWB tag”的相对向量转到公共航向系，
            // 对其取负差分得到机器人平面速度，再转回当前机体系。
            const float previous_range = uwb_.goal[2] * std::cos(uwb_.goal[1]);
            const float current_range = filtered_goal[2] * std::cos(filtered_goal[1]);
            const float previous_heading = uwb_.base_yaw + uwb_.goal[0];
            const float current_heading = msg->base_yaw() + filtered_goal[0];
            const float previous_x = -previous_range * std::cos(previous_heading);
            const float previous_y = -previous_range * std::sin(previous_heading);
            const float current_x = -current_range * std::cos(current_heading);
            const float current_y = -current_range * std::sin(current_heading);
            const float world_vx = (current_x - previous_x) / dt;
            const float world_vy = (current_y - previous_y) / dt;
            const float cy = std::cos(msg->base_yaw());
            const float sy = std::sin(msg->base_yaw());
            const float measured_vx = cy * world_vx + sy * world_vy;
            const float measured_vy = -sy * world_vx + cy * world_vy;
            if (std::isfinite(measured_vx) && std::isfinite(measured_vy) &&
                std::hypot(measured_vx, measured_vy) <= 2.0f) {
                const float alpha = uwb_velocity_alpha_;
                body_velocity[0] =
                    (1.0f - alpha) * body_velocity[0] + alpha * measured_vx;
                body_velocity[1] =
                    (1.0f - alpha) * body_velocity[1] + alpha * measured_vy;
                velocity_valid = true;
            }
        }
        uwb_.goal = filtered_goal;
        uwb_.raw_planar_distance = std::max(0.0f, next[2] * std::cos(next[1]));
        uwb_.filtered_goal_valid = true;
        uwb_.valid_received_at = now;
    } else {
        // Keep the last valid geometry until valid_received_at becomes stale.
        // Real UWB streams occasionally publish one non-finite geometry sample
        // between otherwise healthy packets (error=0, enabled=1).  Clearing the
        // goal here turns that single sample into a full control dropout.  The
        // command path still fails closed immediately for error/disabled packets
        // and after stale_timeout, while a geometry-only blip can reuse the last
        // fresh goal for at most stale_timeout.
        closing = 0.0f;
        body_velocity = {0.0f, 0.0f};
    }
    uwb_.error_state = msg->error_state();
    uwb_.enabled_from_app = msg->enabled_from_app();
    uwb_.channel = msg->channel();
    uwb_.received = true;
    uwb_.received_at = now;
    uwb_.received_sequence = callback_sequence;
    uwb_.closing_speed = closing;
    uwb_.base_yaw_valid = current_valid && std::isfinite(msg->base_yaw());
    if (uwb_.base_yaw_valid) uwb_.base_yaw = msg->base_yaw();
    uwb_.body_velocity = body_velocity;
    uwb_.velocity_valid = velocity_valid;
    if (velocity_valid) uwb_.velocity_received_at = now;
    if (uwb_packets_) {
        uwb_packets_ << 2 << ',' << unix_time_ms() << ',' << callback_sequence
                     << ',' << uwb_.error_state << ',' << uwb_.enabled_from_app
                     << ',' << uwb_.channel;
        write_values(uwb_packets_, uwb_.raw_goal);
        write_values(uwb_packets_, uwb_.goal);
        uwb_packets_ << ',' << uwb_.raw_planar_distance
                     << ',' << uwb_.initial_valid_streak
                     << ',' << (uwb_.base_yaw_valid ? 1 : 0)
                     << ',' << uwb_.base_yaw
                     << ',' << (uwb_.velocity_valid ? 1 : 0)
                     << ',' << uwb_.body_velocity[0]
                     << ',' << uwb_.body_velocity[1]
                     << ',' << uwb_.closing_speed << '\n';
        if ((callback_sequence % 10) == 0) uwb_packets_.flush();
    }
}

void State_VisionLoco::on_sport_state(const void* message)
{
    const auto* msg = static_cast<const unitree_go::msg::dds_::SportModeState_*>(message);
    std::lock_guard<std::mutex> lk(sensor_mtx_);
    sport_.velocity = msg->velocity();
    sport_.yaw_speed = msg->yaw_speed();
    sport_.received = true;
    sport_.received_at = std::chrono::steady_clock::now();
}

std::array<float, 3> State_VisionLoco::command_for_frame(
    std::vector<float>& goal,
    std::array<float, 3>& theory_cmd,
    bool& uwb_valid,
    float& uwb_age_s,
    float& closing_speed,
    int& uwb_error,
    int& uwb_enabled,
    int& uwb_channel,
    bool require_initial_uwb_debounce)
{
    uwb_valid = false;
    uwb_age_s = -1.0f;
    closing_speed = 0.0f;
    uwb_error = 255;
    uwb_enabled = 0;
    uwb_channel = -1;
    theory_cmd = {0.0f, 0.0f, 0.0f};

    if (command_source_ == "fixed") {
        theory_cmd = {
            std::clamp(fixed_cmd_[0], -0.20f, goal_command_config_.max_vx),
            std::clamp(fixed_cmd_[1], -goal_command_config_.max_vy,
                       goal_command_config_.max_vy),
            std::clamp(fixed_cmd_[2], -goal_command_config_.max_wz,
                       goal_command_config_.max_wz)};
        last_exec_cmd_ = theory_cmd;
        uwb_control_active_ = true;
        return theory_cmd;
    }

    if (command_source_ != "uwb") {
        last_exec_cmd_ = theory_cmd;
        uwb_control_active_ = true;
        return theory_cmd;
    }

    // The exact same accepted UWB sample drives the exported ONNX goal input
    // and the 193386 velocity projection. This preserves the correlation seen
    // by the recurrent student during distillation.
    goal.assign(4, 0.0f);
    UwbSample sample;
    {
        std::lock_guard<std::mutex> lk(sensor_mtx_);
        sample = uwb_;
    }
    const auto evaluated_at = std::chrono::steady_clock::now();
    if (sample.filtered_goal_valid) {
        uwb_age_s = std::max(
            0.0f,
            std::chrono::duration<float>(
                evaluated_at - sample.valid_received_at).count());
    }
    uwb_error = sample.error_state;
    uwb_enabled = sample.enabled_from_app;
    uwb_channel = sample.channel;
    closing_speed = sample.closing_speed;

    const bool values_finite =
        std::isfinite(sample.goal[0]) && std::isfinite(sample.goal[1]) &&
        std::isfinite(sample.goal[2]) && std::isfinite(sample.goal[3]);
    const bool debounce_ok =
        !require_initial_uwb_debounce ||
        sample.initial_valid_streak >= uwb_initial_valid_samples_;
    uwb_valid = debounce_ok && sample.filtered_goal_valid && values_finite &&
                sample.enabled_from_app == 1 && sample.error_state == 0 &&
                sample.goal[2] >= 0.0f &&
                uwb_age_s <= uwb_stale_timeout_s_;

    if (uwb_valid) {
        goal.assign(sample.goal.begin(), sample.goal.end());
        const float planar_distance =
            std::max(0.0f, sample.goal[2] * std::cos(sample.goal[1]));
        theory_cmd = goal_command_adapter_.update(
            sample.goal[0], planar_distance, true);
        uwb_stop_latched_ = goal_command_adapter_.goal_hold();
    } else {
        // Invalid UWB atomically clears both model goal and velocity command.
        // Adapter state is intentionally retained, matching valid-mask behavior
        // in the training implementation.
        goal_command_adapter_.update(0.0f, 0.0f, false);
        theory_cmd = {0.0f, 0.0f, 0.0f};

        // Do not invalidate a newer callback that arrived after this snapshot.
        std::lock_guard<std::mutex> lk(sensor_mtx_);
        if (uwb_.filtered_goal_valid &&
            uwb_.received_sequence == sample.received_sequence) {
            uwb_.filtered_goal_valid = false;
        }
    }

    last_exec_cmd_ = theory_cmd;
    uwb_control_active_ = uwb_valid;
    return theory_cmd;
}

// Kept for side-by-side field rollback. The active path above is the saved
// 193386 training contract and does not call this controller.
std::array<float, 3> State_VisionLoco::command_for_frame_legacy(
    std::vector<float>& goal,
    std::array<float, 3>& theory_cmd,
    bool& uwb_valid,
    float& uwb_age_s,
    float& closing_speed,
    int& uwb_error,
    int& uwb_enabled,
    int& uwb_channel,
    bool depth_dead_end,
    float depth_escape_sign,
    bool require_initial_uwb_debounce)
{
    uwb_valid = false;
    uwb_age_s = -1.0f;
    closing_speed = 0.0f;
    uwb_error = 255;
    uwb_enabled = 0;
    uwb_channel = -1;
    theory_cmd = fixed_cmd_;
    bool uwb_control_active = command_source_ != "uwb";
    bool uwb_goal_stop = false;
    bool uwb_hard_stop = false;
    bool uwb_pivot_brake = false;
    bool uwb_heading_brake = false;
    std::uint64_t evaluated_uwb_sample_sequence = 0;

    if (command_source_ == "fixed") {
        theory_cmd[0] = std::clamp(theory_cmd[0], -0.20f, max_vx_);
        theory_cmd[1] = std::clamp(theory_cmd[1], -0.15f, 0.15f);
        theory_cmd[2] = std::clamp(theory_cmd[2], -1.00f, 1.00f);
    } else if (command_source_ == "uwb") {
        // The Track actor consumes this goal port.  Fail closed when UWB is
        // unavailable instead of pairing zero velocity with the configured
        // far-ahead fallback goal.
        goal.assign(4, 0.0f);
        UwbSample sample;
        {
            std::lock_guard<std::mutex> lk(sensor_mtx_);
            sample = uwb_;
        }
        const auto evaluated_at = std::chrono::steady_clock::now();
        evaluated_uwb_sample_sequence = sample.received_sequence;
        if (sample.filtered_goal_valid)
            uwb_age_s = std::max(
                0.0f, std::chrono::duration<float>(
                          evaluated_at - sample.valid_received_at).count());
        uwb_error = sample.error_state;
        uwb_enabled = sample.enabled_from_app;
        uwb_channel = sample.channel;
        const bool control_values_finite =
            std::isfinite(sample.goal[0]) && std::isfinite(sample.goal[1]) &&
            std::isfinite(sample.goal[2]);
        const bool debounce_ok =
            !require_initial_uwb_debounce ||
            sample.initial_valid_streak >= uwb_initial_valid_samples_;
        const bool has_goal = debounce_ok && sample.filtered_goal_valid &&
                               control_values_finite &&
                               sample.enabled_from_app == 1 && sample.goal[2] >= 0.0f;
        uwb_valid = has_goal && sample.error_state == 0 &&
                    uwb_age_s <= uwb_stale_timeout_s_;
        const bool uwb_hold_valid =
            has_goal && sample.error_state == 0 && uwb_dropout_hold_s_ > 0.0f &&
            uwb_age_s > uwb_stale_timeout_s_ &&
            uwb_age_s <= uwb_stale_timeout_s_ + uwb_dropout_hold_s_;
        uwb_control_active = uwb_valid || uwb_hold_valid;
        closing_speed = sample.closing_speed;
        theory_cmd = {0.0f, 0.0f, 0.0f};
        if (uwb_control_active) {
            goal.assign(sample.goal.begin(), sample.goal.end());
            // on_uwb() owns the sole circular bearing filter. Both actor goal
            // and outer-loop command consume that same filtered value here.
            const float beta = sample.goal[0];
            // UWB distance_est is a 3-D slant range.  Training and ONNX goal
            // features use horizontal range, so command generation and arrival
            // detection must use that same planar distance.
            const float distance =
                std::max(0.0f, sample.goal[2] * std::cos(sample.goal[1]));
            // stop_distance is the desired stand-off point, not an instant
            // zero-command boundary.  Let the gait finish braking inside a
            // small arrival window; keep a later hard guard for true overrun.
            const float stop_distance_sample =
                std::min(distance, sample.raw_planar_distance);
            const float hard_stop_distance =
                std::max(0.12f, stop_distance_ - 0.12f);
            if (uwb_stop_latched_) {
                // Do not release merely because range grows after overshooting
                // the tag.  Resume only after a settled stop and when the tag
                // is clearly in front again (for example, the person moved).
                const bool target_reappeared_in_front =
                    std::fabs(beta) < turn_in_place_angle_;
                const bool far_behind_reacquire =
                    std::fabs(beta) >= turn_in_place_angle_ &&
                    stop_distance_sample >= std::max(stop_release_distance_, 0.60f);
                if (uwb_stop_settled_ &&
                    stop_distance_sample >= stop_release_distance_ &&
                    (target_reappeared_in_front || far_behind_reacquire))
                    uwb_stop_latched_ = false;
            } else {
                // Do not latch at the start of the braking zone.  The old
                // stop_distance + 0.30 trigger bypassed the continuous speed
                // curve while the measured body speed was still 0.14--0.19
                // m/s, converting momentum directly into forward pitch.
                const bool gentle_arrival =
                    distance <= stop_distance_ + 0.08f &&
                    last_exec_cmd_[0] <= 0.08f;
                if (gentle_arrival || stop_distance_sample <= hard_stop_distance)
                    uwb_stop_latched_ = true;
            }
            // Confined-space U-turn: enter decisively, but use hysteresis so
            // UWB angle noise cannot alternate between walking and pivoting.
            if (!uwb_stop_latched_) {
                const float pivot_exit_angle =
                    std::max(0.28f, 0.45f * turn_in_place_angle_);
                if (!uwb_turn_in_place_active_ &&
                    (std::fabs(beta) >= turn_in_place_angle_ || depth_dead_end)) {
                    uwb_turn_in_place_active_ = true;
                } else if (uwb_turn_in_place_active_ && !depth_dead_end &&
                           std::fabs(beta) <= pivot_exit_angle) {
                    uwb_turn_in_place_active_ = false;
                }
            } else {
                uwb_turn_in_place_active_ = false;
            }
            uwb_pivot_brake = uwb_turn_in_place_active_;
            uwb_goal_stop = uwb_stop_latched_;
            uwb_hard_stop = uwb_goal_stop &&
                            stop_distance_sample <= hard_stop_distance;
            if (!uwb_goal_stop) {
                // Use the filtered range for the nominal curve: raw UWB jumps
                // previously collapsed the target speed in one frame and made
                // the front legs pitch forward.  A kinematic speed cap ensures
                // the remaining distance is still sufficient to settle.
                const float approach_distance = distance;
                const float distance_ratio = std::clamp(
                    (approach_distance - stop_distance_) /
                        (slow_distance_ - stop_distance_),
                    0.0f, 1.0f);
                // Smoothstep starts braking earlier near the goal and removes
                // the slope discontinuities of the former linear profile.
                const float distance_scale = distance_ratio * distance_ratio *
                                             (3.0f - 2.0f * distance_ratio);
                // The distilled student does not execute a sustained zero-vx yaw command
                // cleanly: it side-steps instead of rotating.  Preserve a small crawl for
                // ordinary bends; true pivoting is reserved for a target well behind.
                // Start taking forward speed out before the 60-degree pivot
                // threshold.  log6 still commanded about 0.21 m/s at a
                // 47-degree error, which implies a turn radius too large for
                // the arena.  Squared cosine keeps shallow bends smooth, while
                // the pre-pivot taper makes sharp corners yaw-first.
                const float abs_beta = std::fabs(beta);
                const float heading_cos = std::max(0.0f, std::cos(beta));
                float heading_scale = uwb_pivot_brake
                                          ? 0.0f
                                          : std::max(0.10f, heading_cos * heading_cos);
                // Begin slowing before the heading error becomes a wide arc.
                // At >=26 deg crawl at no more than 0.06 m/s; at >=40 deg the
                // pivot state below commands a true stop before yawing.
                constexpr float curve_slow_angle = 0.30f;
                if (!uwb_pivot_brake && abs_beta > curve_slow_angle) {
                    const float taper = std::clamp(
                        (turn_in_place_angle_ - abs_beta) /
                            std::max(0.05f, turn_in_place_angle_ - curve_slow_angle),
                        0.0f, 1.0f);
                    heading_scale *= std::max(0.10f, taper);
                    uwb_heading_brake = true;
                }
                const float remaining =
                    std::max(0.0f, approach_distance - stop_distance_);
                const float braking_speed_cap =
                    std::sqrt(2.0f * 0.16f * remaining);
                theory_cmd[0] = uwb_pivot_brake
                                    ? 0.0f
                                    : std::min(max_vx_ * distance_scale * heading_scale,
                                               braking_speed_cap);
                if (!uwb_pivot_brake && abs_beta >= 0.45f)
                    theory_cmd[0] = std::min(theory_cmd[0], 0.06f);
                theory_cmd[1] = uwb_pivot_brake
                                    ? 0.0f
                                    : std::clamp(max_vy_ * std::sin(beta), -max_vy_, max_vy_);
                // In pivot mode first remove forward momentum, then rotate in
                // place.  Starting yaw while vx is non-zero makes an arc and
                // can tip the robot in a confined space.
                if (uwb_pivot_brake) {
                    if (std::fabs(last_exec_cmd_[0]) >= 0.045f) {
                        theory_cmd[2] = 0.0f;
                    } else {
                        // A high yaw floor made this student translate sideways and
                        // produced an unnatural crossed gait.  Keep the command
                        // proportional and bounded so the feet can re-establish support.
                        // In a confirmed dead end the direct target bearing can
                        // point through the wall. Commit to the clearer side
                        // until the upper-image wall evidence disappears; after
                        // that, UWB guidance takes over again.
                        const float pivot_error = depth_dead_end
                            ? depth_escape_sign * std::max(0.55f, std::fabs(beta))
                            : beta;
                        // log8 measured a strong directional asymmetry: positive
                        // yaw could not catch the moving target, while negative
                        // yaw produced excessive body rate. Compensate only at
                        // the command boundary and remain inside +/-0.40 rad/s.
                        const bool positive_pivot = pivot_error >= 0.0f;
                        const float pivot_direction_limit =
                            positive_pivot ? 0.40f : 0.20f;
                        const float pivot_limit =
                            std::min(pivot_direction_limit, max_wz_);
                        // A repeatable low-speed pivot is more useful than a
                        // proportional command that dwindles into side steps.
                        const float pivot_floor = std::min(
                            positive_pivot ? 0.38f : 0.18f,
                            pivot_limit);
                        float yaw_cmd = std::clamp(
                            yaw_kp_ * pivot_error, -pivot_limit, pivot_limit);
                        yaw_cmd = std::copysign(
                            std::max(std::fabs(yaw_cmd), pivot_floor), pivot_error);
                        theory_cmd[2] = yaw_cmd;
                        // log10 proved that this student cannot sustain the
                        // positive-yaw gait at exactly zero vx: +0.30 command
                        // produced -0.16 rad/s body yaw.  Across log6--log9 a
                        // 0.03--0.10 m/s crawl restored the correct direction
                        // in 84--96% of frames.  Pulse a 0.035 m/s support step
                        // during obstacle escape to limit forward drift; an
                        // ordinary UWB pivot may keep the same tiny crawl.
                        if (positive_pivot) {
                            const bool support_step =
                                !depth_dead_end ||
                                (depth_escape_pivot_frames_ % 50) < 25;
                            theory_cmd[0] = support_step ? 0.035f : 0.0f;
                        }
                    }
                } else {
                    const float forward_ratio =
                        max_vx_ > 1e-4f
                            ? std::clamp(theory_cmd[0] / max_vx_, 0.0f, 1.0f)
                            : 0.0f;
                    // Keep yaw inside the distilled +/-0.40 rad/s range,
                    // but do not impose the old hidden 0.35 cap.  The former
                    // 45% high-speed reduction was the other half of log6's
                    // wide arc; 25% retains gait protection while restoring
                    // useful curvature.
                    const float directional_max_wz =
                        beta >= 0.0f ? max_wz_ : std::min(max_wz_, 0.32f);
                    const float dynamic_max_wz =
                        directional_max_wz * (1.00f - 0.25f * forward_ratio);
                    float desired_yaw = std::fabs(beta) <= yaw_deadband_
                                            ? 0.0f
                                            : std::clamp(yaw_kp_ * beta,
                                                         -dynamic_max_wz,
                                                         dynamic_max_wz);
                    // When a delayed UWB packet moves the target from one side
                    // to the other, first unwind the existing turn.  Reversing
                    // yaw at full speed is what produces the repeated S path.
                    if (desired_yaw * last_exec_cmd_[2] < 0.0f &&
                        std::fabs(last_exec_cmd_[2]) > uwb_sign_flip_guard_)
                        desired_yaw = 0.0f;
                    theory_cmd[2] = desired_yaw;
                }
            }
            if (!uwb_valid && uwb_dropout_hold_s_ > 0.0f) {
                const float fade = std::clamp(
                    1.0f - (uwb_age_s - uwb_stale_timeout_s_) / uwb_dropout_hold_s_,
                    0.0f, 1.0f);
                for (float& v : theory_cmd) v *= fade;
            }
        }
    } else {
        // loco 阶段无 learned nav actor（模型无 nav 分支）：nav 命令源等价零速度，
        // 仅保留分支以复用 State。goal 使用 config.yaml 固定值，不启动 UWB。
        theory_cmd = {0.0f, 0.0f, 0.0f};
    }

    // Depth escape is a safety function and must not be suppressed by a UWB
    // dropout.  Keep the normal fail-closed zero command when no obstacle is
    // present; after a confirmed obstacle, permit only the bounded pivot.
    if (command_source_ == "uwb" && !uwb_control_active && depth_dead_end) {
        goal.assign(4, 0.0f);
        theory_cmd = {0.0f, 0.0f, 0.0f};
        uwb_turn_in_place_active_ = true;
        if (std::fabs(last_exec_cmd_[0]) < 0.045f) {
            const bool positive_pivot = depth_escape_sign >= 0.0f;
            theory_cmd[2] = positive_pivot
                                ? std::min(0.40f, max_wz_)
                                : -std::min(0.20f, max_wz_);
            if (positive_pivot && (depth_escape_pivot_frames_ % 50) < 25)
                theory_cmd[0] = 0.035f;
        }
    }

    std::array<float, 3> exec{};
    for (int i = 0; i < 3; ++i) {
        // Goal arrival needs a short braking distance, but still remains
        // continuous.  The previous normal slew rate let the robot coast
        // through the tag before reaching zero velocity.
        float rate = cmd_slew_rate_[i];
        if (i == 0 && theory_cmd[i] < last_exec_cmd_[i]) {
            // A normal approach starts early enough to brake gently.  Limit
            // deceleration to keep the projected support point inside the
            // symmetric four-foot polygon; only the inner hard guard may use
            // a stronger rate.
            rate = uwb_hard_stop
                       ? 0.32f
                       : (uwb_pivot_brake
                              ? 0.36f
                              : (uwb_heading_brake ? 0.30f : 0.16f));
        }
        const float max_step = rate * step_dt_;
        exec[i] = last_exec_cmd_[i] +
                  std::clamp(theory_cmd[i] - last_exec_cmd_[i], -max_step, max_step);
    }
    if (command_source_ == "uwb" && !uwb_control_active && !depth_dead_end) {
        // Fail closed atomically: the goal was cleared at branch entry and the
        // command is cleared in this same policy frame.  Signal loss is not goal
        // arrival: do not reuse the arrival latch, otherwise one bad UWB packet
        // can leave the robot permanently stopped after valid tracking returns.
        exec = {0.0f, 0.0f, 0.0f};
        uwb_turn_in_place_active_ = false;

        // Invalidate only the sample we evaluated. A callback that published a
        // newer packet while this frame was running must not be overwritten.
        std::lock_guard<std::mutex> lk(sensor_mtx_);
        if (uwb_.filtered_goal_valid &&
            uwb_.received_sequence == evaluated_uwb_sample_sequence) {
            uwb_.filtered_goal_valid = false;
        }
    }
    // Normal goal arrival is not an emergency stop.  Keep the slew limiter in
    // the loop so the robot can finish its support step before standing.
    last_exec_cmd_ = exec;
    uwb_control_active_ = uwb_control_active;
    return exec;
}

std::vector<float> State_VisionLoco::build_proprio()
{
    // 策略序：ang_vel(3) proj_g(3) vel_cmd(3,留0待runner填上一帧cmd)
    //         joint_pos_rel(12) joint_vel_rel(12) last_action(12)
    std::vector<float> p(45, 0.0f);
    const auto& av  = robot_->data.root_ang_vel_b;
    const auto& pg  = robot_->data.projected_gravity_b;
    const auto& q   = robot_->data.joint_pos;
    const auto& dq  = robot_->data.joint_vel;
    const auto& dft = robot_->data.default_joint_pos;

    for (int i = 0; i < 3; ++i) p[0 + i] = av[i] * sc_ang_vel_;
    for (int i = 0; i < 3; ++i) p[3 + i] = pg[i] * sc_proj_g_;
    // p[6:9] 由 runner 写为上一帧 cmd
    for (int i = 0; i < 12; ++i) p[9  + i] = (q[i] - dft[i]) * sc_jpos_;
    for (int i = 0; i < 12; ++i) p[21 + i] = dq[i] * sc_jvel_;
    {
        std::lock_guard<std::mutex> lk(tgt_mtx_);
        for (int i = 0; i < 12; ++i) p[33 + i] = last_action_raw_[i] * sc_lastact_;
    }
    // clip（与 deploy.yaml proprio_clip 一致；量级很小，基本不触发）
    for (auto& v : p) v = std::clamp(v, -proprio_clip_, proprio_clip_);
    return p;
}

void State_VisionLoco::request_fixstand_from_measured_pose(const char* reason)
{
    {
        std::lock_guard<std::mutex> lk(tgt_mtx_);
        joint_target_.resize(12);
        last_action_raw_.resize(12);
        for (int i = 0; i < 12; ++i) {
            joint_target_[i] = std::clamp(
                robot_->data.joint_pos[i], target_lower_[i], target_upper_[i]);
            last_action_raw_[i] =
                (joint_target_[i] - act_offset_[i]) / act_scale_;
        }
        have_target_ = true;
        policy_fault_after_publish_sequence_ =
            target_publish_sequence_.load() + 1;
    }
    spdlog::critical(
        "[VisionLoco] {}; bridging measured pose for one publication then "
        "requesting FixStand", reason);
    update_telemetry_operation(
        isaaclab::TelemetryOperation::Failsafe,
        reason ? reason : "FixStand requested");
    log_telemetry_event(
        "ERROR", "FIXSTAND_REQUEST", reason ? reason : "unknown reason",
        isaaclab::TelemetryOperation::Failsafe);
    policy_fault_ = true;
    running_ = false;
}

void State_VisionLoco::enter()
{
    // 设 PD 增益（全 12 关节）
    for (int i = 0; i < (int)stiffness_.size(); ++i) {
        lowcmd->msg_.motor_cmd()[i].kp() = stiffness_[i];
        lowcmd->msg_.motor_cmd()[i].kd() = damping_[i];
        lowcmd->msg_.motor_cmd()[i].dq() = 0;
        lowcmd->msg_.motor_cmd()[i].tau() = 0;
    }

    robot_->update();
    orientation_bad_ = bad_orientation(robot_->data.projected_gravity_b, 1.0f);

    // 初始目标 = 默认站姿；last_action=0；runner 清状态。
    {
        std::lock_guard<std::mutex> lk(tgt_mtx_);
        joint_target_    = default_joint_pos_;
        last_published_target_ = default_joint_pos_;
        last_action_raw_ = std::vector<float>(12, 0.0f);
        have_target_     = true;
    }
    runner_->reset();
    goal_command_adapter_.reset();
    stair_recovery_.reset();
    last_stair_recovery_phase_ = isaaclab::StairRecoveryPhase::Normal;
    recovery_retract_start_target_ = default_joint_pos_;
    recovery_stand_target_ = default_joint_pos_;
    recovery_blocked_front_leg_ = -1;
    frame_ = 0;
    deadline_misses_ = 0;
    action_clip_count_ = 0;
    action_rate_clip_count_ = 0;
    target_clip_count_ = 0;
    consecutive_errors_ = 0;
    policy_fault_after_publish_sequence_ = 0;
    policy_fault_ = false;
    last_exec_cmd_ = {0.0f, 0.0f, 0.0f};
    uwb_control_active_ = false;
    forward_posture_blend_ = 0.0f;
    depth_escape_active_ = false;
    depth_escape_flipped_ = false;
    depth_escape_evidence_ = 0;
    depth_warning_evidence_ = 0;
    depth_escape_clear_frames_ = 0;
    depth_escape_pivot_frames_ = 0;
    depth_escape_total_frames_ = 0;
    depth_escape_sign_ = 1.0f;
    depth_warning_strength_ = 0.0f;
    uwb_turn_in_place_active_ = false;
    uwb_stop_latched_ = false;
    uwb_stop_settled_ = false;
    uwb_stop_stable_frames_ = 0;
    uwb_stop_settle_frames_ = 0;
    uwb_stop_pose_captured_ = false;
    uwb_stop_hold_target_.clear();
    uwb_stop_hold_action_.clear();
    {
        std::lock_guard<std::mutex> lk(sensor_mtx_);
        uwb_ = UwbSample{};
        sport_ = SportSample{};
        uwb_min_accepted_sequence_ = uwb_callback_sequence_.load() + 1;
    }

    if (telemetry_session_dir_.empty()) open_telemetry_session();
    update_telemetry_operation(
        isaaclab::TelemetryOperation::WaitDepth,
        "VisionLoco entered; waiting for the first healthy depth frame");
    log_telemetry_event(
        "INFO", "VISION_LOCO_ENTER", "controller state entered",
        isaaclab::TelemetryOperation::WaitDepth);
    try {
        if (!depth_->start())
            throw std::runtime_error("depth source refused to start");
    } catch (const std::exception& e) {
        spdlog::critical("[VisionLoco] depth source start failed: {}", e.what());
        log_telemetry_event(
            "ERROR", "DEPTH_START_FAILED", e.what(),
            isaaclab::TelemetryOperation::Failsafe);
        policy_fault_ = true;
        return;
    }

    // fixed/uwb 始终外部覆盖；nav 使用 config.yaml 固定 goal（loco 阶段等价零速度）。
    runner_->set_cmd_override(true, 0.0f, 0.0f, 0.0f);
    if (command_source_ == "uwb" || uwb_diagnostic_feedback_) {
        try {
            const int ret = utrack_->SwitchSet(true);
            bool enabled = false, tracking = false;
            utrack_->SwitchGet(enabled);
            utrack_->IsTracking(tracking);
            if (command_source_ == "uwb") {
                spdlog::warn("[VisionLoco] UWB 外部控制：SwitchSet ret={} enabled={} tracking={}，"
                             "vx 硬上限 {:.2f}m/s。",
                             ret, enabled, tracking, max_vx_);
            } else {
                spdlog::info("[VisionLoco] UWB 仅作运动反馈：enabled={} tracking={}，"
                             "不参与 {} 命令生成。",
                             enabled, tracking, command_source_);
            }
        } catch (const std::exception& e) {
            if (command_source_ == "uwb")
                spdlog::error("[VisionLoco] UWB 使能失败，将保持零速度: {}", e.what());
            else
                spdlog::warn("[VisionLoco] UWB 诊断反馈不可用: {}", e.what());
        }
    }
    if (command_source_ == "nav") {
        spdlog::warn("[VisionLoco] loco 阶段无 nav actor：command_source=nav 等价零速度，"
                     "正式 loco 测试请用 fixed / uwb。");
    } else if (command_source_ == "fixed") {
        spdlog::warn("[VisionLoco] 固定外部控制 cmd=[{:.3f},{:.3f},{:.3f}]。",
                     fixed_cmd_[0], fixed_cmd_[1], fixed_cmd_[2]);
    }

    running_ = true;
    policy_thread_ = std::thread([this] { policy_loop(); });
}

void State_VisionLoco::policy_loop()
{
    using clock = std::chrono::steady_clock;
    const auto dt = std::chrono::duration_cast<clock::duration>(
        std::chrono::duration<double>(step_dt_));
    auto next_tick = clock::now() + dt;
    const auto t_start = clock::now();
    int catch_step_frame = 0;
    int catch_step_side = 0;
    bool catch_step_active = false;
    bool depth_was_fresh = false;
    bool depth_ever_fresh = false;
    auto last_depth_warning = clock::time_point{};
    bool uwb_ever_control_active = command_source_ != "uwb";
    auto uwb_initial_wait_start = t_start;
    auto last_uwb_wait_warning = clock::time_point{};
    bool uwb_initial_timeout_reported = false;
    bool policy_start_pose_ready = !policy_start_pose_gate_enabled_;
    float policy_start_pose_stable_s = 0.0f;
    auto policy_start_pose_wait_start = t_start;
    auto last_pose_wait_warning = clock::time_point{};

    while (running_) {
        const auto loop_start = clock::now();
        robot_->update();                          // 刷新 IMU/关节（策略序）
        orientation_bad_ = bad_orientation(robot_->data.projected_gravity_b, 1.0f);
        auto proprio = build_proprio();            // 45
        auto depth_snapshot = depth_->snapshot(depth_max_age_s_);
        auto depth = std::move(depth_snapshot.depth);

        if (!depth_snapshot.fresh) {
            if (depth_ever_fresh) {
                // Do not freeze an arbitrary policy target while a leg may be
                // in swing. Bridge one cycle at the measured joints, then let
                // FixStand perform its supported interpolation.
                {
                    std::lock_guard<std::mutex> lk(tgt_mtx_);
                    if (joint_target_.size() != 12) joint_target_.resize(12);
                    for (int i = 0; i < 12; ++i)
                        joint_target_[i] = robot_->data.joint_pos[i];
                    have_target_ = true;
                    // CtrlFSM checks transitions after VisionLoco::run().
                    // Require one publication of this measured bridge target
                    // before the fault is allowed to enter FixStand.
                    policy_fault_after_publish_sequence_ =
                        target_publish_sequence_.load() + 1;
                }
                spdlog::critical(
                    "[VisionLoco] runtime depth stale: age={:.3f}s seq={} "
                    "frame={} raw_valid={:.3f} restarts={}; requesting FixStand",
                    depth_snapshot.age_s, depth_snapshot.sequence,
                    depth_snapshot.frame_number, depth_snapshot.raw_valid_frac,
                    depth_snapshot.restart_count);
                update_telemetry_operation(
                    isaaclab::TelemetryOperation::Failsafe,
                    "runtime depth stream became stale");
                log_telemetry_event(
                    "ERROR", "DEPTH_STALE", "runtime depth watchdog requested FixStand",
                    isaaclab::TelemetryOperation::Failsafe);
                if (diag_) diag_.flush();
                policy_fault_ = true;
                running_ = false;
                break;
            }
            depth_was_fresh = false;
            depth_escape_active_ = false;
            depth_escape_flipped_ = false;
            depth_escape_evidence_ = 0;
            depth_warning_evidence_ = 0;
            depth_escape_clear_frames_ = 0;
            depth_escape_pivot_frames_ = 0;
            depth_escape_total_frames_ = 0;
            depth_warning_strength_ = 0.0f;
            uwb_turn_in_place_active_ = false;
            last_exec_cmd_ = {0.0f, 0.0f, 0.0f};
            runner_->set_cmd_override(true, 0.0f, 0.0f, 0.0f);

            const float waiting_for_first_frame_s =
                std::chrono::duration<float>(loop_start - t_start).count();
            if (waiting_for_first_frame_s >= depth_initial_timeout_s_) {
                spdlog::critical(
                    "[VisionLoco] no healthy initial depth after {:.3f}s "
                    "(seq={} frame={} raw_valid={:.3f} restarts={}); requesting FixStand",
                    waiting_for_first_frame_s, depth_snapshot.sequence,
                    depth_snapshot.frame_number, depth_snapshot.raw_valid_frac,
                    depth_snapshot.restart_count);
                update_telemetry_operation(
                    isaaclab::TelemetryOperation::Failsafe,
                    "initial depth timeout");
                log_telemetry_event(
                    "ERROR", "DEPTH_INITIAL_TIMEOUT",
                    "no healthy depth frame before timeout",
                    isaaclab::TelemetryOperation::Failsafe);
                policy_fault_ = true;
                running_ = false;
                break;
            }
            if (last_depth_warning == clock::time_point{} ||
                std::chrono::duration<float>(loop_start - last_depth_warning).count() >= 1.0f) {
                spdlog::warn(
                    "[VisionLoco] waiting for initial depth: age={:.3f}s seq={} "
                    "frame={} raw_valid={:.3f} restarts={} waited={:.3f}s; "
                    "holding default stand",
                    depth_snapshot.age_s, depth_snapshot.sequence,
                    depth_snapshot.frame_number, depth_snapshot.raw_valid_frac,
                    depth_snapshot.restart_count, waiting_for_first_frame_s);
                last_depth_warning = loop_start;
            }

            std::this_thread::sleep_until(next_tick);
            next_tick += dt;
            if (clock::now() > next_tick + dt) next_tick = clock::now() + dt;
            continue;
        }

        if (!depth_was_fresh) {
            if (!depth_ever_fresh) uwb_initial_wait_start = loop_start;
            runner_->reset();
            last_exec_cmd_ = {0.0f, 0.0f, 0.0f};
            depth_escape_active_ = false;
            depth_escape_flipped_ = false;
            depth_escape_evidence_ = 0;
            depth_warning_evidence_ = 0;
            depth_escape_clear_frames_ = 0;
            depth_escape_pivot_frames_ = 0;
            depth_escape_total_frames_ = 0;
            depth_warning_strength_ = 0.0f;
            uwb_turn_in_place_active_ = false;
            spdlog::info("[VisionLoco] depth recovered: age={:.3f}s seq={} "
                         "restart_attempts={}; resuming from zero command",
                         depth_snapshot.age_s, depth_snapshot.sequence,
                         depth_snapshot.restart_count);
            const auto next_operation = command_source_ == "uwb"
                ? isaaclab::TelemetryOperation::WaitUwb
                : isaaclab::TelemetryOperation::Stand;
            update_telemetry_operation(next_operation, "healthy depth stream acquired");
            log_telemetry_event(
                "INFO", "DEPTH_READY", "first healthy depth frame accepted",
                next_operation);
        }
        depth_was_fresh = true;
        depth_ever_fresh = true;

        // Before the first policy step, require distinct fresh UWB callbacks.
        // Counting here at 50 Hz would count one low-rate packet repeatedly;
        // the callback owns the streak and this loop only consumes its snapshot.
        if (!uwb_ever_control_active && command_source_ == "uwb") {
            UwbSample initial_uwb;
            {
                std::lock_guard<std::mutex> lk(sensor_mtx_);
                initial_uwb = uwb_;
            }
            const auto snapshot_time = clock::now();
            const float received_age_s = initial_uwb.received
                ? std::max(
                      0.0f, std::chrono::duration<float>(
                                snapshot_time - initial_uwb.received_at).count())
                : -1.0f;
            const float valid_age_s = initial_uwb.filtered_goal_valid
                ? std::max(
                      0.0f, std::chrono::duration<float>(
                                snapshot_time - initial_uwb.valid_received_at).count())
                : -1.0f;
            const bool control_values_finite =
                std::isfinite(initial_uwb.goal[0]) &&
                std::isfinite(initial_uwb.goal[1]) &&
                std::isfinite(initial_uwb.goal[2]);
            const bool initial_uwb_ready =
                initial_uwb.initial_valid_streak >= uwb_initial_valid_samples_ &&
                initial_uwb.filtered_goal_valid && control_values_finite &&
                initial_uwb.goal[2] >= 0.0f &&
                initial_uwb.error_state == 0 &&
                initial_uwb.enabled_from_app == 1 &&
                valid_age_s <= uwb_stale_timeout_s_;

            if (!initial_uwb_ready) {
                update_telemetry_operation(
                    isaaclab::TelemetryOperation::WaitUwb,
                    "waiting for consecutive valid UWB packets");
                last_exec_cmd_ = {0.0f, 0.0f, 0.0f};
                uwb_control_active_ = false;
                runner_->set_cmd_override(true, 0.0f, 0.0f, 0.0f);
                const float wait_s = std::chrono::duration<float>(
                    snapshot_time - uwb_initial_wait_start).count();
                if (wait_s >= uwb_initial_timeout_s_ &&
                    !uwb_initial_timeout_reported) {
                    spdlog::error(
                        "[VisionLoco] no stable initial UWB control after {:.3f}s "
                        "(need {} consecutive fresh callbacks); remaining in guarded "
                        "stand until UWB becomes valid",
                        wait_s, uwb_initial_valid_samples_);
                    uwb_initial_timeout_reported = true;
                }
                if (last_uwb_wait_warning == clock::time_point{} ||
                    std::chrono::duration<float>(
                        snapshot_time - last_uwb_wait_warning).count() >= 5.0f) {
                    spdlog::warn(
                        "[VisionLoco] waiting for initial UWB: seq={} streak={}/{} "
                        "received={} received_age={:.3f}s last_valid_age={:.3f}s "
                        "error={} enabled={}; holding default stand",
                        initial_uwb.received_sequence,
                        initial_uwb.initial_valid_streak,
                        uwb_initial_valid_samples_,
                        initial_uwb.received ? 1 : 0, received_age_s, valid_age_s,
                        initial_uwb.error_state, initial_uwb.enabled_from_app);
                    last_uwb_wait_warning = snapshot_time;
                }
                std::this_thread::sleep_until(next_tick);
                next_tick += dt;
                if (clock::now() > next_tick + dt) next_tick = clock::now() + dt;
                continue;
            }
        }

        if (!policy_start_pose_ready) {
            float max_pose_error = 0.0f;
            int max_pose_error_joint = -1;
            for (int i = 0; i < 12; ++i) {
                const float error = std::fabs(
                    robot_->data.joint_pos[i] - default_joint_pos_[i]);
                if (error > max_pose_error) {
                    max_pose_error = error;
                    max_pose_error_joint = i;
                }
            }
            const float pose_tilt = std::max(
                std::fabs(robot_->data.projected_gravity_b[0]),
                std::fabs(robot_->data.projected_gravity_b[1]));
            const float pose_wait_s = std::chrono::duration<float>(
                loop_start - policy_start_pose_wait_start).count();
            const bool hard_not_ready =
                max_pose_error >= policy_start_pose_hard_error_rad_ ||
                pose_tilt >= policy_start_pose_hard_tilt_;
            if (hard_not_ready) {
                std::ostringstream reason;
                reason << "policy start pose unsafe; max_error=" << max_pose_error
                       << "; joint=" << max_pose_error_joint
                       << "; tilt=" << pose_tilt
                       << "; wait for FixStand to finish before VisionLoco";
                log_telemetry_event(
                    "ERROR", "POLICY_START_POSE_UNSAFE", reason.str(),
                    isaaclab::TelemetryOperation::Failsafe);
                request_fixstand_from_measured_pose(reason.str().c_str());
                break;
            }
            const bool pose_stable =
                max_pose_error <= policy_start_pose_max_error_rad_ &&
                pose_tilt <= policy_start_pose_max_tilt_;
            policy_start_pose_stable_s = pose_stable
                ? policy_start_pose_stable_s + step_dt_ : 0.0f;
            if (policy_start_pose_stable_s >= policy_start_pose_confirm_s_) {
                policy_start_pose_ready = true;
                runner_->reset();
                spdlog::info(
                    "[VisionLoco] policy start pose ready: max_err={:.3f}rad "
                    "tilt={:.3f}; starting recurrent policy",
                    max_pose_error, pose_tilt);
                log_telemetry_event(
                    "INFO", "POLICY_START_POSE_READY",
                    "standing pose stable; recurrent policy enabled",
                    isaaclab::TelemetryOperation::Stand);
            } else {
                update_telemetry_operation(
                    isaaclab::TelemetryOperation::Stand,
                    "waiting for standing pose before policy inference");
                last_exec_cmd_ = {0.0f, 0.0f, 0.0f};
                runner_->set_cmd_override(true, 0.0f, 0.0f, 0.0f);
                if (pose_wait_s >= policy_start_pose_timeout_s_) {
                    std::ostringstream reason;
                    reason << "policy start pose timeout; max_error=" << max_pose_error
                           << "; joint=" << max_pose_error_joint
                           << "; tilt=" << pose_tilt;
                    log_telemetry_event(
                        "ERROR", "POLICY_START_POSE_TIMEOUT", reason.str(),
                        isaaclab::TelemetryOperation::Failsafe);
                    request_fixstand_from_measured_pose(reason.str().c_str());
                    break;
                }
                if (last_pose_wait_warning == clock::time_point{} ||
                    std::chrono::duration<float>(
                        loop_start - last_pose_wait_warning).count() >= 1.0f) {
                    spdlog::warn(
                        "[VisionLoco] waiting for stand pose: max_err={:.3f}rad "
                        "joint={} tilt={:.3f} stable={:.2f}/{:.2f}s",
                        max_pose_error, max_pose_error_joint, pose_tilt,
                        policy_start_pose_stable_s, policy_start_pose_confirm_s_);
                    last_pose_wait_warning = loop_start;
                }
                std::this_thread::sleep_until(next_tick);
                next_tick += dt;
                if (clock::now() > next_tick + dt) next_tick = clock::now() + dt;
                continue;
            }
        }

        auto goal = goal_;
        const bool depth_escape_was_active = depth_escape_active_;
        EscapeDepthStats escape_depth{};
        escape_depth.turn_sign = depth_escape_sign_;
        float depth_speed_scale = 1.0f;
        float depth_avoid_wz = 0.0f;
        if (depth_escape_enabled_) {
            escape_depth = escape_depth_stats(depth);
            if (escape_depth.front_warning) {
                if (!depth_escape_active_ && depth_warning_evidence_ == 0)
                    depth_escape_sign_ = escape_depth.turn_sign;
                depth_warning_evidence_ = std::min(
                    20, depth_warning_evidence_ + 1);
            } else {
                depth_warning_evidence_ = std::max(
                    0, depth_warning_evidence_ - 1);
            }

            const float warning_target = depth_warning_evidence_ >= 3
                ? escape_depth.warning_strength : 0.0f;
            const float warning_alpha = std::clamp(
                8.0f * step_dt_, 0.0f, 1.0f);
            depth_warning_strength_ += warning_alpha *
                (warning_target - depth_warning_strength_);
            depth_warning_strength_ = std::clamp(
                depth_warning_strength_, 0.0f, 1.0f);
            if (!depth_escape_active_ && depth_warning_strength_ > 0.01f) {
                depth_speed_scale = 1.0f - depth_warning_strength_ *
                    (1.0f - depth_warning_min_speed_scale_);
                depth_avoid_wz = depth_escape_sign_ *
                    depth_warning_max_wz_ * depth_warning_strength_;
            }

            if (escape_depth.front_wall) {
                depth_escape_evidence_ = std::min(20, depth_escape_evidence_ + 1);
            } else {
                depth_escape_evidence_ = std::max(0, depth_escape_evidence_ - 1);
            }
            if (!depth_escape_active_ && depth_escape_evidence_ >= 5) {
                depth_escape_active_ = true;
                depth_escape_flipped_ = false;
                depth_escape_clear_frames_ = 0;
                depth_escape_pivot_frames_ = 0;
                depth_escape_total_frames_ = 0;
            } else if (depth_escape_active_) {
                // BRAKE -> PIVOT -> optional direction flip -> RELEASE. Do not
                // pivot with forward momentum or release on a momentary gap.
                depth_escape_total_frames_ = std::min(
                    10000, depth_escape_total_frames_ + 1);
                if (std::fabs(last_exec_cmd_[0]) < 0.04f)
                    depth_escape_pivot_frames_ = std::min(
                        10000, depth_escape_pivot_frames_ + 1);
                if (escape_depth.front_wall)
                    depth_escape_clear_frames_ = 0;
                else
                    depth_escape_clear_frames_ = std::min(
                        10000, depth_escape_clear_frames_ + 1);

                const int flip_frames = std::max(
                    1, static_cast<int>(std::ceil(
                        depth_escape_flip_s_ / step_dt_)));
                if (!depth_escape_flipped_ && escape_depth.front_wall &&
                    depth_escape_total_frames_ >= flip_frames) {
                    depth_escape_sign_ = -depth_escape_sign_;
                    depth_escape_flipped_ = true;
                    depth_escape_pivot_frames_ = 0;
                    spdlog::warn(
                        "[VisionLoco] depth escape made no clearance; switching "
                        "turn direction to {}",
                        depth_escape_sign_ >= 0.0f ? "left" : "right");
                    log_telemetry_event(
                        "WARN", "DEPTH_ESCAPE_DIRECTION_FLIP",
                        "first escape direction remained blocked; trying opposite side",
                        depth_escape_sign_ >= 0.0f
                            ? isaaclab::TelemetryOperation::DepthEscapeLeft
                            : isaaclab::TelemetryOperation::DepthEscapeRight);
                }

                const int release_frames = std::max(
                    1, static_cast<int>(std::ceil(
                        depth_escape_release_s_ / step_dt_)));
                if (depth_escape_pivot_frames_ >= 60 &&
                    depth_escape_clear_frames_ >= release_frames) {
                    depth_escape_active_ = false;
                    depth_escape_flipped_ = false;
                    depth_escape_evidence_ = 0;
                    depth_escape_clear_frames_ = 0;
                    depth_escape_pivot_frames_ = 0;
                    depth_escape_total_frames_ = 0;
                }

                const int timeout_frames = std::max(
                    1, static_cast<int>(std::ceil(
                        depth_escape_timeout_s_ / step_dt_)));
                if (depth_escape_active_ && escape_depth.front_wall &&
                    depth_escape_total_frames_ >= timeout_frames) {
                    std::ostringstream reason;
                    reason << "depth escape timeout after "
                           << depth_escape_timeout_s_
                           << "s; both turn directions remained blocked";
                    log_telemetry_event(
                        "ERROR", "DEPTH_ESCAPE_TIMEOUT", reason.str(),
                        isaaclab::TelemetryOperation::Failsafe);
                    request_fixstand_from_measured_pose(reason.str().c_str());
                    break;
                }
            }
        } else {
            depth_escape_active_ = false;
            depth_escape_flipped_ = false;
            depth_escape_evidence_ = 0;
            depth_warning_evidence_ = 0;
            depth_escape_clear_frames_ = 0;
            depth_escape_pivot_frames_ = 0;
            depth_escape_total_frames_ = 0;
            depth_warning_strength_ = 0.0f;
        }
        if (!depth_escape_was_active && depth_escape_active_) {
            spdlog::warn(
                "[VisionLoco] depth obstacle confirmed: braking, then turning {} "
                "(near_ratio={:.3f}, core_ratio={:.3f}, "
                "left_clear={:.3f}, right_clear={:.3f})",
                depth_escape_sign_ >= 0.0f ? "left" : "right",
                escape_depth.near_ratio, escape_depth.core_near_ratio,
                escape_depth.left_clear,
                escape_depth.right_clear);
        } else if (depth_escape_was_active && !depth_escape_active_) {
            spdlog::info(
                "[VisionLoco] depth obstacle cleared after stable pivot: "
                "returning to UWB guidance");
        }
        std::array<float, 3> theory_cmd{};
        bool uwb_valid = false;
        float uwb_age_s = 0.0f, closing_speed = 0.0f;
        int uwb_error = 255, uwb_enabled = 0, uwb_channel = -1;
        auto exec_cmd = command_for_frame(
            goal, theory_cmd, uwb_valid, uwb_age_s, closing_speed,
            uwb_error, uwb_enabled, uwb_channel,
            !uwb_ever_control_active);
        if (!uwb_ever_control_active && command_source_ == "uwb") {
            if (uwb_valid) {
                uwb_ever_control_active = true;
                spdlog::info(
                    "[VisionLoco] initial UWB debounce passed: {}/{} fresh callbacks; "
                    "starting policy from zero command",
                    uwb_initial_valid_samples_, uwb_initial_valid_samples_);
                log_telemetry_event(
                    "INFO", "UWB_CONTROL_READY",
                    "initial UWB debounce passed; policy control enabled",
                    isaaclab::TelemetryOperation::Stand);
            } else {
                // A callback changed between the pre-gate snapshot and the
                // command snapshot. Fail closed and retry on the next frame.
                std::this_thread::sleep_until(next_tick);
                next_tick += dt;
                if (clock::now() > next_tick + dt) next_tick = clock::now() + dt;
                continue;
            }
        }

        SportSample recovery_sport;
        UwbSample recovery_uwb;
        {
            std::lock_guard<std::mutex> lk(sensor_mtx_);
            recovery_sport = sport_;
            recovery_uwb = uwb_;
        }
        const bool recovery_sport_values_finite =
            std::isfinite(recovery_sport.velocity[0]) &&
            std::isfinite(recovery_sport.velocity[1]) &&
            std::isfinite(recovery_sport.velocity[2]) &&
            std::isfinite(recovery_sport.yaw_speed) &&
            std::hypot(recovery_sport.velocity[0], recovery_sport.velocity[1]) <= 2.0f;
        const bool recovery_sport_fresh = recovery_sport.received &&
            recovery_sport_values_finite &&
            std::chrono::duration<float>(loop_start - recovery_sport.received_at).count() < 0.30f;
        const bool recovery_uwb_velocity_fresh = recovery_uwb.velocity_valid &&
            std::isfinite(recovery_uwb.body_velocity[0]) &&
            std::isfinite(recovery_uwb.body_velocity[1]) &&
            std::hypot(recovery_uwb.body_velocity[0], recovery_uwb.body_velocity[1]) <= 2.0f &&
            std::chrono::duration<float>(
                loop_start - recovery_uwb.velocity_received_at).count() < uwb_stale_timeout_s_;

        std::array<float, 2> recovery_front_force_by_leg{0.0f, 0.0f};
        std::array<float, 2> recovery_front_tau_by_leg{0.0f, 0.0f};
        float recovery_front_force = 0.0f;
        float recovery_front_tau = 0.0f;
        float recovery_max_tau = 0.0f;
        int recovery_max_temperature = 0;
        int recovery_support_feet = 0;
        bool recovery_support_count_valid = false;
        std::array<float, 4> telemetry_foot_force{};
        std::array<float, 4> telemetry_foot_force_est{};
        std::array<float, 12> telemetry_tau_est{};
        std::array<int, 12> telemetry_temperature{};
        {
            std::lock_guard<std::mutex> lk(FSMState::lowstate->mutex_);
            const auto& msg = FSMState::lowstate->msg_;
            std::array<float, 4> foot_force{};
            for (int foot = 0; foot < 4; ++foot) {
                telemetry_foot_force[foot] =
                    static_cast<float>(msg.foot_force()[foot]);
                telemetry_foot_force_est[foot] =
                    static_cast<float>(msg.foot_force_est()[foot]);
                foot_force[foot] = static_cast<float>(std::max(
                    std::abs(static_cast<int>(msg.foot_force()[foot])),
                    std::abs(static_cast<int>(msg.foot_force_est()[foot]))));
                recovery_support_count_valid |= foot_force[foot] > 0.0f;
                if (foot_force[foot] >= recovery_support_force_threshold_)
                    ++recovery_support_feet;
            }
            // Unitree foot order is FR, FL, RR, RL; policy front-leg order is FL, FR.
            recovery_front_force_by_leg = {foot_force[1], foot_force[0]};
            recovery_front_force = std::max(
                recovery_front_force_by_leg[0], recovery_front_force_by_leg[1]);
            for (int i = 0; i < 12; ++i) {
                const auto& motor = msg.motor_state()[joint_ids_map_[i]];
                telemetry_tau_est[i] = motor.tau_est();
                telemetry_temperature[i] = static_cast<int>(motor.temperature());
                const float tau = std::fabs(telemetry_tau_est[i]);
                recovery_max_tau = std::max(recovery_max_tau, tau);
                if ((i % 4) < 2) {
                    const int leg = i % 4;
                    recovery_front_tau_by_leg[leg] = std::max(
                        recovery_front_tau_by_leg[leg], tau);
                    recovery_front_tau = std::max(recovery_front_tau, tau);
                }
                recovery_max_temperature = std::max(
                    recovery_max_temperature, static_cast<int>(motor.temperature()));
            }
        }

        std::vector<float> recovery_previous_target;
        {
            std::lock_guard<std::mutex> lk(tgt_mtx_);
            recovery_previous_target = joint_target_;
        }
        std::array<float, 2> recovery_front_tracking_by_leg{0.0f, 0.0f};
        float recovery_front_tracking_error = 0.0f;
        float recovery_max_tracking_error = 0.0f;
        if (recovery_previous_target.size() == 12) {
            for (int i = 0; i < 12; ++i) {
                const float error = std::fabs(
                    recovery_previous_target[i] - robot_->data.joint_pos[i]);
                recovery_max_tracking_error = std::max(recovery_max_tracking_error, error);
                if ((i % 4) < 2) {
                    const int leg = i % 4;
                    recovery_front_tracking_by_leg[leg] = std::max(
                        recovery_front_tracking_by_leg[leg], error);
                    recovery_front_tracking_error = std::max(
                        recovery_front_tracking_error, error);
                }
            }
        }
        float recovery_mean_joint_speed = 0.0f;
        float recovery_max_joint_speed = 0.0f;
        for (int i = 0; i < 12; ++i) {
            recovery_mean_joint_speed += std::fabs(robot_->data.joint_vel[i]);
            recovery_max_joint_speed = std::max(
                recovery_max_joint_speed, std::fabs(robot_->data.joint_vel[i]));
        }
        recovery_mean_joint_speed /= 12.0f;
        const auto& recovery_pg = robot_->data.projected_gravity_b;
        const auto& recovery_av = robot_->data.root_ang_vel_b;

        isaaclab::StairRecoveryInput recovery_input;
        recovery_input.dt = step_dt_;
        recovery_input.command_vx = exec_cmd[0];
        recovery_input.command_wz = exec_cmd[2];
        recovery_input.control_valid = command_source_ == "fixed" ||
            (command_source_ == "uwb" && uwb_valid);
        recovery_input.retry_allowed = recovery_input.control_valid &&
            exec_cmd[0] > stair_recovery_config_.min_command_vx &&
            !uwb_stop_latched_;
        recovery_input.velocity_valid = recovery_sport_fresh || recovery_uwb_velocity_fresh;
        recovery_input.measured_vx = recovery_sport_fresh
            ? recovery_sport.velocity[0] : recovery_uwb.body_velocity[0];
        recovery_input.distance_valid = command_source_ == "uwb" && uwb_valid;
        recovery_input.distance_m = goal.size() >= 3
            ? std::max(0.0f, goal[2] * std::cos(goal[1])) : 0.0f;
        recovery_input.front_tracking_error_rad = recovery_front_tracking_error;
        recovery_input.max_tracking_error_rad = recovery_max_tracking_error;
        recovery_input.front_force = recovery_front_force;
        recovery_input.front_torque_nm = recovery_front_tau;
        recovery_input.max_torque_nm = recovery_max_tau;
        recovery_input.mean_joint_speed_rad_s = recovery_mean_joint_speed;
        recovery_input.max_joint_speed_rad_s = recovery_max_joint_speed;
        recovery_input.body_ang_speed_rad_s = std::max(
            {std::fabs(recovery_av[0]), std::fabs(recovery_av[1]),
             std::fabs(recovery_av[2])});
        recovery_input.tilt = std::max(
            std::fabs(recovery_pg[0]), std::fabs(recovery_pg[1]));
        recovery_input.support_count_valid = recovery_support_count_valid;
        recovery_input.support_feet = recovery_support_feet;
        recovery_input.max_temperature_c = recovery_max_temperature;

        // 部署侧卡楼梯恢复已移除：保留输入采集仅为兼容旧日志结构，
        // 策略动作、命令和 LSTM 状态不再被规则监督器替换。
        const auto recovery_decision = isaaclab::StairRecoveryDecision{};
        if (recovery_decision.phase != last_stair_recovery_phase_) {
            const auto previous_recovery_phase = last_stair_recovery_phase_;
            spdlog::warn(
                "[VisionLoco] STAIR_RECOVERY {} -> {} vx_cmd={:.3f} vx_filt={:.3f} "
                "front_err={:.3f} max_err={:.3f} force={:.1f} front_tau={:.1f} "
                "max_tau={:.1f} tilt={:.3f} temp={} retry={}",
                isaaclab::stair_recovery_phase_name(last_stair_recovery_phase_),
                isaaclab::stair_recovery_phase_name(recovery_decision.phase),
                exec_cmd[0], recovery_decision.filtered_vx,
                recovery_front_tracking_error, recovery_max_tracking_error,
                recovery_front_force, recovery_front_tau, recovery_max_tau,
                recovery_input.tilt, recovery_max_temperature,
                recovery_decision.retry_count);
            std::ostringstream detail;
            detail << isaaclab::stair_recovery_phase_name(previous_recovery_phase)
                   << " -> "
                   << isaaclab::stair_recovery_phase_name(recovery_decision.phase)
                   << "; vx_cmd=" << exec_cmd[0]
                   << "; vx_filtered=" << recovery_decision.filtered_vx
                   << "; front_tracking_error=" << recovery_front_tracking_error
                   << "; max_tracking_error=" << recovery_max_tracking_error
                   << "; front_force=" << recovery_front_force
                   << "; front_tau=" << recovery_front_tau
                   << "; max_tau=" << recovery_max_tau
                   << "; tilt=" << recovery_input.tilt
                   << "; max_temperature=" << recovery_max_temperature
                   << "; retry=" << recovery_decision.retry_count;
            log_telemetry_event(
                recovery_decision.phase == isaaclab::StairRecoveryPhase::Failsafe
                    ? "ERROR" : "WARN",
                "STAIR_RECOVERY_TRANSITION", detail.str(), last_operation_);
            last_stair_recovery_phase_ = recovery_decision.phase;
        }
        if (recovery_decision.entered_retract) {
            recovery_retract_start_target_ = recovery_previous_target.size() == 12
                ? recovery_previous_target : default_joint_pos_;
            const auto leg_score = [&](int leg) {
                return recovery_front_tracking_by_leg[leg] /
                           stair_recovery_config_.front_tracking_error_rad +
                       recovery_front_tau_by_leg[leg] /
                           stair_recovery_config_.front_torque_threshold_nm +
                       0.25f * recovery_front_force_by_leg[leg] /
                           stair_recovery_config_.front_force_threshold;
            };
            recovery_blocked_front_leg_ = leg_score(0) >= leg_score(1) ? 0 : 1;
            recovery_stand_target_ = recovery_retract_start_target_;
            const int thigh = 4 + recovery_blocked_front_leg_;
            const int calf = 8 + recovery_blocked_front_leg_;
            recovery_stand_target_[thigh] = std::clamp(
                recovery_stand_target_[thigh] + recovery_thigh_retract_delta_,
                target_lower_[thigh], target_upper_[thigh]);
            recovery_stand_target_[calf] = std::clamp(
                recovery_stand_target_[calf] - recovery_calf_flex_delta_,
                target_lower_[calf], target_upper_[calf]);
            spdlog::warn(
                "[VisionLoco] STAIR_RECOVERY selected {} front leg; "
                "three support-leg targets frozen, retract delta thigh={:.3f} calf={:.3f}",
                recovery_blocked_front_leg_ == 0 ? "FL" : "FR",
                recovery_thigh_retract_delta_, -recovery_calf_flex_delta_);
        }
        if (recovery_decision.reset_recurrent_state) {
            runner_->set_cmd_override(true, 0.0f, 0.0f, 0.0f);
            runner_->reset();
            {
                std::lock_guard<std::mutex> lk(tgt_mtx_);
                last_action_raw_.resize(12);
                for (int i = 0; i < 12; ++i) {
                    const float actual = std::clamp(
                        robot_->data.joint_pos[i], target_lower_[i], target_upper_[i]);
                    last_action_raw_[i] = (actual - act_offset_[i]) / act_scale_;
                }
            }
            spdlog::info(
                "[VisionLoco] STAIR_RECOVERY recurrent state reset; "
                "last_action rebased from measured joints");
            // build_proprio() ran at the beginning of this control frame. Rebuild
            // it so the first post-reset inference sees the rebased action now,
            // not one frame later.
            proprio = build_proprio();
        }
        if (recovery_decision.request_fixstand) {
            request_fixstand_from_measured_pose("STAIR_RECOVERY failed or unsafe");
            break;
        }

        const bool recovery_active =
            recovery_decision.phase == isaaclab::StairRecoveryPhase::Retract ||
            recovery_decision.phase == isaaclab::StairRecoveryPhase::Settle ||
            recovery_decision.phase == isaaclab::StairRecoveryPhase::Retry ||
            recovery_decision.phase == isaaclab::StairRecoveryPhase::Release;
        if (recovery_active) {
            exec_cmd = {recovery_decision.command_vx, 0.0f,
                        recovery_decision.command_wz};
            last_exec_cmd_ = exec_cmd;
        }

        // Preserve recurrent state and goal/action history while braking.  A
        // reset here removes the support step exactly when momentum remains.
        if (recovery_active) {
            catch_step_frame = 0;
            catch_step_active = false;
            uwb_stop_settled_ = false;
            uwb_stop_stable_frames_ = 0;
            uwb_stop_settle_frames_ = 0;
            uwb_stop_pose_captured_ = false;
            uwb_stop_hold_target_.clear();
            uwb_stop_hold_action_.clear();
        } else if (!uwb_stop_latched_) {
            catch_step_frame = 0;
            catch_step_active = false;
            uwb_stop_settled_ = false;
            uwb_stop_stable_frames_ = 0;
            uwb_stop_settle_frames_ = 0;
            uwb_stop_pose_captured_ = false;
            uwb_stop_hold_target_.clear();
            uwb_stop_hold_action_.clear();
        } else {
            if (!catch_step_active) {
                catch_step_active = true;
                catch_step_frame = 0;
                // Choose the front leg that is currently slightly farther
                // back.  This minimizes the discontinuity when starting the
                // capture step (0 = FL, 1 = FR).
                catch_step_side =
                    robot_->data.joint_pos[4] >= robot_->data.joint_pos[5] ? 0 : 1;
            } else {
                ++catch_step_frame;
            }
            SportSample sport;
            UwbSample uwb;
            {
                std::lock_guard<std::mutex> lk(sensor_mtx_);
                sport = sport_;
                uwb = uwb_;
            }
            const bool sport_fresh = sport.received &&
                std::chrono::duration<float>(loop_start - sport.received_at).count() < 0.30f;
            const bool uwb_velocity_fresh = uwb.velocity_valid &&
                std::chrono::duration<float>(loop_start - uwb.velocity_received_at).count() <
                    uwb_stale_timeout_s_;
            // Do not interpret missing Sport feedback as zero motion. In log5
            // Sport was absent while UWB still measured 0.22--0.28 m/s forward
            // and about -0.06 m/s lateral velocity, so the previous code froze
            // a support pose while the body was already falling left-front.
            const bool velocity_feedback_fresh = sport_fresh || uwb_velocity_fresh;
            const float feedback_vx = sport_fresh ? sport.velocity[0] : uwb.body_velocity[0];
            const float feedback_vy = sport_fresh ? sport.velocity[1] : uwb.body_velocity[1];
            const float feedback_wz = sport_fresh ? sport.yaw_speed : robot_->data.root_ang_vel_b[2];
            const float planar_speed = std::hypot(feedback_vx, feedback_vy);
            const bool cmd_quiet = std::fabs(exec_cmd[0]) < 0.025f &&
                                   std::fabs(exec_cmd[1]) < 0.025f &&
                                   std::fabs(exec_cmd[2]) < 0.08f;
            const bool measured_quiet = velocity_feedback_fresh &&
                                        planar_speed < 0.055f &&
                                        std::fabs(feedback_wz) < 0.12f;
            // UWB velocity can remain large after the robot has physically
            // settled (log6 reached 0.2--0.6 m/s indefinitely). Add a bounded
            // fallback based on actual joint/IMU motion, but only after 0.9 s
            // of zero-command braking so this cannot recreate log5's early hold.
            float mean_abs_joint_speed = 0.0f;
            for (int i = 0; i < 12; ++i)
                mean_abs_joint_speed += std::fabs(robot_->data.joint_vel[i]);
            mean_abs_joint_speed /= 12.0f;
            const bool fallback_quiet = catch_step_frame >= 45 &&
                                        mean_abs_joint_speed < 0.80f;
            const bool body_quiet = measured_quiet || fallback_quiet;
            const auto& pg = robot_->data.projected_gravity_b;
            const bool attitude_stable = std::fabs(pg[0]) < 0.12f &&
                                         std::fabs(pg[1]) < 0.12f;
            const auto& av = robot_->data.root_ang_vel_b;
            const bool rotation_quiet = std::fabs(av[0]) < 0.30f &&
                                         std::fabs(av[1]) < 0.30f &&
                                         std::fabs(av[2]) < 0.30f;
            // The distilled policy does not stand still for a zero command on
            // hardware. Never wait indefinitely for its joint velocity (or
            // noisy differentiated UWB velocity) to become quiet: after a
            // short catch-step window, start the bounded symmetric settle.
            const bool forced_settle = cmd_quiet && catch_step_frame >= 8;
            if (forced_settle && !uwb_stop_settled_) {
                uwb_stop_settled_ = true;
                spdlog::warn(
                    "[VisionLoco] stop: forcing symmetric settle after {} frames "
                    "(joint_speed={:.2f}rad/s)",
                    catch_step_frame, mean_abs_joint_speed);
            } else if (cmd_quiet && body_quiet && attitude_stable && rotation_quiet) {
                ++uwb_stop_stable_frames_;
            } else {
                uwb_stop_stable_frames_ = std::max(0, uwb_stop_stable_frames_ - 3);
            }
            // Measured velocity requires 0.4 s confirmation. The fallback has
            // already waited 0.9 s, so another 0.2 s of stable support suffices.
            const int required_stable_frames = measured_quiet ? 20 : 10;
            if (!uwb_stop_settled_ &&
                uwb_stop_stable_frames_ >= required_stable_frames)
                uwb_stop_settled_ = true;
            if (uwb_stop_settled_)
                ++uwb_stop_settle_frames_;
            else
                uwb_stop_settle_frames_ = 0;
        }
        // loco 阶段速度命令始终由外部（fixed/uwb/零）注入 proprio[6:9]。
        const bool learned_nav_active = command_source_ == "nav";
        runner_->set_cmd_override(
            !learned_nav_active, exec_cmd[0], exec_cmd[1], exec_cmd[2]);
        isaaclab::LocoOutput out;
        try {
            if (recovery_decision.skip_policy) {
                std::vector<float> desired_target = recovery_stand_target_;
                if (recovery_decision.phase == isaaclab::StairRecoveryPhase::Retract &&
                    recovery_retract_start_target_.size() == 12) {
                    const float blend = isaaclab::quintic_smoothstep(
                        recovery_decision.phase_progress);
                    for (int i = 0; i < 12; ++i)
                        desired_target[i] = recovery_retract_start_target_[i] + blend *
                            (recovery_stand_target_[i] - recovery_retract_start_target_[i]);
                }
                out.joint.resize(12);
                for (int i = 0; i < 12; ++i)
                    out.joint[i] = (desired_target[i] - act_offset_[i]) / act_scale_;
                out.cmd.assign(exec_cmd.begin(), exec_cmd.end());
                out.cmd_raw = out.cmd;
                out.clearance.assign(3, 0.0f);
                out.inference_ms = 0.0f;
            } else {
                out = runner_->act(depth, proprio, goal);
                if (recovery_decision.action_gain_blend > 0.0f) {
                    const float thigh_gain = 1.0f + recovery_decision.action_gain_blend *
                        (stair_recovery_config_.retry_thigh_gain - 1.0f);
                    const float calf_gain = 1.0f + recovery_decision.action_gain_blend *
                        (stair_recovery_config_.retry_calf_gain - 1.0f);
                    for (int i = 4; i < 8; ++i)
                        out.joint[i] *= thigh_gain;
                    for (int i = 8; i < 12; ++i)
                        out.joint[i] *= calf_gain;
                }
            }
            const bool joint_finite = std::all_of(
                out.joint.begin(), out.joint.end(), [](float value) {
                    return std::isfinite(value);
                });
            if (!joint_finite ||
                !finite_and_bounded(out.cmd, 10.0f) ||
                !finite_and_bounded(out.clearance, 2.0f)) {
                throw std::runtime_error("ONNX 输出包含非有限值或越过安全量级");
            }
            if (!finite_and_bounded(out.joint, max_raw_action_abs_)) {
                throw std::runtime_error("ONNX 输出 raw action 越过安全量级");
            }
            if (!learned_nav_active) {
                for (int i = 0; i < 3; ++i)
                    if (std::fabs(out.cmd[i] - exec_cmd[i]) > 1e-4f)
                        throw std::runtime_error("cmd override 隔离校验失败");
            } else {
                // loco 阶段 nav 分支恒零；cmd 回显为 0，与 exec_cmd 一致。
                std::copy(out.cmd.begin(), out.cmd.end(), exec_cmd.begin());
                theory_cmd = exec_cmd;
                last_exec_cmd_ = exec_cmd;
            }
            consecutive_errors_ = 0;
        } catch (const std::exception& e) {
            ++consecutive_errors_;
            spdlog::error("[VisionLoco] 推理异常 ({}/{}): {}",
                          consecutive_errors_, max_consecutive_errors_, e.what());
            log_telemetry_event(
                "ERROR", "INFERENCE_ERROR", e.what(),
                consecutive_errors_ >= max_consecutive_errors_
                    ? isaaclab::TelemetryOperation::Failsafe
                    : last_operation_);
            if (consecutive_errors_ >= max_consecutive_errors_) {
                request_fixstand_from_measured_pose("连续推理异常");
                break;
            }
            std::this_thread::sleep_until(next_tick);
            next_tick += dt;
            continue;
        }

        // 处理动作：raw 限幅/限速后再换算为关节目标。
        std::vector<float> tgt(12);
        std::vector<float> safe_raw(12);
        std::vector<float> previous_action(12, 0.0f);
        {
            std::lock_guard<std::mutex> lk(tgt_mtx_);
            previous_action = last_action_raw_;
        }
        if (previous_action.size() != 12) previous_action.assign(12, 0.0f);
        for (int i = 0; i < 12; ++i) {
            float raw = out.joint[i];
            if (action_safety_enabled_) {
                const float bounded = std::clamp(
                    raw, -raw_action_soft_limit_, raw_action_soft_limit_);
                if (bounded != raw) ++action_clip_count_;
                const float rate_limited = previous_action[i] + std::clamp(
                    bounded - previous_action[i],
                    -raw_action_delta_limit_, raw_action_delta_limit_);
                if (rate_limited != bounded) ++action_rate_clip_count_;
                raw = rate_limited;
            } else {
                raw = std::clamp(raw, -raw_action_clip_, raw_action_clip_);
            }

            float target = act_offset_[i] + act_scale_ * raw;
            if (action_safety_enabled_) {
                const float limited = std::clamp(
                    target, target_lower_[i], target_upper_[i]);
                if (limited != target) ++target_clip_count_;
                target = limited;
                raw = (target - act_offset_[i]) / act_scale_;
            } else {
                target = std::clamp(target, act_clip_lo_, act_clip_hi_);
            }
            safe_raw[i] = raw;
            tgt[i] = target;
        }

        // ?????????????????????????
        // ?????????????????????????????
        // ????????????????????????
        const auto &pg = robot_->data.projected_gravity_b;
        const bool forward_posture_active =
            forward_posture_enabled_ && !uwb_stop_latched_ &&
            last_exec_cmd_[0] >= forward_posture_min_vx_ &&
            std::fabs(last_exec_cmd_[1]) <= 0.04f &&
            std::fabs(last_exec_cmd_[2]) <= forward_posture_max_wz_ &&
            std::fabs(pg[0]) <= forward_posture_max_tilt_ &&
            std::fabs(pg[1]) <= forward_posture_max_tilt_;
        const float posture_goal = forward_posture_active ? 1.0f : 0.0f;
        const float posture_step = forward_posture_blend_rate_ * step_dt_;
        forward_posture_blend_ += std::clamp(
            posture_goal - forward_posture_blend_, -posture_step, posture_step);
        if (forward_posture_blend_ > 1.0e-4f) {
            for (int i = 0; i < 12; ++i) {
                tgt[i] += forward_posture_blend_ * forward_posture_offsets_[i];
                if (action_safety_enabled_)
                    tgt[i] = std::clamp(tgt[i], target_lower_[i], target_upper_[i]);
                else
                    tgt[i] = std::clamp(tgt[i], act_clip_lo_, act_clip_hi_);
                safe_raw[i] = (tgt[i] - act_offset_[i]) / act_scale_;
            }
        }

        if (recovery_decision.phase == isaaclab::StairRecoveryPhase::Retry &&
            recovery_stand_target_.size() == 12 &&
            recovery_decision.policy_blend < 1.0f) {
            for (int i = 0; i < 12; ++i) {
                tgt[i] = recovery_stand_target_[i] + recovery_decision.policy_blend *
                    (tgt[i] - recovery_stand_target_[i]);
                if (action_safety_enabled_)
                    tgt[i] = std::clamp(tgt[i], target_lower_[i], target_upper_[i]);
                else
                    tgt[i] = std::clamp(tgt[i], act_clip_lo_, act_clip_hi_);
                safe_raw[i] = (tgt[i] - act_offset_[i]) / act_scale_;
            }
        }

        if (uwb_stop_latched_ && uwb_stop_settled_ && !uwb_stop_pose_captured_) {
            // Symmetric four-foot settling: the old single-front-leg capture
            // step produced 0.5--0.7 rad left/right target differences and a
            // skewed support polygon.  Gradually mirror the ab/ad joints and
            // equalize each left/right thigh/calf pair instead, so the four
            // contact points converge to a rectangle/parallelogram before hold.
            const float x = std::clamp(
                (uwb_stop_settle_frames_ - 1) / 16.0f, 0.0f, 1.0f);
            const float settle = x * x * (3.0f - 2.0f * x);

            // Hip ab/ad signs are mirrored on the left and right legs. Keep
            // front and rear widths separate to avoid a sudden lateral shift.
            const float front_spread = 0.5f * (std::fabs(tgt[0]) + std::fabs(tgt[1]));
            const float rear_spread  = 0.5f * (std::fabs(tgt[2]) + std::fabs(tgt[3]));
            const std::array<float, 4> symmetric_hips{
                front_spread, -front_spread, rear_spread, -rear_spread};
            for (int i = 0; i < 4; ++i)
                tgt[i] += settle * (symmetric_hips[i] - tgt[i]);

            const float front_thigh = 0.5f * (tgt[4] + tgt[5]);
            const float rear_thigh  = 0.5f * (tgt[6] + tgt[7]);
            const float front_calf  = 0.5f * (tgt[8] + tgt[9]);
            const float rear_calf   = 0.5f * (tgt[10] + tgt[11]);
            const std::array<float, 8> symmetric_sagittal{
                front_thigh, front_thigh, rear_thigh, rear_thigh,
                front_calf, front_calf, rear_calf, rear_calf};
            for (int j = 0; j < 8; ++j) {
                const int i = j + 4;
                tgt[i] += settle * (symmetric_sagittal[j] - tgt[i]);
            }

            // Symmetry is a post-policy operation, so apply its own physical
            // joint slew relative to the command actually published on the
            // previous frame. Pair averaging can no longer cause a leg jump.
            std::vector<float> previous_target;
            {
                std::lock_guard<std::mutex> lk(tgt_mtx_);
                previous_target = joint_target_;
            }
            if (previous_target.size() == 12) {
                const float max_step = stop_joint_slew_rate_ * step_dt_;
                for (int i = 0; i < 12; ++i)
                    tgt[i] = previous_target[i] + std::clamp(
                        tgt[i] - previous_target[i], -max_step, max_step);
            }

            for (int i = 0; i < 12; ++i) {
                if (action_safety_enabled_)
                    tgt[i] = std::clamp(tgt[i], target_lower_[i], target_upper_[i]);
                else
                    tgt[i] = std::clamp(tgt[i], act_clip_lo_, act_clip_hi_);
                safe_raw[i] = (tgt[i] - act_offset_[i]) / act_scale_;
            }
        }
        {
            std::lock_guard<std::mutex> lk(tgt_mtx_);
            const bool stop_cmd_quiet = uwb_stop_latched_ &&
                                        std::fabs(last_exec_cmd_[0]) < 0.025f &&
                                        std::fabs(last_exec_cmd_[1]) < 0.025f &&
                                        std::fabs(last_exec_cmd_[2]) < 0.08f;
            if (stop_cmd_quiet && uwb_stop_settled_ &&
                uwb_stop_settle_frames_ >= 20 && !uwb_stop_pose_captured_) {
                // Capture this frame's slew-limited symmetric target. The old
                // code captured joint_target_ from the previous frame and
                // silently discarded the symmetric target computed above.
                uwb_stop_hold_target_ = tgt;
                uwb_stop_hold_action_ = safe_raw;
                uwb_stop_pose_captured_ = true;
                spdlog::info(
                    "[VisionLoco] stop: symmetric support captured after {} settle frames",
                    uwb_stop_settle_frames_);
            }
            if (stop_cmd_quiet && uwb_stop_pose_captured_) {
                // The distilled policy keeps walking at a zero velocity
                // command.  Hold the last support pose instead of continuing
                // policy stepping or retracting to an unsafe nominal pose.
                tgt = uwb_stop_hold_target_;
                safe_raw = uwb_stop_hold_action_;
            }
            joint_target_    = tgt;
            last_action_raw_ = safe_raw;            // 回喂与实际执行一致的安全动作
            have_target_     = true;
        }

        const auto work_end = clock::now();
        const float loop_ms =
            std::chrono::duration<float, std::milli>(work_end - loop_start).count();
        if (work_end > next_tick) ++deadline_misses_;

        if ((frame_ % 50) == 0) {
            spdlog::info("[VisionLoco] source={} theory=[{:.3f},{:.3f},{:.3f}] "
                         "exec=[{:.3f},{:.3f},{:.3f}] uwb_ok={} goal=[{:.2f},{:.2f},{:.2f},{:.2f}] "
                         "clr=[{:.2f},{:.2f},{:.2f}] infer={:.2f}ms loop={:.2f}ms miss={}",
                         command_source_, theory_cmd[0], theory_cmd[1], theory_cmd[2],
                         out.cmd[0], out.cmd[1], out.cmd[2],
                         uwb_valid, goal[0], goal[1], goal[2], goal[3],
                         out.clearance[0], out.clearance[1], out.clearance[2],
                         out.inference_ms, loop_ms, deadline_misses_);
        }

        isaaclab::TelemetryOperationInput operation_input;
        operation_input.depth_fresh = depth_snapshot.fresh;
        operation_input.uwb_required = command_source_ == "uwb";
        operation_input.uwb_ready = command_source_ != "uwb" || uwb_valid;
        operation_input.policy_fault = policy_fault_.load();
        operation_input.goal_stop_latched = uwb_stop_latched_;
        operation_input.goal_stop_settled = uwb_stop_settled_;
        operation_input.depth_escape_active = depth_escape_active_;
        operation_input.depth_escape_sign = depth_escape_sign_;
        operation_input.command_vx = exec_cmd[0];
        operation_input.command_wz = exec_cmd[2];
        operation_input.recovery_phase = recovery_decision.phase;
        const auto operation =
            isaaclab::classify_telemetry_operation(operation_input);
        const bool operation_changed =
            !have_last_operation_ || operation != last_operation_;
        std::string operation_detail;
        if (recovery_blocked_front_leg_ == 0) operation_detail = "blocked_leg=FL";
        if (recovery_blocked_front_leg_ == 1) operation_detail = "blocked_leg=FR";
        update_telemetry_operation(operation, operation_detail);
        write_depth_preview(
            depth, depth_snapshot.sequence, depth_snapshot.age_s,
            operation, operation_changed);

        // Readable long-term table. The controller still runs at step_dt; this
        // table is sampled at telemetry_frame_hz while safety events and every
        // UWB packet are written independently.
        if (diag_ && (frame_ % telemetry_log_every_n_) == 0) {
            DepthStats ds = depth_stats(depth);
            SportSample sport;
            UwbSample uwb;
            {
                std::lock_guard<std::mutex> lk(sensor_mtx_);
                sport = sport_;
                uwb = uwb_;
            }
            const auto log_now = clock::now();
            const float uwb_received_age_s = uwb.received
                ? std::chrono::duration<float>(log_now - uwb.received_at).count()
                : -1.0f;
            const float sport_age_s = sport.received
                ? std::chrono::duration<float>(log_now - sport.received_at).count()
                : -1.0f;
            const bool sport_valid = sport.received && sport_age_s <= 0.5f;
            const float expected_closing =
                exec_cmd[0] * std::cos(goal[0]) + exec_cmd[1] * std::sin(goal[0]);
            const float closing_error = uwb_valid ? closing_speed - expected_closing : 0.0f;
            const auto& av = robot_->data.root_ang_vel_b;
            const auto& pg = robot_->data.projected_gravity_b;
            const float uwb_velocity_age_s = uwb.velocity_valid
                ? std::chrono::duration<float>(
                      log_now - uwb.velocity_received_at).count()
                : -1.0f;
            const bool uwb_velocity_valid =
                uwb.velocity_valid && uwb_velocity_age_s <= uwb_stale_timeout_s_;
            const int feedback_source = sport_valid ? 1 : (uwb_velocity_valid ? 2 : 0);
            const bool feedback_valid = feedback_source != 0;
            const float feedback_age_s =
                sport_valid ? sport_age_s :
                (uwb_velocity_valid ? uwb_velocity_age_s : -1.0f);
            const float feedback_vx =
                sport_valid ? sport.velocity[0] :
                (uwb_velocity_valid ? uwb.body_velocity[0] : 0.0f);
            const float feedback_vy =
                sport_valid ? sport.velocity[1] :
                (uwb_velocity_valid ? uwb.body_velocity[1] : 0.0f);
            const float feedback_vz = sport_valid ? sport.velocity[2] : 0.0f;
            const float feedback_wz = sport_valid ? sport.yaw_speed : av[2];
            const auto& q = robot_->data.joint_pos;
            const auto& dq = robot_->data.joint_vel;
            std::vector<float> sent_target;
            std::uint64_t publish_sequence = 0;
            {
                std::lock_guard<std::mutex> lk(tgt_mtx_);
                sent_target = last_published_target_;
                publish_sequence = target_publish_sequence_.load();
            }
            if (sent_target.size() != 12) sent_target = default_joint_pos_;
            std::array<float, 12> tracking_error{};
            for (int i = 0; i < 12; ++i)
                tracking_error[i] = sent_target[i] - q[i];
            const long long t_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                clock::now() - telemetry_started_at_).count();
            diag_ << 2 << ',' << frame_ << ',' << unix_time_ms() << ',' << t_ms
                  << ',' << static_cast<int>(operation) << ','
                  << isaaclab::telemetry_operation_name(operation)
                  << ',' << loop_ms << ',' << out.inference_ms
                  << ',' << deadline_misses_ << ',' << consecutive_errors_
                  << ',' << publish_sequence;
            write_values(diag_, out.cmd);
            write_values(diag_, out.cmd_raw);
            write_values(diag_, theory_cmd);
            const int source_code =
                command_source_ == "fixed" ? 0 : (command_source_ == "uwb" ? 1 : 2);
            diag_ << ',' << source_code;
            write_values(diag_, goal);
            write_values(diag_, uwb.raw_goal);
            diag_ << ',' << (uwb_valid ? 1 : 0) << ',' << uwb_age_s
                  << ',' << uwb_error << ',' << uwb_enabled << ',' << uwb_channel
                  << ',' << (uwb.received ? 1 : 0) << ',' << uwb_received_age_s
                  << ',' << uwb.received_sequence
                  << ',' << uwb.initial_valid_streak
                  << ',' << uwb.raw_planar_distance
                  << ',' << (uwb.base_yaw_valid ? 1 : 0)
                  << ',' << uwb.base_yaw
                  << ',' << (uwb_velocity_valid ? 1 : 0)
                  << ',' << uwb_velocity_age_s
                  << ',' << uwb.body_velocity[0]
                  << ',' << uwb.body_velocity[1]
                  << ',' << (uwb_control_active_ ? 1 : 0)
                  << ',' << (uwb_stop_latched_ ? 1 : 0)
                  << ',' << closing_speed << ',' << expected_closing << ',' << closing_error
                  << ',' << (sport_valid ? 1 : 0) << ',' << sport_age_s;
            write_values(diag_, sport.velocity);
            diag_ << ',' << sport.yaw_speed
                  << ',' << (sport_valid ? sport.velocity[0] - exec_cmd[0] : 0.0f)
                  << ',' << (sport_valid ? sport.velocity[1] - exec_cmd[1] : 0.0f)
                  << ',' << (sport_valid ? sport.yaw_speed - exec_cmd[2] : 0.0f)
                  << ',' << feedback_source << ',' << (feedback_valid ? 1 : 0)
                  << ',' << feedback_age_s
                  << ',' << feedback_vx << ',' << feedback_vy << ',' << feedback_vz
                  << ',' << feedback_wz
                  << ',' << (feedback_valid ? feedback_vx - exec_cmd[0] : 0.0f)
                  << ',' << (feedback_valid ? feedback_vy - exec_cmd[1] : 0.0f)
                  << ',' << (feedback_valid ? feedback_wz - exec_cmd[2] : 0.0f);
            write_values(diag_, out.clearance);
            diag_ << ',' << ds.invalid_frac << ',' << ds.mean_valid
                  << ',' << ds.front_invalid << ',' << ds.front_min << ',' << ds.front_mean
                  << ',' << (depth_snapshot.fresh ? 1 : 0)
                  << ',' << depth_snapshot.age_s
                  << ',' << depth_snapshot.sequence
                  << ',' << depth_snapshot.restart_count
                  << ',' << depth_snapshot.raw_valid_frac
                  << ',' << depth_snapshot.frame_number
                  << ',' << action_clip_count_
                  << ',' << action_rate_clip_count_
                   << ',' << target_clip_count_
                   << ',' << av[0] << ',' << av[1] << ',' << av[2]
                   << ',' << pg[0] << ',' << pg[1] << ',' << pg[2]
                   << ',' << static_cast<int>(recovery_decision.phase)
                   << ',' << recovery_decision.retry_count
                   << ',' << recovery_decision.filtered_vx
                   << ',' << recovery_front_tracking_error
                   << ',' << recovery_front_force
                   << ',' << recovery_front_tau
                   << ',' << recovery_max_tau
                   << ',' << recovery_max_temperature
                   << ',' << (recovery_decision.secondary_evidence ? 1 : 0)
                   << ',' << recovery_decision.policy_blend
                   << ',' << recovery_decision.action_gain_blend
                   << ',' << recovery_blocked_front_leg_
                   << ',' << recovery_support_feet;
            write_values(diag_, telemetry_foot_force);
            write_values(diag_, telemetry_foot_force_est);
            for (int i = 0; i < q.size(); ++i) diag_ << ',' << q[i];
            for (int i = 0; i < dq.size(); ++i) diag_ << ',' << dq[i];
            write_values(diag_, telemetry_tau_est);
            write_values(diag_, telemetry_temperature);
            write_values(diag_, out.joint);
            write_values(diag_, safe_raw);
            write_values(diag_, tgt);
            write_values(diag_, sent_target);
            write_values(diag_, tracking_error);
            write_values(diag_, proprio);
            diag_ << '\n';
            ++telemetry_rows_;
            if ((telemetry_rows_ % static_cast<std::uint64_t>(log_flush_every_)) == 0)
                diag_.flush();
        }
        if ((frame_ % 250) == 0) maybe_rotate_telemetry_session(operation);

        ++frame_;
        std::this_thread::sleep_until(next_tick);
        next_tick += dt;
        if (clock::now() > next_tick + dt) next_tick = clock::now() + dt;
    }
}

void State_VisionLoco::run()
{
    std::lock_guard<std::mutex> lk(tgt_mtx_);
    if (!have_target_) return;
    for (int i = 0; i < (int)joint_ids_map_.size(); ++i) {
        lowcmd->msg_.motor_cmd()[joint_ids_map_[i]].q() = joint_target_[i];
    }
    last_published_target_ = joint_target_;
    target_publish_sequence_.fetch_add(1);
}

void State_VisionLoco::exit()
{
    running_ = false;
    if (policy_thread_.joinable()) policy_thread_.join();
    if (depth_) depth_->stop();
    log_telemetry_event(
        "INFO", "VISION_LOCO_EXIT", "controller state exited", last_operation_);
    close_telemetry_session(policy_fault_.load() ? "policy_fault" : "normal_exit");
}
