// Copyright (c) 2026.
// State_VisionLoco — Go2 lbc_loco 阶段部署 FSM 策略态（视觉运控 loco）。
//
// 与 State_VisionNav 结构完全一致，仅把推理核换成 LocoRunner（loco 阶段模型无 nav
// 分支）。obs 装配（proprio 45）、深度预处理、UWB 订阅与 command_for_frame 的 uwb
// 分支、诊断 CSV **全部保留**，与 vision-nav 部署链路一致，便于同一套现场流程复用。
//
// 不走官方 ManagerBasedRLEnv（其 obs/action 管理器假设单输出、标准 obs 项），
// 而是自建 proprio(45) + depth + goal(4)，调 LocoRunner（8 进 8 出 + LSTM 状态；
// nav 端口占位不参与计算），把输出 joint(12) 经 action scale/offset/clip 处理为
// 关节目标，按 joint_ids_map 下发 PD。
//
// 复用官方设施：BaseArticulation（IMU/关节读取，已按策略序映射）、FSMState（lowcmd/lowstate/
// 手柄 DSL 转移）、bad_orientation 安全检查（翻倒→Passive）。
//
// 部署目录约定（与 State_VisionNav 一致）：
//   <policy_dir>/exported/policy.onnx   ← export_loco_onnx.py 产出
//   <policy_dir>/params/deploy.yaml

#pragma once

// Active new-lhy contract: the current dog ONNX consumes depth, proprio and
// UWB goal. The UWB goal and proprio velocity command are projected from the
// same sample using the command contract saved by Track-LBC checkpoint 193386.

#include "FSM/FSMState.h"
#include "unitree_articulation.h"
#include "isaaclab/algorithms/loco_runner.h"
#include "isaaclab/algorithms/goal_command_adapter_193386.h"
#include "isaaclab/algorithms/stair_recovery_supervisor.h"
#include "isaaclab/algorithms/telemetry_utils.h"
#include "DepthSource.h"

#include <unitree/idl/go2/SportModeState_.hpp>
#include <unitree/idl/go2/UwbState_.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/robot/go2/utrack/utrack_client.hpp>

#include <atomic>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

class State_VisionLoco : public FSMState
{
public:
    State_VisionLoco(int state_mode, std::string state_string);
    ~State_VisionLoco();

    void enter() override;
    void run() override;
    void exit() override;

private:
    void policy_loop();
    void request_fixstand_from_measured_pose(const char* reason);
    void open_telemetry_session();
    void close_telemetry_session(const char* status);
    void log_telemetry_event(const char* severity, const char* event,
                             const std::string& detail,
                             isaaclab::TelemetryOperation operation);
    void update_telemetry_operation(isaaclab::TelemetryOperation operation,
                                    const std::string& detail);
    void prune_telemetry_sessions();
    void write_depth_preview(const std::vector<float>& depth,
                             std::uint64_t depth_sequence,
                             float depth_age_s,
                             isaaclab::TelemetryOperation operation,
                             bool force);
    void maybe_rotate_telemetry_session(
        isaaclab::TelemetryOperation operation);
    std::vector<float> build_proprio();   // 45, 策略序
    void on_uwb(const void* message);
    void on_sport_state(const void* message);
    std::array<float, 3> command_for_frame(
        std::vector<float>& goal,
        std::array<float, 3>& theory_cmd,
        bool& uwb_valid,
        float& uwb_age_s,
        float& closing_speed,
        int& uwb_error,
        int& uwb_enabled,
        int& uwb_channel,
        bool require_initial_uwb_debounce);
    std::array<float, 3> command_for_frame_legacy(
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
        bool require_initial_uwb_debounce);

    // ---- 来自 deploy.yaml ----
    std::vector<int>   joint_ids_map_;     // 策略序 i → SDK 电机下标
    std::vector<float> default_joint_pos_; // 策略序
    std::vector<float> stiffness_, damping_;
    std::vector<float> act_offset_;        // 动作 offset（= default_joint_pos）
    float act_scale_   = 0.25f;
    float act_clip_lo_ = -100.f, act_clip_hi_ = 100.f;
    float raw_action_clip_ = 3.0f;
    float proprio_clip_ = 100.f;
    float sc_ang_vel_ = 0.25f, sc_proj_g_ = 1.0f, sc_velcmd_ = 1.0f,
          sc_jpos_ = 1.0f, sc_jvel_ = 0.05f, sc_lastact_ = 1.0f;
    float step_dt_ = 0.02f;
    float depth_max_age_s_ = 0.25f;
    float depth_initial_timeout_s_ = 2.0f;

    // 部署侧楼梯恢复已移除；只保留监督器类型以兼容现有编译接口，默认永不介入。
    isaaclab::StairRecoveryConfig stair_recovery_config_{false};
    isaaclab::StairRecoverySupervisor stair_recovery_{};
    isaaclab::StairRecoveryPhase last_stair_recovery_phase_ =
        isaaclab::StairRecoveryPhase::Normal;
    std::vector<float> recovery_retract_start_target_;
    std::vector<float> recovery_stand_target_;
    float recovery_thigh_retract_delta_ = 0.18f;
    float recovery_calf_flex_delta_ = 0.25f;
    float recovery_support_force_threshold_ = 15.0f;
    int recovery_blocked_front_leg_ = -1; // 0=FL, 1=FR

    // ---- 来自 config.yaml ----
    std::vector<float> goal_;              // 4 (orientation,pitch,distance,yaw)
    std::string command_source_ = "fixed"; // fixed / uwb / nav
    std::array<float, 3> fixed_cmd_{0.15f, 0.0f, 0.0f};
    bool action_safety_enabled_ = false;
    float raw_action_soft_limit_ = 5.0f;
    float raw_action_delta_limit_ = 0.20f;
    std::vector<float> target_lower_;
    std::vector<float> target_upper_;
    std::array<float, 3> last_exec_cmd_{0.0f, 0.0f, 0.0f};
    isaaclab::GoalCommandConfig193386 goal_command_config_{};
    isaaclab::GoalCommandAdapter193386 goal_command_adapter_{};
    float max_vx_ = 0.60f, max_vy_ = 0.0f, max_wz_ = 0.40f;
    float yaw_kp_ = 0.8f, yaw_deadband_ = 0.08f;
    // Filter only when a fresh UWB packet arrives.  Filtering every 20 ms
    // would converge repeatedly to the same stale bearing and provide no
    // protection against the next low-rate packet jumping across zero.
    float uwb_bearing_alpha_ = 0.22f;
    float uwb_sign_flip_guard_ = 0.10f;
    float stop_distance_ = 0.60f, stop_release_distance_ = 0.80f,
          slow_distance_ = 1.40f;
    bool uwb_stop_latched_ = false;
    bool uwb_stop_settled_ = false;
    int uwb_stop_stable_frames_ = 0;
    int uwb_stop_settle_frames_ = 0;
    bool uwb_stop_pose_captured_ = false;
    std::vector<float> uwb_stop_hold_target_;
    std::vector<float> uwb_stop_hold_action_;
    float stop_joint_slew_rate_ = 1.0f;
    // ?????????????????????????
    // ???????????????????????
    bool forward_posture_enabled_ = true;
    float forward_posture_min_vx_ = 0.20f;
    float forward_posture_max_wz_ = 0.18f;
    float forward_posture_max_tilt_ = 0.10f;
    float forward_posture_blend_rate_ = 1.5f;
    float forward_posture_blend_ = 0.0f;
    std::array<float, 12> forward_posture_offsets_{
        0.0f, 0.0f, 0.0f, 0.0f,
       -0.16f,-0.18f,-0.18f,-0.16f,
        0.14f, 0.17f, 0.24f, 0.24f};
    float turn_in_place_angle_ = 1.0472f;
    bool uwb_turn_in_place_active_ = false;
    bool depth_escape_enabled_ = false;
    bool depth_escape_active_ = false;
    bool depth_escape_flipped_ = false;
    int depth_escape_evidence_ = 0;
    int depth_warning_evidence_ = 0;
    int depth_escape_clear_frames_ = 0;
    int depth_escape_pivot_frames_ = 0;
    int depth_escape_total_frames_ = 0;
    float depth_escape_sign_ = 1.0f;
    float depth_warning_strength_ = 0.0f;
    float depth_warning_min_speed_scale_ = 0.30f;
    float depth_warning_max_wz_ = 0.10f;
    float depth_escape_pivot_wz_ = 0.22f;
    float depth_escape_flip_s_ = 2.0f;
    float depth_escape_timeout_s_ = 4.5f;
    float depth_escape_release_s_ = 0.30f;
    bool policy_start_pose_gate_enabled_ = true;
    float policy_start_pose_max_error_rad_ = 0.45f;
    float policy_start_pose_max_tilt_ = 0.20f;
    float policy_start_pose_confirm_s_ = 0.30f;
    float policy_start_pose_timeout_s_ = 2.50f;
    float policy_start_pose_hard_error_rad_ = 1.00f;
    float policy_start_pose_hard_tilt_ = 0.35f;
    float uwb_stale_timeout_s_ = 0.5f;
    std::array<float, 3> cmd_slew_rate_{0.30f, 0.30f, 1.0f};
    std::string uwb_topic_ = "rt/uwbstate";
    std::string sport_topic_ = "rt/sportmodestate";
    bool uwb_diagnostic_feedback_ = true;
    float uwb_velocity_alpha_ = 0.20f;
    float uwb_goal_alpha_ = 0.35f;
    float uwb_dropout_hold_s_ = 0.0f;
    float uwb_initial_timeout_s_ = 2.0f;
    int uwb_initial_valid_samples_ = 3;
    bool uwb_control_active_ = false;

    // ---- 逐帧诊断日志（CSV），进 VisionLoco 态自动开 ----
    bool logging_enabled_ = true;
    int log_flush_every_ = 50;
    float telemetry_frame_hz_ = 25.0f;
    float depth_preview_hz_ = 1.0f;
    int depth_preview_height_ = 45;
    int depth_preview_width_ = 80;
    int telemetry_retention_sessions_ = 120;
    int telemetry_max_session_mb_ = 512;
    std::string telemetry_model_label_ = "193386";
    std::string telemetry_model_sha256_;
    int max_consecutive_errors_ = 5;
    float max_raw_action_abs_ = 20.0f;
    std::string log_dir_;
    std::string telemetry_root_;
    std::string telemetry_session_dir_;
    std::string telemetry_session_id_;
    std::ofstream diag_;
    std::ofstream events_;
    std::ofstream uwb_packets_;
    std::ofstream depth_preview_;
    std::ofstream depth_index_;
    std::string   diag_path_;
    std::chrono::steady_clock::time_point telemetry_started_at_{};
    std::chrono::steady_clock::time_point last_depth_preview_at_{};
    isaaclab::TelemetryOperation last_operation_ =
        isaaclab::TelemetryOperation::WaitDepth;
    bool have_last_operation_ = false;
    std::uint64_t telemetry_rows_ = 0;
    std::uint64_t telemetry_events_ = 0;
    std::uint64_t telemetry_depth_frames_ = 0;
    std::uint64_t last_depth_preview_sequence_ = 0;
    int telemetry_log_every_n_ = 1;

    // ---- 运行期 ----
    std::shared_ptr<unitree::BaseArticulation<LowState_t::SharedPtr>> robot_;
    std::unique_ptr<isaaclab::LocoRunner>       runner_;
    std::unique_ptr<vision_nav::DepthSource>    depth_;
    unitree::robot::ChannelSubscriberPtr<unitree_go::msg::dds_::UwbState_> uwb_sub_;
    unitree::robot::ChannelSubscriberPtr<unitree_go::msg::dds_::SportModeState_> sport_sub_;
    std::unique_ptr<unitree::robot::go2::UtrackClient> utrack_;

    struct UwbSample
    {
        std::array<float, 4> raw_goal{0.0f, 0.0f, 0.0f, 0.0f};
        std::array<float, 4> goal{0.0f, 0.0f, 0.0f, 0.0f};
        float raw_planar_distance = 0.0f;
        int error_state = 255;
        int enabled_from_app = 0;
        int channel = -1;
        bool received = false;
        std::chrono::steady_clock::time_point received_at{};
        std::uint64_t received_sequence = 0;
        bool filtered_goal_valid = false;
        std::chrono::steady_clock::time_point valid_received_at{};
        int initial_valid_streak = 0;
        float closing_speed = 0.0f;
        float base_yaw = 0.0f;
        bool base_yaw_valid = false;
        std::array<float, 2> body_velocity{0.0f, 0.0f};
        bool velocity_valid = false;
        std::chrono::steady_clock::time_point velocity_received_at{};
    };
    struct SportSample
    {
        std::array<float, 3> velocity{0.0f, 0.0f, 0.0f};
        float yaw_speed = 0.0f;
        bool received = false;
        std::chrono::steady_clock::time_point received_at{};
    };
    std::mutex sensor_mtx_;
    std::atomic<std::uint64_t> uwb_callback_sequence_{0};
    // Protected by sensor_mtx_. Callbacks that began before enter() are
    // rejected even if they acquire the mutex after the per-entry reset.
    std::uint64_t uwb_min_accepted_sequence_ = 1;
    UwbSample uwb_;
    SportSample sport_;

    std::mutex tgt_mtx_;
    std::vector<float> joint_target_;      // 12，已处理（offset+scale*raw，clip），策略序
    std::vector<float> last_published_target_; // 12, target actually copied to lowcmd
    std::vector<float> last_action_raw_;   // 12，原始 joint，回喂 proprio[33:45]
    bool have_target_ = false;
    std::atomic<std::uint64_t> target_publish_sequence_{0};
    std::atomic<std::uint64_t> policy_fault_after_publish_sequence_{0};

    std::thread policy_thread_;
    std::atomic<bool> running_{false};
    std::atomic<bool> policy_fault_{false};
    std::atomic<bool> orientation_bad_{false};
    int consecutive_errors_ = 0;
    long deadline_misses_ = 0;
    long action_clip_count_ = 0;
    long action_rate_clip_count_ = 0;
    long target_clip_count_ = 0;
    long frame_ = 0;
};

REGISTER_FSM(State_VisionLoco)
