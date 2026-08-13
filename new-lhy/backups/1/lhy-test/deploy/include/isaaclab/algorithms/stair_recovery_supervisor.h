#pragma once

#include <algorithm>
#include <cmath>

namespace isaaclab
{

enum class StairRecoveryPhase
{
    Normal = 0,
    BlockedDetect = 1,
    Retract = 2,
    Settle = 3,
    Retry = 4,
    Release = 5,
    Failsafe = 6,
};

inline const char* stair_recovery_phase_name(StairRecoveryPhase phase)
{
    switch (phase) {
    case StairRecoveryPhase::Normal: return "NORMAL";
    case StairRecoveryPhase::BlockedDetect: return "BLOCKED_DETECT";
    case StairRecoveryPhase::Retract: return "RETRACT";
    case StairRecoveryPhase::Settle: return "SETTLE";
    case StairRecoveryPhase::Retry: return "RETRY";
    case StairRecoveryPhase::Release: return "RELEASE";
    case StairRecoveryPhase::Failsafe: return "FAILSAFE";
    }
    return "UNKNOWN";
}

struct StairRecoveryConfig
{
    bool enabled = true;
    float min_command_vx = 0.12f;
    float max_abs_wz = 0.25f;
    float low_speed_vx = 0.045f;
    float speed_filter_tau_s = 0.25f;
    float startup_grace_s = 0.80f;
    float blocked_confirm_s = 0.60f;
    float blocked_max_progress_m = 0.025f;
    float evidence_confirm_s = 0.18f;
    float front_tracking_error_rad = 0.16f;
    float front_force_threshold = 130.0f;
    float front_torque_threshold_nm = 20.0f;
    float retract_s = 0.40f;
    float settle_min_s = 0.22f;
    float settle_timeout_s = 0.65f;
    float settle_joint_speed_rad_s = 0.80f;
    float settle_max_joint_speed_rad_s = 1.20f;
    float settle_max_tracking_error_rad = 0.20f;
    float settle_body_ang_speed_rad_s = 0.35f;
    float settle_tilt = 0.20f;
    int settle_min_support_feet = 3;
    float retry_vx = 0.14f;
    float retry_max_abs_wz = 0.20f;
    float retry_grace_s = 0.35f;
    float retry_timeout_s = 1.80f;
    float retry_success_vx = 0.07f;
    float retry_success_confirm_s = 0.35f;
    float retry_success_distance_m = 0.08f;
    float retry_blend_s = 0.20f;
    float retry_thigh_gain = 1.03f;
    float retry_calf_gain = 1.05f;
    float release_s = 0.40f;
    float rearm_progress_s = 3.0f;
    float emergency_tracking_grace_s = 1.20f;
    float emergency_tracking_error_rad = 0.40f;
    float emergency_tracking_torque_nm = 20.0f;
    float emergency_hard_tracking_error_rad = 0.85f;
    float emergency_torque_nm = 35.0f;
    float emergency_tilt = 0.48f;
    float emergency_confirm_s = 0.12f;
    int emergency_temperature_c = 75;
};

struct StairRecoveryInput
{
    float dt = 0.02f;
    float command_vx = 0.0f;
    float command_wz = 0.0f;
    bool control_valid = false;
    bool retry_allowed = false;
    bool velocity_valid = false;
    float measured_vx = 0.0f;
    bool distance_valid = false;
    float distance_m = 0.0f;
    float front_tracking_error_rad = 0.0f;
    float max_tracking_error_rad = 0.0f;
    float front_force = 0.0f;
    float front_torque_nm = 0.0f;
    float max_torque_nm = 0.0f;
    float mean_joint_speed_rad_s = 0.0f;
    float max_joint_speed_rad_s = 0.0f;
    float body_ang_speed_rad_s = 0.0f;
    float tilt = 0.0f;
    bool support_count_valid = false;
    int support_feet = 0;
    int max_temperature_c = 0;
};

struct StairRecoveryDecision
{
    StairRecoveryPhase phase = StairRecoveryPhase::Normal;
    bool skip_policy = false;
    bool reset_recurrent_state = false;
    bool request_fixstand = false;
    bool entered_retract = false;
    bool entered_retry = false;
    bool returned_to_normal = false;
    float command_vx = 0.0f;
    float command_wz = 0.0f;
    float phase_progress = 0.0f;
    float filtered_vx = 0.0f;
    float front_tracking_error_rad = 0.0f;
    bool secondary_evidence = false;
    float policy_blend = 1.0f;
    float action_gain_blend = 0.0f;
    int retry_count = 0;
};

class StairRecoverySupervisor
{
public:
    explicit StairRecoverySupervisor(StairRecoveryConfig config = {})
    : config_(config)
    {
    }

    void configure(const StairRecoveryConfig& config)
    {
        config_ = config;
        reset();
    }

    void reset()
    {
        phase_ = StairRecoveryPhase::Normal;
        phase_elapsed_s_ = 0.0f;
        entry_elapsed_s_ = 0.0f;
        blocked_elapsed_s_ = 0.0f;
        evidence_elapsed_s_ = 0.0f;
        stable_elapsed_s_ = 0.0f;
        success_elapsed_s_ = 0.0f;
        emergency_elapsed_s_ = 0.0f;
        valid_control_elapsed_s_ = 0.0f;
        rearm_elapsed_s_ = 0.0f;
        filtered_vx_ = 0.0f;
        speed_initialized_ = false;
        retry_start_distance_m_ = 0.0f;
        retry_start_distance_valid_ = false;
        rearm_start_distance_m_ = 0.0f;
        rearm_start_distance_valid_ = false;
        progress_anchor_distance_m_ = 0.0f;
        progress_anchor_elapsed_s_ = 0.0f;
        progress_anchor_valid_ = false;
        retry_command_vx_ = 0.0f;
        retry_command_wz_ = 0.0f;
        retry_cancelled_ = false;
        retry_count_ = 0;
    }

    StairRecoveryPhase phase() const { return phase_; }
    int retry_count() const { return retry_count_; }

    StairRecoveryDecision update(const StairRecoveryInput& input)
    {
        const float dt = std::clamp(input.dt, 0.001f, 0.10f);
        entry_elapsed_s_ += dt;
        phase_elapsed_s_ += dt;

        if (input.velocity_valid && std::isfinite(input.measured_vx)) {
            const float alpha = dt / std::max(dt, config_.speed_filter_tau_s + dt);
            if (!speed_initialized_) {
                filtered_vx_ = input.measured_vx;
                speed_initialized_ = true;
            } else {
                filtered_vx_ += alpha * (input.measured_vx - filtered_vx_);
            }
        }

        StairRecoveryDecision decision;
        decision.command_vx = input.command_vx;
        decision.command_wz = input.command_wz;

        if (!config_.enabled) {
            if (phase_ != StairRecoveryPhase::Normal) reset();
            return finish(decision, input);
        }

        const bool secondary_evidence =
            input.front_tracking_error_rad >= config_.front_tracking_error_rad ||
            input.front_torque_nm >= config_.front_torque_threshold_nm ||
            (input.front_force >= config_.front_force_threshold &&
             input.front_tracking_error_rad >=
                 0.5f * config_.front_tracking_error_rad);

        // Moderate tracking error is normal when the low-gain policy first
        // takes the robot's weight. It is only hazardous when sustained under
        // meaningful torque after startup. A much larger error remains an
        // independent hard fault.
        const bool tracking_grace_complete =
            entry_elapsed_s_ >= config_.emergency_tracking_grace_s;
        const bool hard_tracking_fault =
            input.max_tracking_error_rad >=
                config_.emergency_hard_tracking_error_rad;
        const bool loaded_tracking_fault = tracking_grace_complete &&
            input.max_tracking_error_rad >= config_.emergency_tracking_error_rad &&
            input.max_torque_nm >= config_.emergency_tracking_torque_nm;
        const bool emergency = hard_tracking_fault || loaded_tracking_fault ||
            input.max_torque_nm >= config_.emergency_torque_nm ||
            input.tilt >= config_.emergency_tilt;
        emergency_elapsed_s_ = emergency ? emergency_elapsed_s_ + dt : 0.0f;
        const bool recovery_in_progress =
            phase_ == StairRecoveryPhase::Retract ||
            phase_ == StairRecoveryPhase::Settle ||
            phase_ == StairRecoveryPhase::Retry ||
            phase_ == StairRecoveryPhase::Release;
        if (input.max_temperature_c >= config_.emergency_temperature_c ||
            emergency_elapsed_s_ >= config_.emergency_confirm_s ||
            (recovery_in_progress && !input.control_valid)) {
            transition(StairRecoveryPhase::Failsafe);
        } else if (phase_ == StairRecoveryPhase::Retry && !input.retry_allowed) {
            transition(StairRecoveryPhase::Failsafe);
        } else if ((phase_ == StairRecoveryPhase::Retract ||
                    phase_ == StairRecoveryPhase::Settle) &&
                   !input.retry_allowed) {
            retry_cancelled_ = true;
        }

        switch (phase_) {
        case StairRecoveryPhase::Normal:
        case StairRecoveryPhase::BlockedDetect: {
            const bool valid_control = input.control_valid && input.retry_allowed &&
                (input.distance_valid || (input.velocity_valid && speed_initialized_)) &&
                input.command_vx > config_.min_command_vx &&
                std::fabs(input.command_wz) < config_.max_abs_wz &&
                input.tilt < config_.settle_tilt;
            valid_control_elapsed_s_ = valid_control
                ? valid_control_elapsed_s_ + dt : 0.0f;
            const bool detection_gate = valid_control &&
                valid_control_elapsed_s_ >= config_.startup_grace_s;
            const bool velocity_stalled = detection_gate &&
                                          filtered_vx_ < config_.low_speed_vx;
            bool range_stalled = false;
            if (detection_gate && input.distance_valid &&
                std::isfinite(input.distance_m)) {
                if (!progress_anchor_valid_) {
                    progress_anchor_distance_m_ = input.distance_m;
                    progress_anchor_elapsed_s_ = 0.0f;
                    progress_anchor_valid_ = true;
                }
                progress_anchor_elapsed_s_ += dt;
                if (progress_anchor_elapsed_s_ >= config_.blocked_confirm_s) {
                    const float progress = progress_anchor_distance_m_ - input.distance_m;
                    range_stalled = progress < config_.blocked_max_progress_m;
                    if (!range_stalled) {
                        progress_anchor_distance_m_ = input.distance_m;
                        progress_anchor_elapsed_s_ = 0.0f;
                    }
                }
            } else {
                progress_anchor_valid_ = false;
                progress_anchor_elapsed_s_ = 0.0f;
            }

            const bool low_progress = input.distance_valid
                ? range_stalled : velocity_stalled;
            const bool blocked_candidate = velocity_stalled || range_stalled;
            if (detection_gate && blocked_candidate) {
                evidence_elapsed_s_ = secondary_evidence
                    ? evidence_elapsed_s_ + dt
                    : std::max(0.0f, evidence_elapsed_s_ - 2.0f * dt);
            } else {
                evidence_elapsed_s_ = 0.0f;
            }
            if (low_progress) {
                blocked_elapsed_s_ = input.distance_valid
                    ? config_.blocked_confirm_s : blocked_elapsed_s_ + dt;
            } else {
                blocked_elapsed_s_ = 0.0f;
            }
            if (blocked_candidate) {
                if (phase_ == StairRecoveryPhase::Normal)
                    transition(StairRecoveryPhase::BlockedDetect, false);
            } else {
                if (phase_ == StairRecoveryPhase::BlockedDetect)
                    transition(StairRecoveryPhase::Normal, false);
            }

            if (blocked_elapsed_s_ >= config_.blocked_confirm_s &&
                evidence_elapsed_s_ >= config_.evidence_confirm_s) {
                if (retry_count_ > 0) {
                    transition(StairRecoveryPhase::Failsafe);
                } else {
                    retry_command_vx_ = std::clamp(
                        input.command_vx, config_.min_command_vx, config_.retry_vx);
                    retry_start_distance_m_ = input.distance_m;
                    retry_start_distance_valid_ = input.distance_valid;
                    retry_cancelled_ = false;
                    transition(StairRecoveryPhase::Retract);
                    decision.entered_retract = true;
                    decision.skip_policy = true;
                    decision.command_vx = 0.0f;
                    decision.command_wz = 0.0f;
                    decision.phase_progress = 0.0f;
                }
            }

            if (phase_ == StairRecoveryPhase::Normal && retry_count_ > 0) {
                const bool rearm_distance_progress = rearm_start_distance_valid_ &&
                    input.distance_valid &&
                    rearm_start_distance_m_ - input.distance_m >=
                        config_.retry_success_vx * config_.rearm_progress_s;
                if (rearm_distance_progress) {
                    retry_count_ = 0;
                    rearm_elapsed_s_ = 0.0f;
                    rearm_start_distance_valid_ = false;
                } else if (!input.distance_valid && input.velocity_valid &&
                           filtered_vx_ >= config_.retry_success_vx) {
                    rearm_elapsed_s_ += dt;
                } else {
                    rearm_elapsed_s_ = 0.0f;
                }
                if (!input.distance_valid &&
                    rearm_elapsed_s_ >= config_.rearm_progress_s) {
                    retry_count_ = 0;
                    rearm_elapsed_s_ = 0.0f;
                }
            }
            break;
        }
        case StairRecoveryPhase::Retract:
            decision.skip_policy = true;
            decision.command_vx = 0.0f;
            decision.command_wz = 0.0f;
            decision.phase_progress = std::clamp(
                phase_elapsed_s_ / std::max(0.01f, config_.retract_s), 0.0f, 1.0f);
            if (phase_elapsed_s_ >= config_.retract_s) {
                transition(StairRecoveryPhase::Settle);
            }
            break;
        case StairRecoveryPhase::Settle: {
            decision.skip_policy = true;
            decision.command_vx = 0.0f;
            decision.command_wz = 0.0f;
            const bool stable = input.mean_joint_speed_rad_s <=
                                    config_.settle_joint_speed_rad_s &&
                                input.max_joint_speed_rad_s <=
                                    config_.settle_max_joint_speed_rad_s &&
                                input.max_tracking_error_rad <=
                                    config_.settle_max_tracking_error_rad &&
                                input.body_ang_speed_rad_s <=
                                    config_.settle_body_ang_speed_rad_s &&
                                input.tilt < config_.settle_tilt &&
                                (!input.support_count_valid ||
                                 input.support_feet >= config_.settle_min_support_feet);
            stable_elapsed_s_ = stable ? stable_elapsed_s_ + dt : 0.0f;
            if (stable_elapsed_s_ >= config_.settle_min_s) {
                decision.reset_recurrent_state = true;
                if (retry_cancelled_ || !input.retry_allowed) {
                    transition(StairRecoveryPhase::Failsafe);
                } else {
                    ++retry_count_;
                    retry_start_distance_m_ = input.distance_m;
                    retry_start_distance_valid_ = input.distance_valid;
                    transition(StairRecoveryPhase::Retry);
                    decision.entered_retry = true;
                    decision.skip_policy = false;
                    decision.command_vx = retry_command_vx_;
                    decision.command_wz = std::clamp(
                        input.command_wz, -config_.retry_max_abs_wz,
                        config_.retry_max_abs_wz);
                    decision.policy_blend = 0.0f;
                    decision.action_gain_blend = 1.0f;
                }
            } else if (phase_elapsed_s_ >= config_.settle_timeout_s) {
                transition(StairRecoveryPhase::Failsafe);
            }
            break;
        }
        case StairRecoveryPhase::Retry: {
            decision.command_vx = retry_command_vx_;
            decision.command_wz = std::clamp(
                input.command_wz, -config_.retry_max_abs_wz,
                config_.retry_max_abs_wz);
            retry_command_wz_ = decision.command_wz;
            decision.phase_progress = std::clamp(
                phase_elapsed_s_ / std::max(0.01f, config_.retry_timeout_s), 0.0f, 1.0f);
            const float blend_x = std::clamp(
                phase_elapsed_s_ / std::max(0.01f, config_.retry_blend_s), 0.0f, 1.0f);
            decision.policy_blend = blend_x * blend_x * blend_x *
                (blend_x * (blend_x * 6.0f - 15.0f) + 10.0f);
            decision.action_gain_blend = 1.0f;

            const bool velocity_success = !input.distance_valid &&
                                          input.velocity_valid && speed_initialized_ &&
                                          filtered_vx_ >= config_.retry_success_vx;
            success_elapsed_s_ = velocity_success ? success_elapsed_s_ + dt : 0.0f;
            const bool distance_success = retry_start_distance_valid_ &&
                                          input.distance_valid &&
                                          retry_start_distance_m_ - input.distance_m >=
                                              config_.retry_success_distance_m;
            if (success_elapsed_s_ >= config_.retry_success_confirm_s ||
                distance_success) {
                rearm_start_distance_m_ = input.distance_m;
                rearm_start_distance_valid_ = input.distance_valid;
                transition(StairRecoveryPhase::Release);
                break;
            }

            if (phase_elapsed_s_ >= config_.retry_grace_s) {
                const bool retry_range_blocked = retry_start_distance_valid_ &&
                    input.distance_valid &&
                    phase_elapsed_s_ >= config_.blocked_confirm_s &&
                    retry_start_distance_m_ - input.distance_m <
                        config_.blocked_max_progress_m;
                const bool retry_velocity_blocked = input.velocity_valid &&
                    speed_initialized_ && filtered_vx_ < config_.low_speed_vx;
                const bool retry_blocked =
                    (retry_range_blocked || retry_velocity_blocked) && secondary_evidence;
                if (retry_blocked) {
                    blocked_elapsed_s_ = retry_range_blocked
                        ? config_.blocked_confirm_s : blocked_elapsed_s_ + dt;
                    evidence_elapsed_s_ += dt;
                } else {
                    blocked_elapsed_s_ = 0.0f;
                    evidence_elapsed_s_ = 0.0f;
                }
                if (blocked_elapsed_s_ >= config_.blocked_confirm_s ||
                    phase_elapsed_s_ >= config_.retry_timeout_s)
                    transition(StairRecoveryPhase::Failsafe);
            }
            break;
        }
        case StairRecoveryPhase::Release: {
            const float x = std::clamp(
                phase_elapsed_s_ / std::max(0.01f, config_.release_s), 0.0f, 1.0f);
            const float blend = x * x * x * (x * (x * 6.0f - 15.0f) + 10.0f);
            decision.command_vx = retry_command_vx_ +
                blend * (input.command_vx - retry_command_vx_);
            decision.command_wz = retry_command_wz_ +
                blend * (input.command_wz - retry_command_wz_);
            decision.action_gain_blend = 1.0f - blend;
            decision.phase_progress = x;
            if (phase_elapsed_s_ >= config_.release_s) {
                transition(StairRecoveryPhase::Normal);
                decision.returned_to_normal = true;
            }
            break;
        }
        case StairRecoveryPhase::Failsafe:
            decision.skip_policy = true;
            decision.command_vx = 0.0f;
            decision.command_wz = 0.0f;
            decision.request_fixstand = true;
            break;
        }

        if (phase_ == StairRecoveryPhase::Failsafe) {
            decision.skip_policy = true;
            decision.command_vx = 0.0f;
            decision.command_wz = 0.0f;
            decision.request_fixstand = true;
        }
        return finish(decision, input, secondary_evidence);
    }

private:
    void transition(StairRecoveryPhase next, bool reset_phase_clock = true)
    {
        phase_ = next;
        if (reset_phase_clock) phase_elapsed_s_ = 0.0f;
        stable_elapsed_s_ = 0.0f;
        success_elapsed_s_ = 0.0f;
        emergency_elapsed_s_ = 0.0f;
        if (next == StairRecoveryPhase::Retract ||
            next == StairRecoveryPhase::Retry ||
            next == StairRecoveryPhase::Normal) {
            blocked_elapsed_s_ = 0.0f;
            evidence_elapsed_s_ = 0.0f;
            progress_anchor_valid_ = false;
            progress_anchor_elapsed_s_ = 0.0f;
        }
    }

    StairRecoveryDecision finish(StairRecoveryDecision decision,
                                 const StairRecoveryInput& input,
                                 bool secondary_evidence = false) const
    {
        decision.phase = phase_;
        decision.filtered_vx = filtered_vx_;
        decision.front_tracking_error_rad = input.front_tracking_error_rad;
        decision.secondary_evidence = secondary_evidence;
        decision.retry_count = retry_count_;
        return decision;
    }

    StairRecoveryConfig config_;
    StairRecoveryPhase phase_ = StairRecoveryPhase::Normal;
    float phase_elapsed_s_ = 0.0f;
    float entry_elapsed_s_ = 0.0f;
    float blocked_elapsed_s_ = 0.0f;
    float evidence_elapsed_s_ = 0.0f;
    float stable_elapsed_s_ = 0.0f;
    float success_elapsed_s_ = 0.0f;
    float emergency_elapsed_s_ = 0.0f;
    float valid_control_elapsed_s_ = 0.0f;
    float rearm_elapsed_s_ = 0.0f;
    float filtered_vx_ = 0.0f;
    bool speed_initialized_ = false;
    float retry_start_distance_m_ = 0.0f;
    bool retry_start_distance_valid_ = false;
    float rearm_start_distance_m_ = 0.0f;
    bool rearm_start_distance_valid_ = false;
    float progress_anchor_distance_m_ = 0.0f;
    float progress_anchor_elapsed_s_ = 0.0f;
    bool progress_anchor_valid_ = false;
    float retry_command_vx_ = 0.0f;
    float retry_command_wz_ = 0.0f;
    bool retry_cancelled_ = false;
    int retry_count_ = 0;
};

inline float quintic_smoothstep(float value)
{
    const float x = std::clamp(value, 0.0f, 1.0f);
    return x * x * x * (x * (x * 6.0f - 15.0f) + 10.0f);
}

} // namespace isaaclab
