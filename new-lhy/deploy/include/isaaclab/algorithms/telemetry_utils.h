#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "isaaclab/algorithms/stair_recovery_supervisor.h"

namespace isaaclab
{

enum class TelemetryOperation
{
    Inactive = 0,
    WaitDepth,
    WaitUwb,
    Stand,
    Forward,
    ForwardLeft,
    ForwardRight,
    TurnLeft,
    TurnRight,
    GoalBrake,
    GoalHold,
    DepthEscapeLeft,
    DepthEscapeRight,
    StairBlockedDetect,
    StairRetract,
    StairSettle,
    StairRetry,
    StairRelease,
    Failsafe
};

inline const char* telemetry_operation_name(TelemetryOperation operation)
{
    switch (operation) {
    case TelemetryOperation::Inactive: return "INACTIVE";
    case TelemetryOperation::WaitDepth: return "WAIT_DEPTH";
    case TelemetryOperation::WaitUwb: return "WAIT_UWB";
    case TelemetryOperation::Stand: return "STAND";
    case TelemetryOperation::Forward: return "FORWARD";
    case TelemetryOperation::ForwardLeft: return "FORWARD_LEFT";
    case TelemetryOperation::ForwardRight: return "FORWARD_RIGHT";
    case TelemetryOperation::TurnLeft: return "TURN_LEFT";
    case TelemetryOperation::TurnRight: return "TURN_RIGHT";
    case TelemetryOperation::GoalBrake: return "GOAL_BRAKE";
    case TelemetryOperation::GoalHold: return "GOAL_HOLD";
    case TelemetryOperation::DepthEscapeLeft: return "DEPTH_ESCAPE_LEFT";
    case TelemetryOperation::DepthEscapeRight: return "DEPTH_ESCAPE_RIGHT";
    case TelemetryOperation::StairBlockedDetect: return "STAIR_BLOCKED_DETECT";
    case TelemetryOperation::StairRetract: return "STAIR_RETRACT";
    case TelemetryOperation::StairSettle: return "STAIR_SETTLE";
    case TelemetryOperation::StairRetry: return "STAIR_RETRY";
    case TelemetryOperation::StairRelease: return "STAIR_RELEASE";
    case TelemetryOperation::Failsafe: return "FAILSAFE";
    }
    return "UNKNOWN";
}

struct TelemetryOperationInput
{
    bool depth_fresh = true;
    bool uwb_required = false;
    bool uwb_ready = true;
    bool policy_fault = false;
    bool goal_stop_latched = false;
    bool goal_stop_settled = false;
    bool depth_escape_active = false;
    float depth_escape_sign = 1.0f;
    float command_vx = 0.0f;
    float command_wz = 0.0f;
    StairRecoveryPhase recovery_phase = StairRecoveryPhase::Normal;
};

inline TelemetryOperation classify_telemetry_operation(
    const TelemetryOperationInput& input)
{
    if (input.policy_fault || input.recovery_phase == StairRecoveryPhase::Failsafe)
        return TelemetryOperation::Failsafe;
    if (!input.depth_fresh) return TelemetryOperation::WaitDepth;
    if (input.uwb_required && !input.uwb_ready) return TelemetryOperation::WaitUwb;

    switch (input.recovery_phase) {
    case StairRecoveryPhase::BlockedDetect:
        return TelemetryOperation::StairBlockedDetect;
    case StairRecoveryPhase::Retract:
        return TelemetryOperation::StairRetract;
    case StairRecoveryPhase::Settle:
        return TelemetryOperation::StairSettle;
    case StairRecoveryPhase::Retry:
        return TelemetryOperation::StairRetry;
    case StairRecoveryPhase::Release:
        return TelemetryOperation::StairRelease;
    case StairRecoveryPhase::Failsafe:
        return TelemetryOperation::Failsafe;
    case StairRecoveryPhase::Normal:
        break;
    }

    if (input.depth_escape_active)
        return input.depth_escape_sign >= 0.0f
            ? TelemetryOperation::DepthEscapeLeft
            : TelemetryOperation::DepthEscapeRight;
    if (input.goal_stop_latched)
        return input.goal_stop_settled
            ? TelemetryOperation::GoalHold
            : TelemetryOperation::GoalBrake;

    constexpr float kMovingVx = 0.04f;
    constexpr float kTurningWz = 0.08f;
    if (std::fabs(input.command_vx) < kMovingVx) {
        if (input.command_wz > kTurningWz) return TelemetryOperation::TurnLeft;
        if (input.command_wz < -kTurningWz) return TelemetryOperation::TurnRight;
        return TelemetryOperation::Stand;
    }
    if (input.command_wz > kTurningWz) return TelemetryOperation::ForwardLeft;
    if (input.command_wz < -kTurningWz) return TelemetryOperation::ForwardRight;
    return TelemetryOperation::Forward;
}

inline std::vector<std::uint8_t> downsample_depth_u8(
    const std::vector<float>& depth,
    int source_height,
    int source_width,
    int output_height,
    int output_width)
{
    if (source_height <= 0 || source_width <= 0 || output_height <= 0 ||
        output_width <= 0 ||
        depth.size() != static_cast<std::size_t>(source_height * source_width))
        return {};

    std::vector<std::uint8_t> output(
        static_cast<std::size_t>(output_height * output_width), 0);
    for (int oy = 0; oy < output_height; ++oy) {
        const int y0 = oy * source_height / output_height;
        const int y1 = std::max(y0 + 1, (oy + 1) * source_height / output_height);
        for (int ox = 0; ox < output_width; ++ox) {
            const int x0 = ox * source_width / output_width;
            const int x1 = std::max(x0 + 1, (ox + 1) * source_width / output_width);
            double sum = 0.0;
            int valid = 0;
            for (int y = y0; y < std::min(y1, source_height); ++y) {
                for (int x = x0; x < std::min(x1, source_width); ++x) {
                    const float value = depth[static_cast<std::size_t>(y * source_width + x)];
                    if (std::isfinite(value) && value > 0.0f) {
                        sum += std::clamp(value, 0.0f, 1.0f);
                        ++valid;
                    }
                }
            }
            if (valid > 0) {
                const float mean = static_cast<float>(sum / valid);
                output[static_cast<std::size_t>(oy * output_width + ox)] =
                    static_cast<std::uint8_t>(std::lround(mean * 255.0f));
            }
        }
    }
    return output;
}

} // namespace isaaclab
