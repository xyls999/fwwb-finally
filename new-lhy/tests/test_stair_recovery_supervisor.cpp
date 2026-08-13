#include "isaaclab/algorithms/stair_recovery_supervisor.h"

#include <cassert>
#include <cmath>
#include <iostream>

using isaaclab::StairRecoveryInput;
using isaaclab::StairRecoveryPhase;
using isaaclab::StairRecoverySupervisor;

static StairRecoveryInput nominal()
{
    StairRecoveryInput input;
    input.dt = 0.02f;
    input.command_vx = 0.22f;
    input.control_valid = true;
    input.retry_allowed = true;
    input.velocity_valid = true;
    input.measured_vx = 0.18f;
    input.distance_valid = true;
    input.distance_m = 2.0f;
    input.mean_joint_speed_rad_s = 0.2f;
    input.max_joint_speed_rad_s = 0.3f;
    input.body_ang_speed_rad_s = 0.1f;
    input.tilt = 0.05f;
    input.support_count_valid = true;
    input.support_feet = 4;
    input.max_temperature_c = 45;
    return input;
}

int main()
{
    {
        // Measured on the real Go2 when VisionLoco changes from the 60/80
        // FixStand gains to kp=25: loaded calf deflection must not sit down.
        StairRecoverySupervisor loaded_startup_supervisor;
        auto loaded_startup = nominal();
        loaded_startup.max_tracking_error_rad = 0.62f;
        loaded_startup.max_torque_nm = 15.5f;
        loaded_startup.tilt = 0.15f;
        for (int i = 0; i < 150; ++i) {
            loaded_startup.distance_m -= loaded_startup.measured_vx * loaded_startup.dt;
            auto decision = loaded_startup_supervisor.update(loaded_startup);
            assert(decision.phase == StairRecoveryPhase::Normal);
            assert(!decision.request_fixstand);
        }
    }

    {
        StairRecoverySupervisor hard_tracking_supervisor;
        auto hard_tracking = nominal();
        hard_tracking.max_tracking_error_rad = 0.90f;
        bool failed = false;
        for (int i = 0; i < 20; ++i)
            failed |= hard_tracking_supervisor.update(hard_tracking).request_fixstand;
        assert(failed);
    }

    {
        StairRecoverySupervisor loaded_fault_supervisor;
        auto loaded_fault = nominal();
        for (int i = 0; i < 70; ++i) {
            loaded_fault.distance_m -= loaded_fault.measured_vx * loaded_fault.dt;
            assert(!loaded_fault_supervisor.update(loaded_fault).request_fixstand);
        }
        loaded_fault.max_tracking_error_rad = 0.45f;
        loaded_fault.max_torque_nm = 22.0f;
        bool failed = false;
        for (int i = 0; i < 20; ++i)
            failed |= loaded_fault_supervisor.update(loaded_fault).request_fixstand;
        assert(failed);
    }

    {
        StairRecoverySupervisor tilt_supervisor;
        auto tilted = nominal();
        tilted.tilt = 0.55f;
        bool failed = false;
        for (int i = 0; i < 20; ++i)
            failed |= tilt_supervisor.update(tilted).request_fixstand;
        assert(failed);
    }

    {
        StairRecoverySupervisor no_feedback_supervisor;
        auto no_feedback = nominal();
        no_feedback.velocity_valid = false;
        no_feedback.distance_valid = false;
        no_feedback.front_tracking_error_rad = 0.30f;
        for (int i = 0; i < 150; ++i) {
            auto decision = no_feedback_supervisor.update(no_feedback);
            assert(decision.phase == StairRecoveryPhase::Normal);
            assert(!decision.skip_policy);
            assert(!decision.request_fixstand);
        }
    }

    {
        StairRecoverySupervisor no_evidence_supervisor;
        auto no_evidence = nominal();
        no_evidence.distance_valid = false;
        no_evidence.measured_vx = 0.0f;
        bool intervened = false;
        for (int i = 0; i < 150; ++i) {
            auto decision = no_evidence_supervisor.update(no_evidence);
            intervened |= decision.skip_policy || decision.request_fixstand;
        }
        assert(!intervened);
    }

    {
        StairRecoverySupervisor range_only_supervisor;
        auto range_only = nominal();
        range_only.velocity_valid = false;
        range_only.front_tracking_error_rad = 0.20f;
        bool range_triggered = false;
        for (int i = 0; i < 100; ++i) {
            auto decision = range_only_supervisor.update(range_only);
            range_triggered |= decision.entered_retract;
            if (range_triggered) break;
        }
        assert(range_triggered);
    }

    StairRecoverySupervisor supervisor;

    auto input = nominal();
    for (int i = 0; i < 100; ++i) {
        input.distance_m -= input.measured_vx * input.dt;
        auto decision = supervisor.update(input);
        assert(decision.phase == StairRecoveryPhase::Normal);
        assert(!decision.skip_policy);
        assert(std::fabs(decision.command_vx - input.command_vx) < 1e-6f);
        assert(std::fabs(decision.command_wz - input.command_wz) < 1e-6f);
    }

    // Range-window progress must catch a block even if differentiated UWB
    // velocity is spuriously positive.
    input.measured_vx = 0.25f;
    input.front_tracking_error_rad = 0.20f;
    input.max_tracking_error_rad = 0.20f;
    bool saw_retract = false;
    for (int i = 0; i < 80; ++i) {
        auto decision = supervisor.update(input);
        saw_retract |= decision.entered_retract;
        if (decision.phase == StairRecoveryPhase::Retract) break;
    }
    assert(saw_retract);
    assert(supervisor.phase() == StairRecoveryPhase::Retract);

    for (int i = 0; i < 30; ++i) {
        auto decision = supervisor.update(input);
        if (decision.phase == StairRecoveryPhase::Settle) break;
    }
    assert(supervisor.phase() == StairRecoveryPhase::Settle);

    input.measured_vx = 0.0f;
    input.front_tracking_error_rad = 0.02f;
    input.max_tracking_error_rad = 0.02f;
    bool retry_seen = false;
    bool reset_seen = false;
    for (int i = 0; i < 30; ++i) {
        auto decision = supervisor.update(input);
        reset_seen |= decision.reset_recurrent_state;
        retry_seen |= decision.entered_retry;
        if (decision.phase == StairRecoveryPhase::Retry) {
            assert(std::fabs(decision.command_vx - 0.14f) < 1e-5f);
            break;
        }
    }
    assert(reset_seen);
    assert(retry_seen);

    input.measured_vx = 0.11f;
    bool recovered = false;
    for (int i = 0; i < 80; ++i) {
        input.distance_m -= input.measured_vx * input.dt;
        auto decision = supervisor.update(input);
        recovered |= decision.returned_to_normal;
        if (decision.phase == StairRecoveryPhase::Normal) break;
    }
    assert(recovered);

    {
        StairRecoverySupervisor cancelled_supervisor;
        auto cancelled = nominal();
        for (int i = 0; i < 50; ++i) {
            cancelled.distance_m -= cancelled.measured_vx * cancelled.dt;
            cancelled_supervisor.update(cancelled);
        }
        cancelled.measured_vx = 0.0f;
        cancelled.front_tracking_error_rad = 0.20f;
        cancelled.max_tracking_error_rad = 0.20f;
        for (int i = 0; i < 100; ++i) {
            auto decision = cancelled_supervisor.update(cancelled);
            if (decision.phase == StairRecoveryPhase::Retract) break;
        }
        cancelled.command_vx = 0.0f;
        cancelled.retry_allowed = false;
        cancelled.front_tracking_error_rad = 0.02f;
        cancelled.max_tracking_error_rad = 0.02f;
        bool cancelled_to_fixstand = false;
        bool cancelled_retried = false;
        for (int i = 0; i < 100; ++i) {
            auto decision = cancelled_supervisor.update(cancelled);
            cancelled_retried |= decision.phase == StairRecoveryPhase::Retry;
            cancelled_to_fixstand |= decision.request_fixstand;
            if (cancelled_to_fixstand) break;
        }
        assert(!cancelled_retried);
        assert(cancelled_to_fixstand);
    }

    supervisor.reset();
    input = nominal();
    for (int i = 0; i < 50; ++i) {
        input.distance_m -= input.measured_vx * input.dt;
        supervisor.update(input);
    }
    input.measured_vx = 0.0f;
    input.front_tracking_error_rad = 0.20f;
    input.max_tracking_error_rad = 0.20f;
    input.measured_vx = 0.25f;
    for (int i = 0; i < 100; ++i) {
        auto decision = supervisor.update(input);
        if (decision.phase == StairRecoveryPhase::Retract) break;
    }
    for (int i = 0; i < 30; ++i) {
        auto decision = supervisor.update(input);
        if (decision.phase == StairRecoveryPhase::Settle) break;
    }
    input.front_tracking_error_rad = 0.02f;
    input.max_tracking_error_rad = 0.02f;
    for (int i = 0; i < 30; ++i) {
        auto decision = supervisor.update(input);
        if (decision.phase == StairRecoveryPhase::Retry) break;
    }
    input.front_tracking_error_rad = 0.20f;
    input.max_tracking_error_rad = 0.20f;
    bool failed_closed = false;
    for (int i = 0; i < 150; ++i) {
        auto decision = supervisor.update(input);
        failed_closed |= decision.request_fixstand;
        if (failed_closed) break;
    }
    assert(failed_closed);

    std::cout << "stair_recovery_supervisor: PASS\n";
    return 0;
}
