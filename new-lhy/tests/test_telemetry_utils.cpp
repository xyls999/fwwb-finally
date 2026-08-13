#include "isaaclab/algorithms/telemetry_utils.h"

#include <cassert>
#include <iostream>
#include <vector>

int main()
{
    using namespace isaaclab;

    TelemetryOperationInput input;
    input.depth_fresh = false;
    assert(classify_telemetry_operation(input) == TelemetryOperation::WaitDepth);

    input.depth_fresh = true;
    input.uwb_required = true;
    input.uwb_ready = false;
    assert(classify_telemetry_operation(input) == TelemetryOperation::WaitUwb);

    input.uwb_ready = true;
    input.command_vx = 0.2f;
    input.command_wz = 0.1f;
    assert(classify_telemetry_operation(input) == TelemetryOperation::ForwardLeft);

    input.recovery_phase = StairRecoveryPhase::Retract;
    assert(classify_telemetry_operation(input) == TelemetryOperation::StairRetract);

    std::vector<float> depth{
        0.0f, 0.2f, 0.4f, 0.6f,
        0.2f, 0.4f, 0.6f, 0.8f,
        0.4f, 0.6f, 0.8f, 1.0f,
        0.6f, 0.8f, 1.0f, 1.0f};
    const auto preview = downsample_depth_u8(depth, 4, 4, 2, 2);
    assert(preview.size() == 4);
    assert(preview[0] > 0);
    assert(preview[3] > preview[0]);

    std::cout << "telemetry utils test passed\n";
    return 0;
}
