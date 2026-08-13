#include "isaaclab/algorithms/goal_command_adapter_193386.h"

#include <cassert>
#include <cmath>
#include <iostream>

namespace
{
bool near(float lhs, float rhs, float tolerance = 1.0e-5f)
{
    return std::fabs(lhs - rhs) <= tolerance;
}
}

int main()
{
    isaaclab::GoalCommandAdapter193386 adapter;

    // The training contract switches from maze speed to max speed at 20 m.
    auto command = adapter.update(0.0f, 20.0f, true);
    assert(near(command[0], 0.55f));
    assert(near(command[1], 0.0f));
    assert(near(command[2], 0.0f));

    adapter.reset();
    command = adapter.update(0.0f, 3.0f, true);
    assert(near(command[0], 0.22f));

    // Arrival hold uses 0.20 m entry and 0.50 m release hysteresis.
    command = adapter.update(0.0f, 0.20f, true);
    assert(adapter.goal_hold());
    assert(near(command[0], 0.0f));
    command = adapter.update(0.0f, 0.49f, true);
    assert(adapter.goal_hold());
    command = adapter.update(0.0f, 0.50f, true);
    assert(!adapter.goal_hold());
    assert(near(command[0], 0.22f * 0.30f));

    // One update applies the checkpoint yaw EMA: 0.22 * clamp(0.8 * 0.5).
    adapter.reset();
    command = adapter.update(0.5f, 3.0f, true);
    assert(near(command[2], 0.088f));

    // An invalid sample commands zero without mutating recurrent adapter state.
    command = adapter.update(0.0f, 0.0f, false);
    assert(near(command[0], 0.0f));
    assert(near(command[2], 0.0f));
    command = adapter.update(0.5f, 3.0f, true);
    assert(near(command[2], 0.15664f));

    // At long range the public XY goal features clip independently to [-1,1].
    // The adapter must derive heading from those clipped features, as Python did.
    adapter.reset();
    command = adapter.update(0.5f, 20.0f, true);
    const float feature_bearing = std::atan2(
        std::clamp(20.0f * std::sin(0.5f) / 10.0f, -1.0f, 1.0f),
        std::clamp(20.0f * std::cos(0.5f) / 10.0f, -1.0f, 1.0f));
    const float heading_scale = std::clamp(
        1.0f - feature_bearing / 0.90f, 0.15f, 1.0f);
    assert(near(command[0], 0.55f * heading_scale));

    adapter.reset();
    command = adapter.update(0.3f, 30.0f, true);
    const float far_feature_bearing = std::atan2(
        std::clamp(30.0f * std::sin(0.3f) / 10.0f, -1.0f, 1.0f),
        std::clamp(30.0f * std::cos(0.3f) / 10.0f, -1.0f, 1.0f));
    const float far_heading_scale = std::clamp(
        1.0f - far_feature_bearing / 0.90f, 0.15f, 1.0f);
    assert(near(command[0], 0.55f * far_heading_scale));

    std::cout << "goal_command_adapter_193386: PASS\n";
    return 0;
}
