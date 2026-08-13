#include "isaaclab/algorithms/loco_runner.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv)
{
    if (argc != 2) {
        std::cerr << "usage: onnx_interface_smoke <policy.onnx>\n";
        return 2;
    }

    isaaclab::LocoRunner runner(argv[1]);
    std::vector<float> depth(isaaclab::LocoRunner::DEPTH_N, 0.6f);
    std::vector<float> proprio(isaaclab::LocoRunner::PROPRIO_DIM, 0.0f);
    std::vector<float> goal{0.10f, 0.0f, 5.0f, 0.0f};
    runner.set_cmd_override(true, 0.24f, 0.0f, 0.10f);

    for (int frame = 0; frame < 3; ++frame) {
        const auto output = runner.act(depth, proprio, goal);
        if (output.joint.size() != 12 || output.cmd.size() != 3)
            throw std::runtime_error("unexpected output element count");
        if (!std::all_of(output.joint.begin(), output.joint.end(),
                         [](float value) { return std::isfinite(value); }))
            throw std::runtime_error("non-finite joint output");
        if (std::fabs(output.cmd[0] - 0.24f) > 1.0e-6f ||
            std::fabs(output.cmd[1]) > 1.0e-6f ||
            std::fabs(output.cmd[2] - 0.10f) > 1.0e-6f)
            throw std::runtime_error("velocity command echo mismatch");

        const auto minmax = std::minmax_element(
            output.joint.begin(), output.joint.end());
        std::cout << "frame=" << frame
                  << " cmd=[" << output.cmd[0] << ',' << output.cmd[1]
                  << ',' << output.cmd[2] << "] joint_range=["
                  << *minmax.first << ',' << *minmax.second << "] infer_ms="
                  << output.inference_ms << '\n';
    }

    std::cout << "ARM64 ONNX interface smoke test: PASS\n";
    return 0;
}
