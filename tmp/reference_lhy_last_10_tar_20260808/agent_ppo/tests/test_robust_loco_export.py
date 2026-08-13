from __future__ import annotations

import json
import numpy as np
import torch
from torch import nn

from agent_ppo.deploy.robust_loco_wrapper import (
    INPUT_NAMES,
    OUTPUT_NAMES,
    RobustLocoV1Wrapper,
)
from agent_ppo.deploy.export_robust_loco_onnx import (
    compare_pytorch_onnx,
    export_robust_loco_onnx,
    validate_onnx_contract,
)
from agent_ppo.model.recovery_actor_critic import RecoveryActorCritic
from agent_ppo.model.vision_encoder import VisionEncoder


class UnusedHeightEncoder(nn.Module):
    def forward(self, scan):
        return scan[..., :32]


class CommandNominalActor(nn.Module):
    def forward(self, actor_input):
        return actor_input[..., 6:9].repeat_interleave(4, dim=-1)


def _wrapper():
    vision = VisionEncoder(
        image_shape=(64, 64, 1),
        proprio_dim=45,
        cnn_output_dim=8,
        rnn_hidden_dim=64,
        rnn_num_layers=2,
        rnn_output_dim=32,
        use_lstm=True,
    )
    recovery = RecoveryActorCritic(
        UnusedHeightEncoder(),
        CommandNominalActor(),
        num_critic_obs=383,
        init_noise_std=0.05,
    )
    return RobustLocoV1Wrapper(vision, recovery)


def _inputs():
    proprio = torch.zeros(1, 45)
    proprio[:, 33:45] = 0.1
    return (
        torch.zeros(1, 64, 64, 1),
        proprio,
        torch.zeros(1, 4),
        torch.zeros(2, 1, 64),
        torch.zeros(2, 1, 64),
        torch.zeros(2, 1, 64),
        torch.zeros(2, 1, 64),
        torch.tensor([[0.6, -0.2, 0.1, 1.0]]),
    )


def test_versioned_wrapper_has_fixed_eight_input_output_contract():
    assert len(INPUT_NAMES) == 8
    assert len(OUTPUT_NAMES) == 8
    assert INPUT_NAMES[-1] == "cmd_override"
    assert OUTPUT_NAMES[3] == "joint"
    assert RobustLocoV1Wrapper.contract_version == "robust_loco_v1"

    outputs = _wrapper()(*_inputs())
    assert len(outputs) == 8
    expected_shapes = (
        (1, 3),
        (1, 3),
        (1, 3),
        (1, 12),
        (2, 1, 64),
        (2, 1, 64),
        (2, 1, 64),
        (2, 1, 64),
    )
    assert tuple(tuple(output.shape) for output in outputs) == expected_shapes
    assert all(output.dtype == torch.float32 for output in outputs)


def test_wrapper_is_stateless_for_identical_explicit_inputs():
    torch.manual_seed(8)
    wrapper = _wrapper()
    inputs = _inputs()

    first = wrapper(*inputs)
    second = wrapper(*inputs)

    for actual, expected in zip(first, second):
        torch.testing.assert_close(actual, expected)


def test_multiframe_outputs_depend_on_explicit_recurrent_feedback():
    torch.manual_seed(9)
    wrapper = _wrapper()
    with torch.no_grad():
        wrapper.recovery_model.actor_head.weight.normal_(std=0.05)
    inputs = list(_inputs())
    first = wrapper(*inputs)
    inputs[3], inputs[4] = first[4], first[5]
    inputs[5], inputs[6] = first[6], first[7]
    second = wrapper(*inputs)

    assert not torch.allclose(first[3], second[3])
    assert not torch.allclose(first[6], second[6])
    assert torch.isfinite(second[3]).all()


def test_cmd_and_diagnostics_use_new_v1_semantics_without_override_gate_repurpose():
    wrapper = _wrapper()
    inputs = list(_inputs())
    inputs[-1][:, 3] = -123.0

    cmd, cmd_raw, clearance, joint, *_ = wrapper(*inputs)

    torch.testing.assert_close(cmd_raw, inputs[-1][:, :3])
    assert torch.all(cmd.abs() <= cmd_raw.abs() + 1e-7)
    assert torch.all((clearance >= 0.0) & (clearance <= 1.0))
    assert torch.all((joint >= -1.0) & (joint <= 1.0))


def test_fixed_batch_onnx_export_and_x86_runtime_parity(tmp_path):
    torch.manual_seed(10)
    wrapper = _wrapper()
    output = tmp_path / "policy_robust_v1.onnx"

    export_robust_loco_onnx(wrapper, output, depth_shape=(64, 64, 1))
    session = validate_onnx_contract(output, depth_shape=(64, 64, 1))
    errors = compare_pytorch_onnx(wrapper, session, _inputs())

    assert output.exists()
    sidecar = output.with_suffix(".contract.json")
    manifest = json.loads(sidecar.read_text(encoding="utf-8"))
    assert manifest["contract_version"] == "robust_loco_v1"
    assert manifest["onnx_sha256"]
    assert manifest["controls"]["action_scale"] == 0.25
    assert max(errors.values()) <= 1.0e-4


def test_export_refuses_to_overwrite_legacy_policy_name(tmp_path):
    try:
        export_robust_loco_onnx(
            _wrapper(), tmp_path / "policy.onnx", depth_shape=(64, 64, 1)
        )
    except ValueError as exc:
        assert "never overwrite" in str(exc)
    else:
        raise AssertionError("robust exporter overwrote legacy policy.onnx")


def test_wrapper_rejects_control_constants_outside_robust_v1_contract():
    try:
        RobustLocoV1Wrapper(
            _wrapper().vision_encoder,
            _wrapper().recovery_model,
            action_scale=0.5,
        )
    except ValueError as exc:
        assert "action_scale" in str(exc)
    else:
        raise AssertionError("mismatched deployment action scale was accepted")


def test_onnx_candidate_contains_finite_fail_closed_sanitization(tmp_path):
    wrapper = _wrapper()
    output = tmp_path / "policy_robust_v1.onnx"
    export_robust_loco_onnx(wrapper, output, depth_shape=(64, 64, 1))
    session = validate_onnx_contract(output, depth_shape=(64, 64, 1))
    tensors = list(_inputs())
    tensors[1][0, 9] = float("nan")
    feed = {
        name: tensor.numpy().astype(np.float32, copy=False)
        for name, tensor in zip(INPUT_NAMES, tensors)
    }

    outputs = session.run(list(OUTPUT_NAMES), feed)

    assert all(np.isfinite(output).all() for output in outputs)
