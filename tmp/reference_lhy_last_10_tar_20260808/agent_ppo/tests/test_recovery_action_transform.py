from __future__ import annotations

from dataclasses import replace

import math

import pytest
import torch

from agent_ppo.recovery.action_transform import (
    compose_recovery_action,
    compose_recovery_execution,
    initial_recovery_bias,
    propose_recovery,
    replace_proprio_command,
    split_raw_recovery_action,
    warm_start_recovery_bias,
)
from agent_ppo.recovery.contracts import RecoveryContract


def test_contract_dimensions_are_internally_consistent():
    contract = RecoveryContract()

    assert contract.num_proprio == 45
    assert contract.num_geometry_latent == 32
    assert contract.num_nominal_actions == 12
    assert contract.num_tracking_errors == 12
    assert contract.num_recovery_inputs == 101
    assert contract.num_policy_actions == 16
    assert contract.num_env_actions == 12
    assert contract.num_commands == 3
    assert contract.lstm_layers == 2
    assert contract.lstm_hidden_size == 64
    contract.validate()


@pytest.mark.parametrize("bad_size", [0, 12, 15, 17, 32])
def test_split_rejects_an_invalid_raw_action_width(bad_size):
    with pytest.raises(ValueError, match="16"):
        split_raw_recovery_action(torch.zeros(2, bad_size))


def test_split_preserves_leading_dimensions():
    raw = torch.arange(3 * 4 * 16, dtype=torch.float32).reshape(3, 4, 16)

    residual, gate, scale = split_raw_recovery_action(raw)

    assert residual.shape == (3, 4, 12)
    assert gate.shape == (3, 4, 1)
    assert scale.shape == (3, 4, 3)
    torch.testing.assert_close(residual, raw[..., :12])
    torch.testing.assert_close(gate, raw[..., 12:13])
    torch.testing.assert_close(scale, raw[..., 13:16])


def test_zero_residual_logits_leave_nominal_action_unchanged():
    nominal = torch.linspace(-0.8, 0.8, 12).repeat(2, 1)
    requested_cmd = torch.tensor([[0.8, -0.2, 0.4], [0.3, 0.1, -0.6]])
    raw = torch.zeros(2, 16)

    result = compose_recovery_action(nominal, requested_cmd, raw, residual_limit=0.25)

    torch.testing.assert_close(result.env_action, nominal)
    torch.testing.assert_close(result.safe_command, requested_cmd * 0.5)
    torch.testing.assert_close(result.gate, torch.full((2, 1), 0.5))
    torch.testing.assert_close(result.command_scale, torch.full((2, 3), 0.5))


def test_transform_bounds_extreme_policy_logits_and_remains_finite():
    nominal = torch.tensor([[0.95] * 6 + [-0.95] * 6])
    requested_cmd = torch.tensor([[2.0, -2.0, 1.0]])
    raw = torch.tensor([[1.0e6] * 12 + [1.0e6, -1.0e6, 1.0e6, 0.0]])

    result = compose_recovery_action(
        nominal,
        requested_cmd,
        raw,
        residual_limit=0.3,
        action_bounds=(-1.0, 1.0),
    )

    assert torch.isfinite(result.env_action).all()
    assert torch.isfinite(result.safe_command).all()
    assert torch.all(result.env_action <= 1.0)
    assert torch.all(result.env_action >= -1.0)
    assert torch.all(result.gate >= 0.0)
    assert torch.all(result.gate <= 1.0)
    assert torch.all(result.command_scale >= 0.0)
    assert torch.all(result.command_scale <= 1.0)


def test_residual_magnitude_is_bounded_before_final_action_clamp():
    nominal = torch.zeros(5, 12)
    requested_cmd = torch.randn(5, 3)
    raw = torch.randn(5, 16) * 100.0
    limit = 0.2

    result = compose_recovery_action(nominal, requested_cmd, raw, residual_limit=limit)

    assert torch.all(result.residual.abs() <= limit + 1e-7)
    torch.testing.assert_close(result.env_action, result.residual)


def test_clean_start_bias_meets_gate_and_command_scale_requirements():
    bias = warm_start_recovery_bias(max_initial_gate=0.01, min_initial_command_scale=0.99)

    assert bias.shape == (16,)
    assert torch.count_nonzero(bias[:12]) == 0
    assert torch.sigmoid(bias[12]).item() <= 0.01 + 1e-7
    assert torch.all(torch.sigmoid(bias[13:]) >= 0.99 - 1e-7)
    assert math.isfinite(bias.sum().item())
    torch.testing.assert_close(initial_recovery_bias(), warm_start_recovery_bias())


def test_all_raw_policy_channels_participate_in_autograd():
    nominal = torch.zeros(2, 12)
    requested_cmd = torch.ones(2, 3)
    raw = torch.full((2, 16), 0.2, requires_grad=True)

    result = compose_recovery_action(nominal, requested_cmd, raw, residual_limit=0.3)
    loss = result.env_action.sum() + result.safe_command.sum()
    loss.backward()

    assert raw.grad is not None
    assert torch.isfinite(raw.grad).all()
    assert torch.all(raw.grad.abs().sum(dim=0) > 0)


def test_transform_rejects_bad_shapes_and_limits():
    nominal = torch.zeros(2, 12)
    command = torch.zeros(2, 3)
    raw = torch.zeros(2, 16)

    with pytest.raises(ValueError, match="nominal"):
        compose_recovery_action(torch.zeros(2, 11), command, raw, 0.2)
    with pytest.raises(ValueError, match="command"):
        compose_recovery_action(nominal, torch.zeros(2, 2), raw, 0.2)
    with pytest.raises(ValueError, match="leading"):
        compose_recovery_action(nominal, torch.zeros(3, 3), raw, 0.2)
    with pytest.raises(ValueError, match="residual_limit"):
        compose_recovery_action(nominal, command, raw, 0.0)


def test_recovery_disabled_is_exact_legacy_identity_without_new_clamp():
    nominal = torch.tensor([[1.7, -2.1] + [0.25] * 10], dtype=torch.float32)
    requested = torch.tensor([[0.8, -0.4, 0.2]], dtype=torch.float32)
    raw = torch.randn(1, 16)

    result = compose_recovery_action(
        nominal,
        requested,
        raw,
        residual_limit=0.2,
        recovery_enabled=False,
    )

    torch.testing.assert_close(result.env_action, nominal, rtol=0, atol=0)
    torch.testing.assert_close(result.attenuated_command, requested, rtol=0, atol=0)
    assert torch.count_nonzero(result.residual) == 0
    assert torch.count_nonzero(result.gate) == 0
    assert torch.all(result.command_scale == 1)


def test_action_bounds_are_explicit_and_optional():
    nominal = torch.full((1, 12), 1.4)
    requested = torch.ones(1, 3)
    raw = torch.zeros(1, 16)

    unbounded = compose_recovery_action(nominal, requested, raw, 0.2)
    bounded = compose_recovery_action(
        nominal, requested, raw, 0.2, action_bounds=(-1.0, 1.0)
    )

    assert torch.all(unbounded.env_action == 1.4)
    assert torch.all(bounded.env_action == 1.0)


@pytest.mark.parametrize("bad_limit", [float("nan"), float("inf"), -float("inf"), True])
def test_non_finite_or_boolean_residual_limits_fail_closed(bad_limit):
    with pytest.raises((TypeError, ValueError), match="residual_limit"):
        compose_recovery_action(
            torch.zeros(1, 12), torch.zeros(1, 3), torch.zeros(1, 16), bad_limit
        )


@pytest.mark.parametrize("field", ["nominal", "command", "raw"])
def test_non_finite_policy_inputs_fail_closed(field):
    nominal = torch.zeros(1, 12)
    command = torch.zeros(1, 3)
    raw = torch.zeros(1, 16)
    {"nominal": nominal, "command": command, "raw": raw}[field][0, 0] = float("nan")

    with pytest.raises(ValueError, match="finite"):
        compose_recovery_action(nominal, command, raw, 0.2)


def test_mixed_dtype_and_integer_inputs_are_rejected():
    with pytest.raises(TypeError, match="floating"):
        compose_recovery_action(
            torch.zeros(1, 12, dtype=torch.int64),
            torch.zeros(1, 3),
            torch.zeros(1, 16),
            0.2,
        )
    with pytest.raises(TypeError, match="dtype"):
        compose_recovery_action(
            torch.zeros(1, 12, dtype=torch.float32),
            torch.zeros(1, 3, dtype=torch.float64),
            torch.zeros(1, 16, dtype=torch.float32),
            0.2,
        )
    with pytest.raises(TypeError, match="floating"):
        warm_start_recovery_bias(dtype=torch.int64)


def test_two_pass_nominal_graph_makes_scale_causally_change_execution():
    requested = torch.tensor([[0.8, -0.4, 0.2]])
    proprio = torch.zeros(1, 45)
    proprio[:, 6:9] = requested

    def frozen_nominal(obs):
        return obs[:, 6:9].repeat(1, 4)

    nominal_requested = frozen_nominal(proprio)
    raw_open = torch.cat((torch.zeros(1, 13), torch.full((1, 3), 8.0)), dim=-1)
    raw_slow = torch.cat((torch.zeros(1, 13), torch.full((1, 3), -8.0)), dim=-1)

    proposal_open = propose_recovery(requested, raw_open, residual_limit=0.2)
    proposal_slow = propose_recovery(requested, raw_slow, residual_limit=0.2)
    nominal_open = frozen_nominal(
        replace_proprio_command(proprio, proposal_open.attenuated_command)
    )
    nominal_slow = frozen_nominal(
        replace_proprio_command(proprio, proposal_slow.attenuated_command)
    )
    execution_open = compose_recovery_execution(nominal_open, proposal_open)
    execution_slow = compose_recovery_execution(nominal_slow, proposal_slow)

    torch.testing.assert_close(nominal_requested, requested.repeat(1, 4))
    assert not torch.allclose(nominal_open, nominal_slow)
    assert not torch.allclose(execution_open.env_action, execution_slow.env_action)
    torch.testing.assert_close(proprio[:, 6:9], requested)  # helper must not mutate input


def test_contract_has_stable_semantic_fingerprint_and_state_shape():
    contract = RecoveryContract()

    assert contract.contract_name == "robust_loco"
    assert contract.contract_version == 1
    assert contract.proprio_command_slice == slice(6, 9)
    assert contract.recovery_state_shape(batch_size=3) == (2, 3, 64)
    assert contract.fingerprint() == RecoveryContract().fingerprint()
    assert len(contract.fingerprint()) == 64


def test_contract_rejects_ambiguous_or_unsafe_abi_values():
    invalid = (
        replace(RecoveryContract(), num_proprio=True),
        replace(RecoveryContract(), normalized_action_scale=float("nan")),
        replace(RecoveryContract(), normalized_action_scale=0.0),
        replace(RecoveryContract(), proprio_command_start=-1),
        replace(
            RecoveryContract(),
            joint_order=("FL_hip",) * RecoveryContract().num_env_actions,
        ),
    )
    for contract in invalid:
        try:
            contract.validate()
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError(f"invalid contract was accepted: {contract}")
