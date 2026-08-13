from __future__ import annotations

import torch
from torch import nn

from agent_ppo.model.recovery_actor_critic import RecoveryActorCritic
from agent_ppo.recovery.controller import RecoveryPolicyController


class GeometryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(256, 32, bias=False)

    def forward(self, scan):
        return self.linear(scan)


class CommandNominalActor(nn.Module):
    def forward(self, actor_input):
        proprio = actor_input[..., :45]
        return proprio[..., 6:9].repeat_interleave(4, dim=-1)


def _controller():
    model = RecoveryActorCritic(
        GeometryEncoder(),
        CommandNominalActor(),
        num_critic_obs=316,
        init_noise_std=0.1,
    )
    return RecoveryPolicyController(
        model,
        residual_limit=0.2,
        action_bounds=(-1.0, 1.0),
        action_scale=0.25,
    )


def test_prepare_builds_101d_feature_and_previous_issued_tracking_error():
    controller = _controller()
    proprio = torch.zeros(2, 45)
    proprio[:, 6:9] = torch.tensor([0.8, -0.4, 0.2])
    proprio[:, 9:21] = 0.05
    scan = torch.randn(2, 256)
    issued = torch.full((2, 12), 0.6)

    prepared = controller.prepare(proprio, scan, previous_issued_action=issued)

    assert prepared.recovery_features.shape == (2, 101)
    torch.testing.assert_close(prepared.tracking_error, 0.25 * issued - 0.05)
    torch.testing.assert_close(
        prepared.nominal_requested,
        proprio[:, 6:9].repeat_interleave(4, dim=-1),
    )


def test_scale_logits_change_second_nominal_pass_and_final_action():
    controller = _controller()
    proprio = torch.zeros(1, 45)
    proprio[:, 6:9] = torch.tensor([[0.8, -0.4, 0.2]])
    prepared = controller.prepare(proprio, torch.zeros(1, 256))
    open_raw = torch.cat((torch.zeros(1, 13), torch.full((1, 3), 8.0)), dim=-1)
    slow_raw = torch.cat((torch.zeros(1, 13), torch.full((1, 3), -8.0)), dim=-1)

    open_execution = controller.execute(prepared, open_raw)
    slow_execution = controller.execute(prepared, slow_raw)

    assert not torch.allclose(open_execution.nominal_safe, slow_execution.nominal_safe)
    assert not torch.allclose(
        open_execution.action.env_action, slow_execution.action.env_action
    )
    torch.testing.assert_close(proprio[:, 6:9], torch.tensor([[0.8, -0.4, 0.2]]))


def test_disabled_controller_is_exact_nominal_requested_identity():
    controller = _controller()
    proprio = torch.zeros(1, 45)
    proprio[:, 6:9] = torch.tensor([[0.8, -0.4, 0.2]])
    prepared = controller.prepare(proprio, torch.zeros(1, 256))

    result = controller.execute(prepared, torch.randn(1, 16), recovery_enabled=False)

    torch.testing.assert_close(result.nominal_safe, prepared.nominal_requested)
    torch.testing.assert_close(result.action.env_action, prepared.nominal_requested)
    torch.testing.assert_close(result.action.attenuated_command, prepared.requested_command)


def test_policy_sample_is_raw16_while_execution_is_12d():
    controller = _controller()
    proprio = torch.zeros(3, 45)
    scan = torch.zeros(3, 256)
    critic = torch.zeros(3, 316)

    prediction = controller.predict(proprio, scan, critic, deterministic=False)

    assert prediction.policy_sample_u16.shape == (3, 16)
    assert prediction.policy_action12.shape == (3, 12)
    assert prediction.value.shape == (3, 1)
    assert prediction.log_prob.shape == (3, 1)
    assert prediction.pre_action_hidden_state[0].shape == (2, 3, 64)


def test_done_reset_clears_only_selected_online_state():
    controller = _controller()
    controller.predict(torch.zeros(2, 45), torch.zeros(2, 256), torch.zeros(2, 316))
    before = controller.model.get_hidden_states()

    controller.reset(torch.tensor([True, False]))
    after = controller.model.get_hidden_states()

    assert torch.count_nonzero(after[0][:, 0]) == 0
    assert torch.count_nonzero(after[1][:, 0]) == 0
    torch.testing.assert_close(after[0][:, 1], before[0][:, 1])
    torch.testing.assert_close(after[1][:, 1], before[1][:, 1])
