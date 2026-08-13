from __future__ import annotations

import torch

from agent_ppo.model.vision_encoder import VisionEncoder


def _encoder():
    return VisionEncoder(
        image_shape=(64, 64, 1),
        proprio_dim=45,
        cnn_output_dim=8,
        rnn_hidden_dim=16,
        rnn_num_layers=2,
        rnn_output_dim=32,
        use_lstm=True,
    )


def test_functional_forward_is_stateless_and_repeatable():
    torch.manual_seed(5)
    encoder = _encoder()
    depth = torch.randn(2, 64, 64, 1)
    proprio = torch.randn(2, 45)
    h = torch.zeros(2, 2, 16)
    c = torch.zeros(2, 2, 16)

    first = encoder.forward_with_state(depth, proprio, h, c)
    second = encoder.forward_with_state(depth, proprio, h, c)

    for actual, expected in zip(first, second):
        torch.testing.assert_close(actual, expected)
    assert encoder.get_hidden_state() is None


def test_legacy_forward_reuses_functional_result_once_per_frame():
    torch.manual_seed(6)
    encoder = _encoder()
    depth = torch.randn(2, 64, 64, 1)
    proprio = torch.randn(2, 45)
    h = torch.zeros(2, 2, 16)
    c = torch.zeros(2, 2, 16)

    expected_latent, expected_h, expected_c = encoder.forward_with_state(
        depth, proprio, h, c
    )
    encoder.set_hidden_state((h.clone(), c.clone()))
    actual_latent = encoder(depth, proprio)

    torch.testing.assert_close(actual_latent, expected_latent)
    stored_h, stored_c = encoder.get_hidden_state()
    torch.testing.assert_close(stored_h, expected_h)
    torch.testing.assert_close(stored_c, expected_c)


def test_sequence_forward_resets_done_env_and_preserves_bptt():
    torch.manual_seed(7)
    encoder = _encoder()
    depth = torch.randn(3, 2, 64, 64, 1, requires_grad=True)
    proprio = torch.randn(3, 2, 45, requires_grad=True)
    h = torch.zeros(2, 2, 16)
    c = torch.zeros(2, 2, 16)
    episode_start = torch.zeros(3, 2, dtype=torch.bool)
    episode_start[1, 0] = True

    latent, final_h, final_c = encoder.forward_sequence(
        depth, proprio, h, c, episode_start
    )
    loss = latent[-1].sum()
    loss.backward()

    assert latent.shape == (3, 2, 32)
    assert final_h.shape == (2, 2, 16)
    assert final_c.shape == (2, 2, 16)
    assert proprio.grad is not None
    # Env 1 has no reset, so a last-step loss must reach its first frame.
    assert proprio.grad[0, 1].abs().sum() > 0
    assert encoder.get_hidden_state() is None
