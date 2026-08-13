import unittest

import torch

from agent_ppo.model.vision_encoder import VisionEncoder


class VisionSequenceTests(unittest.TestCase):
    def test_sequence_matches_stepwise_and_batch_change_rebuilds_hidden(self):
        torch.manual_seed(7)
        encoder = VisionEncoder(
            image_shape=(64, 64, 1),
            proprio_dim=4,
            cnn_output_dim=4,
            rnn_hidden_dim=5,
            rnn_num_layers=1,
            rnn_output_dim=3,
        ).eval()
        depth = torch.rand(2, 3, 64, 64, 1)
        proprio = torch.rand(2, 3, 4)
        dones = torch.zeros(2, 3, dtype=torch.bool)
        dones[0, 1] = True

        encoder.reset_hidden_state(2, "cpu")
        step_outputs = []
        for step in range(3):
            masks = None if step == 0 else ~dones[:, step - 1]
            step_outputs.append(encoder(depth[:, step], proprio[:, step], masks))
        step_outputs = torch.stack(step_outputs, dim=1)
        step_hidden = tuple(state.clone() for state in encoder.get_hidden_state())

        encoder.reset_hidden_state()
        sequence_outputs, sequence_hidden = encoder.forward_sequence(
            depth, proprio, dones
        )
        self.assertTrue(torch.allclose(step_outputs, sequence_outputs, atol=1.0e-6))
        for step_state, sequence_state in zip(step_hidden, sequence_hidden):
            self.assertTrue(torch.allclose(step_state, sequence_state, atol=1.0e-6))
        self.assertIsNone(encoder.get_hidden_state())

        encoder(depth[:, 0], proprio[:, 0])
        encoder(depth[:1, 1], proprio[:1, 1])
        self.assertEqual(encoder.get_hidden_state()[0].shape[1], 1)


if __name__ == "__main__":
    unittest.main()
