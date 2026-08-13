from __future__ import annotations

import torch

from agent_ppo.feature.definition import RolloutStorage


def _make_storage(num_steps=4, num_envs=3, action_dim=16):
    return RolloutStorage(
        num_envs=num_envs,
        num_transitions_per_env=num_steps,
        obs_shape=(5,),
        privileged_obs_shape=(7,),
        actions_shape=(action_dim,),
        device="cpu",
    )


def _fill_storage(storage, done_at=None):
    done_at = done_at or set()
    for step in range(storage.num_transitions_per_env):
        transition = RolloutStorage.Transition()
        transition.observations = torch.full((storage.num_envs, 5), float(step))
        transition.critic_observations = torch.full((storage.num_envs, 7), float(step + 10))
        transition.actions = torch.stack(
            [torch.full((16,), float(step * 100 + env)) for env in range(storage.num_envs)]
        )
        transition.rewards = torch.arange(storage.num_envs, dtype=torch.float32) + step
        transition.dones = torch.tensor(
            [1 if (step, env) in done_at else 0 for env in range(storage.num_envs)],
            dtype=torch.uint8,
        )
        transition.values = torch.full((storage.num_envs, 1), float(step))
        transition.actions_log_prob = torch.full((storage.num_envs,), -float(step))
        transition.action_mean = transition.actions + 0.5
        transition.action_sigma = torch.ones_like(transition.actions)
        h = torch.full((2, storage.num_envs, 64), float(step))
        c = torch.full((2, storage.num_envs, 64), float(-step))
        transition.actor_hidden_state = (h, c)
        storage.add_transitions(transition)


def test_get_statistics_does_not_mutate_done_storage():
    storage = _make_storage()
    _fill_storage(storage, done_at={(1, 0), (2, 2)})
    before = storage.dones.clone()

    storage.get_statistics()

    torch.testing.assert_close(storage.dones, before)


def test_recurrent_generator_partitions_only_environment_dimension():
    storage = _make_storage(num_steps=4, num_envs=5)
    _fill_storage(storage, done_at={(1, 1), (2, 4)})

    batches = list(storage.recurrent_mini_batch_generator(num_mini_batches=2, num_epochs=1))

    assert len(batches) == 2
    assert sum(batch["observations"].shape[1] for batch in batches) == 5
    assert all(batch["observations"].shape[0] == 4 for batch in batches)
    assert all(batch["actions"].shape[-1] == 16 for batch in batches)
    assert all(batch["initial_hidden_state"][0].shape[0] == 2 for batch in batches)
    assert all(batch["initial_hidden_state"][0].shape[-1] == 64 for batch in batches)


def test_recurrent_generator_covers_every_transition_once_per_epoch():
    storage = _make_storage(num_steps=3, num_envs=5)
    _fill_storage(storage)

    batches = list(storage.recurrent_mini_batch_generator(num_mini_batches=3, num_epochs=2))

    assert len(batches) == 6
    for epoch in range(2):
        epoch_batches = batches[epoch * 3 : (epoch + 1) * 3]
        observed_ids = torch.cat([batch["actions"][..., 0].reshape(-1) for batch in epoch_batches])
        expected_ids = storage.actions[..., 0].reshape(-1)
        assert sorted(observed_ids.tolist()) == sorted(expected_ids.tolist())


def test_episode_start_is_shifted_done_and_terminal_loss_is_retained():
    storage = _make_storage(num_steps=4, num_envs=2)
    _fill_storage(storage, done_at={(1, 0), (3, 1)})

    batch = next(storage.recurrent_mini_batch_generator(num_mini_batches=1, num_epochs=1))
    env_ids = batch["environment_ids"].tolist()
    for local_env, original_env in enumerate(env_ids):
        starts = batch["episode_start"][:, local_env, 0]
        assert starts[0].item() is False
        assert starts[2].item() == (original_env == 0)
        # done on the final transition must not manufacture an out-of-rollout start
        assert starts[3].item() is False
        assert batch["actions"].shape[0] == 4


def test_initial_hidden_state_is_pre_action_state_from_rollout_start():
    storage = _make_storage(num_steps=3, num_envs=4)
    _fill_storage(storage)

    for batch in storage.recurrent_mini_batch_generator(num_mini_batches=2, num_epochs=1):
        h0, c0 = batch["initial_hidden_state"]
        assert torch.count_nonzero(h0) == 0
        assert torch.count_nonzero(c0) == 0


def test_recurrent_generator_requires_a_complete_rollout():
    storage = _make_storage(num_steps=2, num_envs=2)

    try:
        next(storage.recurrent_mini_batch_generator(num_mini_batches=1, num_epochs=1))
    except RuntimeError as exc:
        assert "complete rollout" in str(exc)
    else:
        raise AssertionError("incomplete rollout should not be replayed")
