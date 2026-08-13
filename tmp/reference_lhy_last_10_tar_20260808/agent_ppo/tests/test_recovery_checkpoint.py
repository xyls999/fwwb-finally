from __future__ import annotations

import torch
from torch import nn

from agent_ppo.recovery.checkpoint import (
    build_recovery_checkpoint,
    load_nominal_components,
    load_recovery_checkpoint,
    sha256_file,
)
from agent_ppo.recovery.contracts import DEFAULT_RECOVERY_CONTRACT
from agent_ppo.model.recovery_actor_critic import RecoveryActorCritic


class TinyRecoveryModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.nominal_geometry_encoder = nn.Linear(4, 3)
        self.nominal_actor = nn.Linear(5, 2)
        self.recovery = nn.Linear(6, 7)


def _recovery_model():
    return RecoveryActorCritic(
        nn.Linear(256, 32),
        nn.Linear(77, 12),
        num_critic_obs=383,
        init_noise_std=0.1,
    )


def test_recovery_checkpoint_is_versioned_self_contained_and_strict(tmp_path):
    model = _recovery_model()
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-3
    )
    payload = build_recovery_checkpoint(
        model,
        optimizer,
        iteration=12,
        nominal_checkpoint_sha256="a" * 64,
        curriculum_state={"schema_version": 1, "current_stage": 1},
    )

    assert payload["format"] == "robust_locomotion"
    assert payload["format_version"] == 1
    assert payload["contract_sha256"] == DEFAULT_RECOVERY_CONTRACT.fingerprint()
    assert "nominal_geometry_encoder.weight" in payload["model_state_dict"]
    assert "nominal_actor.weight" in payload["model_state_dict"]
    assert "recovery_lstm.weight_ih_l0" in payload["model_state_dict"]
    assert payload["iteration"] == 12
    assert payload["curriculum_state"] == {"schema_version": 1, "current_stage": 1}

    checkpoint = tmp_path / "robust.pkl"
    torch.save(payload, checkpoint)
    restored = _recovery_model()
    metadata = load_recovery_checkpoint(checkpoint, restored)
    assert metadata["iteration"] == 12
    for expected, actual in zip(model.parameters(), restored.parameters()):
        torch.testing.assert_close(actual, expected)


def test_recovery_checkpoint_rejects_contract_or_partial_state(tmp_path):
    model = _recovery_model()
    payload = build_recovery_checkpoint(
        model,
        optimizer=None,
        iteration=0,
        nominal_checkpoint_sha256="b" * 64,
        curriculum_state={"schema_version": 1, "current_stage": 0},
    )
    payload["contract_sha256"] = "0" * 64
    bad_contract = tmp_path / "bad-contract.pkl"
    torch.save(payload, bad_contract)

    try:
        load_recovery_checkpoint(bad_contract, _recovery_model())
    except ValueError as exc:
        assert "contract" in str(exc).lower()
    else:
        raise AssertionError("contract mismatch was silently accepted")

    payload["contract_sha256"] = DEFAULT_RECOVERY_CONTRACT.fingerprint()
    payload["model_state_dict"].pop("actor_head.bias")
    partial = tmp_path / "partial.pkl"
    torch.save(payload, partial)
    try:
        load_recovery_checkpoint(partial, _recovery_model())
    except RuntimeError as exc:
        assert "state" in str(exc).lower() or "missing" in str(exc).lower()
    else:
        raise AssertionError("partial recovery checkpoint was silently accepted")


def test_recovery_checkpoint_rejects_non_contract_model():
    try:
        build_recovery_checkpoint(
            TinyRecoveryModel(),
            optimizer=None,
            iteration=0,
            nominal_checkpoint_sha256="c" * 64,
            curriculum_state={"schema_version": 1, "current_stage": 0},
        )
    except TypeError as exc:
        assert "recoveryactorcritic" in str(exc).lower()
    else:
        raise AssertionError("arbitrary module was labelled as robust-loco-v1")


def test_recovery_checkpoint_rejects_tampered_contract_payload(tmp_path):
    payload = build_recovery_checkpoint(
        _recovery_model(),
        optimizer=None,
        iteration=0,
        nominal_checkpoint_sha256="d" * 64,
        curriculum_state={"schema_version": 1, "current_stage": 0},
    )
    payload["contract"]["num_policy_actions"] = 999
    checkpoint = tmp_path / "tampered-contract.pkl"
    torch.save(payload, checkpoint)

    try:
        load_recovery_checkpoint(checkpoint, _recovery_model())
    except ValueError as exc:
        assert "contract" in str(exc).lower()
    else:
        raise AssertionError("contract payload tampering was silently accepted")


def test_recovery_checkpoint_rejects_tampered_embedded_nominal_weights(tmp_path):
    payload = build_recovery_checkpoint(
        _recovery_model(),
        optimizer=None,
        iteration=0,
        nominal_checkpoint_sha256="e" * 64,
        curriculum_state={"schema_version": 1, "current_stage": 0},
    )
    payload["model_state_dict"]["nominal_actor.weight"][0, 0] += 1.0
    checkpoint = tmp_path / "tampered-nominal.pkl"
    torch.save(payload, checkpoint)

    try:
        load_recovery_checkpoint(checkpoint, _recovery_model())
    except ValueError as exc:
        assert "nominal" in str(exc).lower()
    else:
        raise AssertionError("embedded nominal weight tampering was silently accepted")


def test_recovery_checkpoint_rejects_invalid_curriculum_state():
    try:
        build_recovery_checkpoint(
            _recovery_model(),
            optimizer=None,
            iteration=0,
            nominal_checkpoint_sha256="f" * 64,
            curriculum_state={"stage": "R2"},
        )
    except ValueError as exc:
        assert "schema_version" in str(exc) or "curriculum" in str(exc).lower()
    else:
        raise AssertionError("invalid curriculum payload was accepted")


def test_nominal_loader_requires_complete_encoder_and_actor_prefixes(tmp_path):
    encoder = nn.Linear(4, 3)
    actor = nn.Linear(5, 2)
    state = {}
    state.update({f"encoder.{key}": value for key, value in encoder.state_dict().items()})
    state.update({f"actor.{key}": value for key, value in actor.state_dict().items()})
    checkpoint = tmp_path / "nominal.pkl"
    torch.save(state, checkpoint)

    restored_encoder = nn.Linear(4, 3)
    restored_actor = nn.Linear(5, 2)
    fingerprint = load_nominal_components(checkpoint, restored_encoder, restored_actor)

    assert fingerprint == sha256_file(checkpoint)
    for expected, actual in zip(encoder.parameters(), restored_encoder.parameters()):
        torch.testing.assert_close(actual, expected)
    for expected, actual in zip(actor.parameters(), restored_actor.parameters()):
        torch.testing.assert_close(actual, expected)

    state.pop("actor.bias")
    partial = tmp_path / "nominal-partial.pkl"
    torch.save(state, partial)
    try:
        load_nominal_components(partial, restored_encoder, restored_actor)
    except RuntimeError as exc:
        assert "state" in str(exc).lower() or "missing" in str(exc).lower()
    else:
        raise AssertionError("partial nominal checkpoint was silently accepted")
