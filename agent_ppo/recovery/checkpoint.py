"""Strict, self-contained robust-locomotion checkpoint helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
from torch import nn

from agent_ppo.recovery.contracts import DEFAULT_RECOVERY_CONTRACT
from agent_ppo.recovery.curriculum import RecoveryCurriculum
from agent_ppo.model.recovery_actor_critic import RecoveryActorCritic


FORMAT = "robust_locomotion"
FORMAT_VERSION = 1


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_sha256(value: str, name: str) -> None:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{name} must be a 64-character SHA-256 hex digest")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"{name} must contain hexadecimal characters") from exc


def _architecture_from_state(state_dict: dict[str, torch.Tensor]) -> dict[str, list[int]]:
    return {name: list(tensor.shape) for name, tensor in sorted(state_dict.items())}


def _state_fingerprint(
    state_dict: dict[str, torch.Tensor], *, prefixes: tuple[str, ...]
) -> str:
    digest = hashlib.sha256()
    selected = [name for name in sorted(state_dict) if name.startswith(prefixes)]
    if not selected:
        raise ValueError("state fingerprint selection is empty")
    for name in selected:
        tensor = state_dict[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(repr(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _validate_contract_model(model: nn.Module) -> None:
    if not isinstance(model, RecoveryActorCritic):
        raise TypeError("robust-loco-v1 checkpoint model must be RecoveryActorCritic")
    expected = DEFAULT_RECOVERY_CONTRACT
    dimensions = {
        "num_proprio": model.num_proprio,
        "num_geometry_latent": model.num_geometry_latent,
        "num_nominal_actions": model.num_nominal_actions,
        "num_tracking_errors": model.num_tracking_errors,
        "num_policy_actions": model.num_policy_actions,
        "lstm_hidden_size": model.lstm_hidden_size,
        "lstm_num_layers": model.lstm_num_layers,
    }
    contract_dimensions = {
        "num_proprio": expected.num_proprio,
        "num_geometry_latent": expected.num_geometry_latent,
        "num_nominal_actions": expected.num_nominal_actions,
        "num_tracking_errors": expected.num_tracking_errors,
        "num_policy_actions": expected.num_policy_actions,
        "lstm_hidden_size": expected.lstm_hidden_size,
        "lstm_num_layers": expected.lstm_layers,
    }
    if dimensions != contract_dimensions:
        raise ValueError(
            f"RecoveryActorCritic dimensions do not match robust-loco-v1: {dimensions}"
        )


def _validate_curriculum_state(state: dict[str, Any]) -> None:
    if not isinstance(state, dict):
        raise TypeError("curriculum_state must be a dictionary")
    try:
        RecoveryCurriculum().load_state_dict(state)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid curriculum_state: {exc}") from exc


def build_recovery_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    *,
    iteration: int,
    nominal_checkpoint_sha256: str,
    curriculum_state: dict[str, Any],
) -> dict[str, Any]:
    _validate_contract_model(model)
    if isinstance(iteration, bool) or not isinstance(iteration, int) or iteration < 0:
        raise ValueError("iteration must be a non-negative integer")
    _validate_sha256(nominal_checkpoint_sha256, "nominal_checkpoint_sha256")
    _validate_curriculum_state(curriculum_state)
    state_dict = model.state_dict()
    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "contract": DEFAULT_RECOVERY_CONTRACT.canonical_dict(),
        "contract_sha256": DEFAULT_RECOVERY_CONTRACT.fingerprint(),
        "nominal_checkpoint_sha256": nominal_checkpoint_sha256,
        "embedded_nominal_state_sha256": _state_fingerprint(
            state_dict, prefixes=("nominal_geometry_encoder.", "nominal_actor.")
        ),
        "architecture": _architecture_from_state(state_dict),
        "model_state_dict": state_dict,
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "iteration": iteration,
        "curriculum_state": dict(curriculum_state),
    }


def load_recovery_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    _validate_contract_model(model)
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise ValueError("recovery checkpoint must contain a dictionary")
    if checkpoint.get("format") != FORMAT:
        raise ValueError(
            f"recovery checkpoint format mismatch: expected {FORMAT!r}, "
            f"got {checkpoint.get('format')!r}"
        )
    if checkpoint.get("format_version") != FORMAT_VERSION:
        raise ValueError("recovery checkpoint format version mismatch")
    if checkpoint.get("contract_sha256") != DEFAULT_RECOVERY_CONTRACT.fingerprint():
        raise ValueError("recovery checkpoint contract fingerprint mismatch")
    if checkpoint.get("contract") != DEFAULT_RECOVERY_CONTRACT.canonical_dict():
        raise ValueError("recovery checkpoint contract payload mismatch")
    _validate_curriculum_state(checkpoint.get("curriculum_state"))
    _validate_sha256(
        checkpoint.get("nominal_checkpoint_sha256"),
        "nominal_checkpoint_sha256",
    )
    if "model_state_dict" not in checkpoint:
        raise KeyError("recovery checkpoint has no model_state_dict")
    embedded_nominal_sha256 = checkpoint.get("embedded_nominal_state_sha256")
    _validate_sha256(embedded_nominal_sha256, "embedded_nominal_state_sha256")
    actual_nominal_sha256 = _state_fingerprint(
        checkpoint["model_state_dict"],
        prefixes=("nominal_geometry_encoder.", "nominal_actor."),
    )
    if actual_nominal_sha256 != embedded_nominal_sha256:
        raise ValueError("embedded nominal state fingerprint mismatch")
    expected_architecture = _architecture_from_state(model.state_dict())
    if checkpoint.get("architecture") != expected_architecture:
        raise RuntimeError("recovery checkpoint architecture/state shapes do not match model")
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if optimizer is not None:
        optimizer_state = checkpoint.get("optimizer_state_dict")
        if optimizer_state is None:
            raise KeyError("optimizer state requested but absent from recovery checkpoint")
        optimizer.load_state_dict(optimizer_state)
    return {
        "iteration": int(checkpoint.get("iteration", 0)),
        "curriculum_state": checkpoint.get("curriculum_state", {}),
        "nominal_checkpoint_sha256": checkpoint["nominal_checkpoint_sha256"],
        "contract_sha256": checkpoint["contract_sha256"],
    }


def load_nominal_components(
    path: str | Path,
    nominal_geometry_encoder: nn.Module,
    nominal_actor: nn.Module,
    *,
    map_location: str | torch.device = "cpu",
) -> str:
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    else:
        state = checkpoint
    if not isinstance(state, dict):
        raise ValueError("nominal checkpoint must contain a state dictionary")

    encoder_state = {
        name[len("encoder.") :]: value
        for name, value in state.items()
        if name.startswith("encoder.")
    }
    actor_state = {
        name[len("actor.") :]: value
        for name, value in state.items()
        if name.startswith("actor.")
    }
    if not encoder_state or not actor_state:
        raise RuntimeError("nominal checkpoint must contain complete encoder.* and actor.* state")
    nominal_geometry_encoder.load_state_dict(encoder_state, strict=True)
    nominal_actor.load_state_dict(actor_state, strict=True)
    return sha256_file(path)
