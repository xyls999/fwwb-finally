"""Validate and resolve checkpoints from a selected Kaiwu model package."""

from __future__ import annotations

import json
from pathlib import Path


def resolve_teacher_checkpoint_id(
    checkpoint_dir, configured_id, expected_task_id
) -> str:
    """Return the selected package's checkpoint ID after validating its task."""
    configured_id = str(configured_id)
    expected_task_id = str(expected_task_id or "").strip()
    if not expected_task_id:
        return configured_id

    metadata_path = Path(checkpoint_dir) / "kaiwu.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            "Fresh Track-LBC distillation requires kaiwu.json in the selected "
            f"teacher model package: {metadata_path}. Select a model exported "
            f"from task {expected_task_id}."
        )

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid teacher model metadata {metadata_path}: {exc}") from exc
    if not isinstance(metadata, dict):
        raise ValueError(f"Teacher model metadata must be an object: {metadata_path}")

    actual_task_id = str(metadata.get("task_id", "")).strip()
    if actual_task_id != expected_task_id:
        raise ValueError(
            "Wrong teacher model package selected for Track-LBC distillation: "
            f"expected task_id={expected_task_id}, got task_id="
            f"{actual_task_id or '<missing>'} from {metadata_path}."
        )

    checkpoint_id = str(metadata.get("train_step", "")).strip()
    if not checkpoint_id:
        raise ValueError(
            f"Teacher model metadata has no train_step: {metadata_path}. "
            "Re-export the selected teacher checkpoint."
        )
    return checkpoint_id
