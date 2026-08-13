"""Metric-gated recovery fault curriculum.

The stage values are intentionally plain numeric data so they can be logged as a
versioned experiment manifest without serialising executable configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


SCHEMA_VERSION = 1


@dataclass(frozen=True)
class FaultStage:
    """One recovery-training severity stage."""

    name: str
    activation_probability: float = 0.0
    max_active_families: int = 0
    delay_frames_range: tuple[int, int] = (0, 0)
    hold_frames_range: tuple[int, int] = (0, 0)
    action_scale_min: float = 1.0
    action_scale_max: float = 1.0
    action_bias_abs: float = 0.0
    gravity_rotation_radians: float = 0.0
    joint_bias_abs: float = 0.0
    velocity_freeze_frames: int = 0
    trap_start_frames_range: tuple[int, int] = (0, 0)
    height_dropout_probability: float = 0.0
    depth_blackout_probability: float = 0.0
    depth_duplicate_probability: float = 0.0

    def validate(self) -> None:
        if not self.name:
            raise ValueError("stage name must not be empty")
        probabilities = {
            "activation_probability": self.activation_probability,
            "height_dropout_probability": self.height_dropout_probability,
            "depth_blackout_probability": self.depth_blackout_probability,
            "depth_duplicate_probability": self.depth_duplicate_probability,
        }
        for field_name, value in probabilities.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{field_name} must be in [0, 1]")
        if self.max_active_families < 0:
            raise ValueError("max_active_families must be non-negative")
        self._validate_frame_range("delay_frames_range", self.delay_frames_range, maximum=2)
        self._validate_frame_range("hold_frames_range", self.hold_frames_range)
        self._validate_frame_range("trap_start_frames_range", self.trap_start_frames_range)
        if self.action_scale_min < 0.0 or self.action_scale_min > self.action_scale_max:
            raise ValueError("action scale range is invalid")
        for field_name in (
            "action_bias_abs",
            "gravity_rotation_radians",
            "joint_bias_abs",
        ):
            if getattr(self, field_name) < 0.0:
                raise ValueError(f"{field_name} must be non-negative")
        if self.velocity_freeze_frames < 0:
            raise ValueError("velocity_freeze_frames must be non-negative")

    @staticmethod
    def _validate_frame_range(
        name: str,
        value: tuple[int, int],
        maximum: int | None = None,
    ) -> None:
        if len(value) != 2 or value[0] < 0 or value[0] > value[1]:
            raise ValueError(f"{name} is invalid")
        if maximum is not None and value[1] > maximum:
            raise ValueError(f"{name} must not exceed {maximum}")

    def manifest_entry(self) -> dict[str, str | int | float]:
        return {
            "name": self.name,
            "activation_probability": float(self.activation_probability),
            "max_active_families": int(self.max_active_families),
            "delay_frames_min": int(self.delay_frames_range[0]),
            "delay_frames_max": int(self.delay_frames_range[1]),
            "hold_frames_min": int(self.hold_frames_range[0]),
            "hold_frames_max": int(self.hold_frames_range[1]),
            "action_scale_min": float(self.action_scale_min),
            "action_scale_max": float(self.action_scale_max),
            "action_bias_abs": float(self.action_bias_abs),
            "gravity_rotation_radians": float(self.gravity_rotation_radians),
            "joint_bias_abs": float(self.joint_bias_abs),
            "velocity_freeze_frames": int(self.velocity_freeze_frames),
            "trap_start_frames_min": int(self.trap_start_frames_range[0]),
            "trap_start_frames_max": int(self.trap_start_frames_range[1]),
            "height_dropout_probability": float(self.height_dropout_probability),
            "depth_blackout_probability": float(self.depth_blackout_probability),
            "depth_duplicate_probability": float(self.depth_duplicate_probability),
        }


def default_stages() -> tuple[FaultStage, ...]:
    return (
        FaultStage(name="R0"),
        FaultStage(
            name="R1",
            activation_probability=0.15,
            max_active_families=1,
            delay_frames_range=(0, 1),
            hold_frames_range=(8, 12),
            trap_start_frames_range=(30, 120),
            action_scale_min=0.9,
            action_scale_max=1.0,
            action_bias_abs=0.02,
            gravity_rotation_radians=0.03,
            joint_bias_abs=0.01,
            velocity_freeze_frames=1,
            height_dropout_probability=0.05,
            depth_blackout_probability=0.02,
            depth_duplicate_probability=0.05,
        ),
        FaultStage(
            name="R2",
            activation_probability=0.35,
            max_active_families=2,
            delay_frames_range=(0, 2),
            hold_frames_range=(12, 24),
            trap_start_frames_range=(25, 100),
            action_scale_min=0.75,
            action_scale_max=1.05,
            action_bias_abs=0.06,
            gravity_rotation_radians=0.08,
            joint_bias_abs=0.03,
            velocity_freeze_frames=2,
            height_dropout_probability=0.15,
            depth_blackout_probability=0.08,
            depth_duplicate_probability=0.15,
        ),
        FaultStage(
            name="R3",
            activation_probability=0.6,
            max_active_families=3,
            delay_frames_range=(1, 2),
            hold_frames_range=(20, 35),
            trap_start_frames_range=(20, 80),
            action_scale_min=0.6,
            action_scale_max=1.1,
            action_bias_abs=0.1,
            gravity_rotation_radians=0.15,
            joint_bias_abs=0.06,
            velocity_freeze_frames=4,
            height_dropout_probability=0.3,
            depth_blackout_probability=0.2,
            depth_duplicate_probability=0.3,
        ),
    )


class RecoveryCurriculum:
    """Advance fault severity only after clean and recovery metrics both pass."""

    def __init__(
        self,
        stages: Iterable[FaultStage] | None = None,
        *,
        min_clean_completion: float = 0.8,
        min_recovery_success: float = 0.6,
    ) -> None:
        self.stages = tuple(default_stages() if stages is None else stages)
        if not self.stages:
            raise ValueError("at least one curriculum stage is required")
        for stage in self.stages:
            stage.validate()
        if not 0.0 <= min_clean_completion <= 1.0:
            raise ValueError("min_clean_completion must be in [0, 1]")
        if not 0.0 <= min_recovery_success <= 1.0:
            raise ValueError("min_recovery_success must be in [0, 1]")
        self.min_clean_completion = float(min_clean_completion)
        self.min_recovery_success = float(min_recovery_success)
        self.current_index = 0

    @property
    def stage(self) -> FaultStage:
        return self.stages[self.current_index]

    def advance(self, *, clean_completion: float, recovery_success: float) -> bool:
        if not 0.0 <= clean_completion <= 1.0 or not 0.0 <= recovery_success <= 1.0:
            raise ValueError("curriculum metrics must be in [0, 1]")
        if self.current_index >= len(self.stages) - 1:
            return False
        if (
            clean_completion < self.min_clean_completion
            or recovery_success < self.min_recovery_success
        ):
            return False
        self.current_index += 1
        return True

    def state_dict(self) -> dict[str, int]:
        return {"schema_version": SCHEMA_VERSION, "current_stage": self.current_index}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version: {state.get('schema_version')!r}")
        index = state.get("current_stage")
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(self.stages):
            raise ValueError(f"invalid current_stage: {index!r}")
        self.current_index = index

    def severity_manifest(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "current_stage": self.current_index,
            "stages": [stage.manifest_entry() for stage in self.stages],
        }
