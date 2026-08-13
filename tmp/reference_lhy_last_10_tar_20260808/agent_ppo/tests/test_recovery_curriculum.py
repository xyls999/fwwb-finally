from __future__ import annotations

import pytest

from agent_ppo.recovery.curriculum import FaultStage, RecoveryCurriculum


def test_default_curriculum_has_clean_to_stress_progression() -> None:
    curriculum = RecoveryCurriculum()

    assert [stage.name for stage in curriculum.stages] == ["R0", "R1", "R2", "R3"]
    assert curriculum.stage.name == "R0"
    assert curriculum.stage.activation_probability == 0.0
    assert curriculum.stage.max_active_families == 0
    assert curriculum.stages[1].max_active_families == 1
    assert curriculum.stages[2].max_active_families >= 2
    assert curriculum.stages[3].max_active_families >= 2


def test_curriculum_advances_only_when_both_metrics_pass() -> None:
    curriculum = RecoveryCurriculum(
        min_clean_completion=0.8,
        min_recovery_success=0.6,
    )

    assert not curriculum.advance(clean_completion=0.79, recovery_success=0.99)
    assert curriculum.stage.name == "R0"
    assert not curriculum.advance(clean_completion=0.99, recovery_success=0.59)
    assert curriculum.stage.name == "R0"
    assert curriculum.advance(clean_completion=0.8, recovery_success=0.6)
    assert curriculum.stage.name == "R1"

    assert curriculum.advance(clean_completion=1.0, recovery_success=1.0)
    assert curriculum.advance(clean_completion=1.0, recovery_success=1.0)
    assert curriculum.stage.name == "R3"
    assert not curriculum.advance(clean_completion=1.0, recovery_success=1.0)


def test_curriculum_state_round_trip_and_numeric_manifest() -> None:
    source = RecoveryCurriculum()
    source.advance(clean_completion=1.0, recovery_success=1.0)
    state = source.state_dict()

    restored = RecoveryCurriculum()
    restored.load_state_dict(state)

    assert restored.stage.name == "R1"
    assert restored.state_dict() == state
    manifest = restored.severity_manifest()
    assert manifest["schema_version"] == 1
    assert manifest["current_stage"] == 1
    assert all(
        isinstance(value, (int, float))
        for stage in manifest["stages"]
        for value in stage.values()
        if not isinstance(value, str)
    )


@pytest.mark.parametrize(
    "stage",
    [
        FaultStage(name="bad_probability", activation_probability=1.1),
        FaultStage(name="bad_delay", delay_frames_range=(0, 3)),
        FaultStage(name="bad_hold", hold_frames_range=(4, 2)),
        FaultStage(name="bad_family_count", max_active_families=-1),
    ],
)
def test_stage_validation_rejects_invalid_ranges(stage: FaultStage) -> None:
    with pytest.raises(ValueError):
        stage.validate()


def test_curriculum_rejects_unknown_or_incompatible_state() -> None:
    curriculum = RecoveryCurriculum()

    with pytest.raises(ValueError, match="schema_version"):
        curriculum.load_state_dict({"schema_version": 999, "current_stage": 0})
    with pytest.raises(ValueError, match="current_stage"):
        curriculum.load_state_dict({"schema_version": 1, "current_stage": 99})

