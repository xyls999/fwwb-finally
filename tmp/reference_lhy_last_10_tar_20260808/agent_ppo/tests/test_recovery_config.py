from agent_ppo.conf.conf import Config, LocomotionConfig, RobustLocomotionConfig


def test_robust_stage_is_opt_in_and_dimensions_are_unambiguous():
    assert Config.CURRENT is LocomotionConfig
    assert RobustLocomotionConfig.algorithm == "recovery_ppo"
    assert RobustLocomotionConfig.train_conf_alias == "locomotion"
    assert RobustLocomotionConfig.num_policy_actions == 16
    assert RobustLocomotionConfig.num_env_actions == 12
    assert RobustLocomotionConfig.recovery_input_dim == 101
    assert RobustLocomotionConfig.lstm_num_layers == 2
    assert RobustLocomotionConfig.lstm_hidden_size == 64
    assert RobustLocomotionConfig.recovery_fault_state_dim == 67


def test_robust_stage_has_conservative_curriculum_and_checkpoint_identity():
    assert RobustLocomotionConfig.initial_curriculum_stage == "R0"
    assert RobustLocomotionConfig.require_nominal_checkpoint is True
    assert RobustLocomotionConfig.ckpt_name == "model.ckpt-robust-locomotion"
    assert RobustLocomotionConfig.checkpoint_format == "robust_locomotion"
    assert RobustLocomotionConfig.checkpoint_format_version == 1
    assert 0 < RobustLocomotionConfig.residual_limit <= 0.3


def test_stage_selector_enables_robust_without_source_edits():
    previous = Config.CURRENT
    previous_explicit = Config.EXPLICIT_STAGE
    try:
        assert Config.select_stage("robust_locomotion") is RobustLocomotionConfig
        assert Config.EXPLICIT_STAGE is True
    finally:
        Config.CURRENT = previous
        Config.EXPLICIT_STAGE = previous_explicit
