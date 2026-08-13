# Emergency recovery training

This is an opt-in stage. It does not replace `TrackLBCLocoConfig` or retrain the
193386 nominal gait. `RecoveryLocomotionConfig` freezes the nominal height-scan
encoder and actor, then trains a two-layer LSTM residual policy and a privileged
critic.

## Fault and success contract

- A trap occurs during locomotion, not at reset.
- 80% of traps affect a front leg; 20% cover rear-leg regressions.
- Severity grows from 8-12 held control frames to 20-35 frames.
- Recovery succeeds only after the trap is released and forward speed remains
  at least `0.07 m/s` for 18 control frames with projected tilt below `0.20`.
- Falling or failing to recover within 90 frames is a failed recovery event.
- Curriculum promotion requires both clean completion and event-labelled
  recovery success. Timeout survival is not used as a recovery label.

## Selection

Set `Config.CURRENT = RecoveryLocomotionConfig` in
`agent_ppo/conf/conf.py` for the dedicated run and select algorithm
`recovery_ppo`. The environment file is
`agent_ppo/conf/train_env_conf_standard_recovery.toml`.

Preload a compatible flat locomotion checkpoint containing `encoder.*` and
`actor.*`. The first recovery run bootstraps those frozen modules; subsequent
runs can resume `model.ckpt-recovery-<id>.pkl`.

The recovery checkpoint is not directly compatible with the current 193386
ONNX deployment ABI. Export and C++ integration must be done as a separate,
versioned deployment step after clean, trapped, and hardware-in-the-loop tests.
