# Robust Track training

This project is configured for one **from-scratch Track PPO** run.  Start a new
platform training job without selecting a resume checkpoint; no PKL path is
required.  `Config.CURRENT` already points to `RobustTrackConfig`, which loads
`conf/train_env_conf_track_robust_track.toml`.

## Why Track

Track is the final task because it exposes the UWB goal and the complete
slope/stairs/maze sequence.  Standard is useful for an isolated locomotion
pretrain or benchmark, but it cannot train a single goal-conditioned policy.

## Optimization target

The reward is deliberately independent of the platform score formula.  Its
main signal is signed goal-distance progress, with one-shot completion and
low-speed arrival events.  Failure, sustained stalls, unsafe tilt, contacts,
foot slip, hard braking and hardware-hostile actions are penalized.  Static
heading/alive/turn-in-place rewards are intentionally absent because they are
easy to exploit without completing the course.

## Sim-to-real curriculum

Ground friction, mild pushes and base observation noise are enabled in the
simulator.  The workflow additionally mixes clean, mild, medium and a small
hard population of UWB noise/staleness, per-joint action gain error and at most
one control-period action delay.  The critic remains clean.  This approximates
sensor and actuator uncertainty; it does not claim to model deformable sand or
loose gravel exactly.

Watch `reward_path_progress`, `reward_reach_goal`, `reward_settled_goal`,
`reward_termination`, `reward_stuck`, and the `robustness_*` panels.  Prefer a
checkpoint that improves completion under both clean and disturbed evaluation,
not merely the largest training reward.
