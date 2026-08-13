# Track model optimization pipeline

The active package is now in **Stage 1**. `Config.CURRENT` is
`TrackNavConfig`; it trains the robust TrackNav teacher before any new camera
student is distilled.

## Stage 1: PPO teacher fine-tuning (active)

Upload this package as a training job with model `193386` selected. The job
uses `agent_ppo/conf/train_env_conf_track_nav.toml` and PPO. Wall contact,
stationary wall proximity, persistent pushing, blocked turns, dead-end escape,
stair clearance, stair support transfer, and stair traversal are all learned
reward terms. The deployment supervisor is not part of this training path.

Do not select a Track-LBC checkpoint as the PPO source. Startup must contain:

```text
Stage: nav, task_type: track
load model ...model.ckpt-track-nav-193386.pkl successfully (exact match)
```

Reject the run if it loads `model.ckpt-193386.pkl`, starts `LBC-Loco`, reports
a shape mismatch, or applies a partial checkpoint load.

Choose a new teacher checkpoint using clean evaluation first. Require course
completion to remain healthy while wall collision, wall stall, persistent wall
push, and stair blocked duration improve. A lower training reward by itself is
not evidence that avoidance improved.

The active teacher also trains against the measured deployment contract:
roughly 4-5 Hz UWB packets with long-tail gaps, the deployment position filter,
0.10-0.55 m/s forward commands, a 0.22 m/s maze cap, and 0.40 rad/s yaw cap.
`safe_motion_commitment` should remain nonzero only for avoidable idling in
open, upright states; it must fall near zero at a frontal wall or during a
posture recovery.

## Stage 2: camera distillation (pending)

Start the platform job as follows:

1. Select a teacher model exported from task `236600`. Do not select the old
   task `236265` / checkpoint `193386` package.
2. Keep `initialization_mode = "fresh_teacher"`. The loader verifies
   `kaiwu.json.task_id == 236600` and resolves the real checkpoint ID from
   `kaiwu.json.train_step`; `configure_app.toml`'s `193386` is only a required
   framework fallback value.
3. Confirm startup contains `Stage: track_lbc_loco`, the resolved checkpoint
   ID, and `initialization_mode=fresh_teacher: teacher loaded`.
4. Train until `lbc_pure_student_completion_rate` preserves the teacher's
   completion while action disagreement and wall risk fall. The sensor strength
   should ramp from 0 to 1 instead of corrupting the first camera batches.
5. Export the selected student with `export_track_loco_onnx.py`, run offline ONNX
   parity checks, then replace the Go2 policy while the FSM is Passive.

The existing `193386` ONNX remains the rollback model until all five steps are
complete.
