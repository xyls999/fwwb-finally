# Automatic Telemetry

Every `VisionLoco` entry creates a session under
`logs/loco/logs/telemetry/session_<time>_pid<pid>/`. The oldest session is
removed only after the configured `retention_sessions` limit is reached. A
long run rolls into a new session at `max_session_mb`, so logging continues
without allowing one unbounded file to consume the onboard disk.

- `telemetry.csv`: readable control, model, joint, motor, UWB, depth,
  recovery, sent-target, and actual-feedback data.
- `uwb_packets.csv`: every accepted UWB callback before policy-rate sampling.
- `events.csv`: operation changes, sensor readiness, recovery, inference
  errors, and safety exits.
- `depth_preview_u8.bin` and `depth_index.csv`: indexed processed-depth
  previews, including an extra frame when the operation changes.
- `manifest.json` and `summary.json`: model identity, rates, status, row
  counts, and duration.

Stable operation labels explain what the controller is doing:

`INACTIVE`, `WAIT_DEPTH`, `WAIT_UWB`, `STAND`, `FORWARD`, `FORWARD_LEFT`,
`FORWARD_RIGHT`, `TURN_LEFT`, `TURN_RIGHT`, `GOAL_BRAKE`, `GOAL_HOLD`,
`DEPTH_ESCAPE_LEFT`, `DEPTH_ESCAPE_RIGHT`, `STAIR_BLOCKED_DETECT`,
`STAIR_RETRACT`, `STAIR_SETTLE`, `STAIR_RETRY`, `STAIR_RELEASE`, and
`FAILSAFE`.

From the deployment root:

```bash
python3 tools/inspect_telemetry.py
python3 tools/inspect_telemetry.py --list
python3 tools/inspect_telemetry.py --extract-depth -1
```

The depth preview encoding is an 8-bit normalized policy input. `0` is
invalid; `1..255` maps linearly to `(depth_m / 5.0)`. It is intended for
long-term diagnosis, not metric camera calibration.
