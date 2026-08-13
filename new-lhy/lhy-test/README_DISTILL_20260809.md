# lhy-test deployment profile

This profile is for the distilled Track-LBC policy exported on 2026-08-09.

- Model: `logs/loco_distill_20260809/exported/policy.onnx`
- SHA256: `1df76e80109c18396a16e93c0bba05a87ca3dbf4d47abd92c4ad15367f88ad39`
- ONNX inputs: `depth`, `proprio`, `goal`, `loco_h`, `loco_c`, `nav_h`, `nav_c`, `cmd_override`
- ONNX outputs: `cmd`, `cmd_raw`, `clearance`, `joint`, `loco_h_out`, `loco_c_out`, `nav_h_out`, `nav_c_out`

The runtime uses the same interface as the simulation export. `command_source: uwb`
is handled by `GoalCommandAdapter`, so the UWB target is converted to the bounded
velocity command and the goal feature with one sample-and-hold update.

The original `logs/loco` policy is not overwritten. The profile must be compiled
before use. This change does not start the motion controller.
