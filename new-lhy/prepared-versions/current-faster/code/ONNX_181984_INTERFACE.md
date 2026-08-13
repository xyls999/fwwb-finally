# ONNX 181984 inference contract

## Active model

- Robot path: `runtime/unitree_rl_lab_test/logs/loco_lbc_181984/exported/policy.onnx`
- SHA256: `30edae86f9aa5eec333286e06d0e68186a0f1acb3c5ca5356006448538d0eae4`
- ONNX opset: 17
- Runtime: ONNX Runtime 1.19.2, ARM64
- Batch size: fixed at 1

## Inputs

1. `depth`: float32 `[1,180,320,1]`, normalized depth image.
2. `proprio`: float32 `[1,45]`.
3. `goal`: float32 `[1,4]`, `[bearing,pitch,distance,yaw]`.
4. `loco_h`: float32 `[2,1,64]`.
5. `loco_c`: float32 `[2,1,64]`.
6. `nav_h`: float32 `[2,1,64]`, compatibility pass-through.
7. `nav_c`: float32 `[2,1,64]`, compatibility pass-through.
8. `cmd_override`: float32 `[1,4]`, `[vx,vy,wz,gate]`.

`proprio` layout is `ang_vel(3) + projected_gravity(3) + command(3) +
joint_pos_rel(12) + joint_vel_rel(12) + last_raw_action(12)`. The C++ runner
writes the same UWB-derived command into `proprio[6:9]` and `cmd_override`.

The same accepted UWB snapshot supplies both `goal` and the velocity command.
This preserves the goal-command correlation used during Track-LBC training.

## Outputs

1. `cmd`: float32 `[1,3]`, command echo.
2. `cmd_raw`: float32 `[1,3]`, command echo.
3. `clearance`: float32 `[1,3]`, zero for this locomotion graph.
4. `joint`: float32 `[1,12]`, raw Actor action.
5. `loco_h_out`: float32 `[2,1,64]`.
6. `loco_c_out`: float32 `[2,1,64]`.
7. `nav_h_out`: float32 `[2,1,64]`, pass-through.
8. `nav_c_out`: float32 `[2,1,64]`, pass-through.

Physical joint targets are computed outside ONNX as
`offset + scale * joint`, followed by action-rate and joint-limit checks.
The executed safe raw action is fed back into the next frame's proprioception.

## Model command contract

- Training forward maximum: `0.55 m/s`; current-faster deployment command range: `0.35..0.75 m/s`
- Under `20 m`/maze forward maximum: `0.22 m/s`
- Fixed-mode command: `0.75 m/s`
- Lateral maximum: `0.00 m/s`
- Yaw maximum: `0.40 rad/s`

The authoritative values are stored with the model in
`params/deploy.yaml:command_contract`; the robot-wide FSM config only selects
the command source and physical sensor interfaces.

## Validation

- Python to ONNX 12-frame recurrent comparison: PASS.
- Maximum joint absolute difference: about `6.6e-7`.
- ARM64 ONNX Runtime three-frame smoke test: PASS.
- ARM64 inference time in the smoke test: about `2.9-5.0 ms` per frame.
- The controller validates all 8 input/output names, float32 types and shapes
  before entering policy control.
