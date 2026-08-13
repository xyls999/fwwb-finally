# Track-LBC 181984 deployment

- Source checkpoint: `model.ckpt-track-lbc-loco-181984.pkl`
- ONNX contract: 8 inputs / 8 outputs, fixed batch 1, opset 17
- ONNX SHA256: `30edae86f9aa5eec333286e06d0e68186a0f1acb3c5ca5356006448538d0eae4`
- Policy directory on robot: `runtime/unitree_rl_lab_test/logs/loco_lbc_181984`
- Command source: `uwb`
- Forward command: `0.35..0.75 m/s`; distance, heading and maze slowdown disabled; model training maximum was `0.55 m/s`
- Lateral limit: `0.00 m/s` (unchanged)
- Yaw limit: `0.40 rad/s` (unchanged)
- Fixed mode: `[0.75, 0.0, 0.0]`

The command contract is stored in this model directory's
`params/deploy.yaml`; deployment code reads it from the same directory as the
ONNX model.

The exported student actor consumes the three Track goal features derived from
the deployment goal input. The C++ runner must continue sending the UWB goal
and velocity command from the same sample.
