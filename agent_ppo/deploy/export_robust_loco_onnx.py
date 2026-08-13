"""Export and validate the policy-side `robust_loco_v1` ONNX candidate."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from agent_ppo.deploy.robust_loco_wrapper import (
    INPUT_NAMES,
    OUTPUT_NAMES,
    RobustLocoV1Wrapper,
)
from agent_ppo.recovery.contracts import DEFAULT_RECOVERY_CONTRACT


def dummy_inputs(depth_shape=(180, 320, 1), *, device="cpu"):
    height, width, channels = depth_shape
    return (
        torch.zeros(1, height, width, channels, dtype=torch.float32, device=device),
        torch.zeros(1, 45, dtype=torch.float32, device=device),
        torch.zeros(1, 4, dtype=torch.float32, device=device),
        torch.zeros(2, 1, 64, dtype=torch.float32, device=device),
        torch.zeros(2, 1, 64, dtype=torch.float32, device=device),
        torch.zeros(2, 1, 64, dtype=torch.float32, device=device),
        torch.zeros(2, 1, 64, dtype=torch.float32, device=device),
        torch.zeros(1, 4, dtype=torch.float32, device=device),
    )


def export_robust_loco_onnx(
    wrapper: RobustLocoV1Wrapper,
    output_path: str | Path,
    *,
    depth_shape=(180, 320, 1),
) -> Path:
    output_path = Path(output_path)
    if output_path.name == "policy.onnx":
        raise ValueError("robust-v1 must never overwrite the legacy policy.onnx")
    if output_path.name != "policy_robust_v1.onnx":
        raise ValueError("robust-v1 export filename must be policy_robust_v1.onnx")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = wrapper.cpu().eval()
    inputs = dummy_inputs(depth_shape)
    with torch.no_grad():
        outputs = wrapper(*inputs)
    if not all(torch.isfinite(output).all().item() for output in outputs):
        raise RuntimeError("PyTorch wrapper produced non-finite output before export")
    torch.onnx.export(
        wrapper,
        inputs,
        str(output_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=False,
        input_names=list(INPUT_NAMES),
        output_names=list(OUTPUT_NAMES),
        dynamic_axes=None,
        dynamo=False,
    )
    digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
    sidecar = {
        "contract_version": wrapper.contract_version,
        "contract": DEFAULT_RECOVERY_CONTRACT.canonical_dict(),
        "contract_sha256": DEFAULT_RECOVERY_CONTRACT.fingerprint(),
        "onnx_sha256": digest,
        "inputs": list(INPUT_NAMES),
        "outputs": list(OUTPUT_NAMES),
        "depth_shape": list(depth_shape),
        "controls": {
            "residual_limit": wrapper.residual_limit,
            "action_scale": wrapper.action_scale,
            "action_min": wrapper.action_min,
            "action_max": wrapper.action_max,
        },
    }
    output_path.with_suffix(".contract.json").write_text(
        json.dumps(sidecar, indent=2, sort_keys=True), encoding="utf-8"
    )
    return output_path


def validate_onnx_contract(path: str | Path, *, depth_shape=(180, 320, 1)):
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if tuple(item.name for item in inputs) != INPUT_NAMES:
        raise RuntimeError("ONNX input names/order do not match robust-v1 contract")
    if tuple(item.name for item in outputs) != OUTPUT_NAMES:
        raise RuntimeError("ONNX output names/order do not match robust-v1 contract")
    expected_input_shapes = [
        [1, *depth_shape],
        [1, 45],
        [1, 4],
        [2, 1, 64],
        [2, 1, 64],
        [2, 1, 64],
        [2, 1, 64],
        [1, 4],
    ]
    actual_input_shapes = [item.shape for item in inputs]
    if actual_input_shapes != expected_input_shapes:
        raise RuntimeError(
            "ONNX inputs are not fixed batch-one robust-v1 shapes: "
            f"expected={expected_input_shapes}, actual={actual_input_shapes}"
        )
    expected_output_shapes = [
        [1, 3],
        [1, 3],
        [1, 3],
        [1, 12],
        [2, 1, 64],
        [2, 1, 64],
        [2, 1, 64],
        [2, 1, 64],
    ]
    actual_output_shapes = [item.shape for item in outputs]
    if actual_output_shapes != expected_output_shapes:
        raise RuntimeError(
            "ONNX outputs are not fixed batch-one robust-v1 shapes: "
            f"expected={expected_output_shapes}, actual={actual_output_shapes}"
        )
    if any(item.type != "tensor(float)" for item in (*inputs, *outputs)):
        raise RuntimeError("robust-v1 ONNX inputs/outputs must all be float32")
    return session


def compare_pytorch_onnx(
    wrapper: RobustLocoV1Wrapper,
    session,
    inputs,
    *,
    atol: float = 1.0e-4,
) -> dict[str, float]:
    with torch.no_grad():
        torch_outputs = wrapper(*inputs)
    feed = {
        name: tensor.detach().cpu().numpy().astype(np.float32, copy=False)
        for name, tensor in zip(INPUT_NAMES, inputs)
    }
    ort_outputs = session.run(list(OUTPUT_NAMES), feed)
    errors = {}
    for name, torch_output, ort_output in zip(OUTPUT_NAMES, torch_outputs, ort_outputs):
        error = float(
            np.max(np.abs(torch_output.detach().cpu().numpy() - ort_output))
        )
        errors[name] = error
        if not np.isfinite(ort_output).all() or error > atol:
            raise RuntimeError(
                f"ONNX parity failed for {name}: max_abs={error:.6g}, atol={atol}"
            )
    return errors
