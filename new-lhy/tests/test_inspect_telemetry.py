import csv
import importlib.util
import io
import json
import tempfile
from contextlib import redirect_stdout
from pathlib import Path


module_path = Path(__file__).resolve().parents[1] / "tools" / "inspect_telemetry.py"
spec = importlib.util.spec_from_file_location("inspect_telemetry", module_path)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(module)

with tempfile.TemporaryDirectory() as temporary:
    session = Path(temporary) / "session_test"
    session.mkdir()
    (session / "manifest.json").write_text(
        json.dumps({"model_label": "test", "model_sha256": "abc"}),
        encoding="utf-8",
    )
    with (session / "telemetry.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "t_ms", "operation", "uwb_valid", "depth_fresh", "feedback_valid",
                "vx", "vy", "wz", "feedback_err_vx", "feedback_err_vy",
                "feedback_err_wz", "tracking_error0", "tau_est0", "temperature0",
                "raw_clip_count", "raw_rate_clip_count", "target_clip_count",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "t_ms": 0, "operation": "STAND", "uwb_valid": 1,
                "depth_fresh": 1, "feedback_valid": 1, "temperature0": 40,
            }
        )
        writer.writerow(
            {
                "t_ms": 40, "operation": "FORWARD", "uwb_valid": 1,
                "depth_fresh": 1, "feedback_valid": 1, "vx": 0.2,
                "tracking_error0": 0.1, "tau_est0": 5, "temperature0": 42,
            }
        )
    (session / "events.csv").write_text(
        "t_ms,severity,event,operation,detail\n0,INFO,OPERATION_CHANGE,STAND,start\n",
        encoding="utf-8",
    )
    payload = bytes(range(16))
    (session / "depth_preview_u8.bin").write_bytes(payload)
    (session / "depth_index.csv").write_text(
        "record,operation,offset_bytes,length_bytes,height,width\n"
        "0,FORWARD,0,16,4,4\n",
        encoding="utf-8",
    )

    output = io.StringIO()
    with redirect_stdout(output):
        module.summarize(session)
    assert "直行" in output.getvalue()
    pgm = module.extract_depth(session, 0, session / "depth.pgm")
    assert pgm.read_bytes().endswith(payload)

print("inspect telemetry test passed")
