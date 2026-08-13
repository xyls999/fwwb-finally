from pathlib import Path

import yaml


root = Path(__file__).resolve().parents[1]
config = yaml.safe_load(
    (root / "deploy/robots/go2_loco/config/config.yaml").read_text(encoding="utf-8")
)
uwb = config["FSM"]["VisionLoco"]["uwb"]

assert uwb["command_contract_enabled"] is True
assert uwb["max_vx"] == 0.55
assert uwb["maze_max_vx"] == 0.22
assert uwb["max_wz"] == 0.40
assert uwb["stop_distance"] == 0.20
assert uwb["stop_exit_distance"] == 0.50
assert uwb["slow_distance"] == 1.20
assert uwb["bearing_filter_alpha"] == 1.0
assert uwb["position_filter_alpha"] == 1.0
assert "depth_escape_enabled" not in uwb
assert "depth_warning_min_speed_scale" not in uwb
assert "depth_escape_timeout_s" not in uwb

recovery = config["FSM"]["VisionLoco"]["stair_recovery"]
assert recovery["enabled"] is False
assert recovery["blocked_confirm_s"] == 0.60
assert recovery["blocked_max_progress_m"] == 0.025
assert recovery["retry_vx"] == 0.14
assert recovery["retry_thigh_gain"] == 1.03
assert recovery["retry_calf_gain"] == 1.05
assert recovery["release_s"] == 0.40
assert recovery["settle_min_support_feet"] == 3
assert recovery["thigh_retract_delta_rad"] == 0.18
assert recovery["calf_flex_delta_rad"] == 0.25

logging = config["FSM"]["VisionLoco"]["logging"]
assert logging["telemetry_frame_hz"] == 25.0
assert logging["depth_preview_hz"] == 1.0
assert logging["max_session_mb"] == 512
assert logging["retention_sessions"] == 32
assert len(logging["model_sha256"]) == 64

print("config_yaml: PASS")
