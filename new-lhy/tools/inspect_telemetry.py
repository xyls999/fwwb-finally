#!/usr/bin/env python3
"""Inspect, summarize, and extract new-lhy robot telemetry sessions."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


OPERATION_CN = {
    "INACTIVE": "控制器待机",
    "WAIT_DEPTH": "等待视觉深度",
    "WAIT_UWB": "等待UWB",
    "STAND": "站立等待",
    "FORWARD": "直行",
    "FORWARD_LEFT": "前进左转",
    "FORWARD_RIGHT": "前进右转",
    "TURN_LEFT": "原地左转",
    "TURN_RIGHT": "原地右转",
    "GOAL_BRAKE": "到点减速",
    "GOAL_HOLD": "到点保持",
    "DEPTH_ESCAPE_LEFT": "视觉避障左转",
    "DEPTH_ESCAPE_RIGHT": "视觉避障右转",
    "STAIR_BLOCKED_DETECT": "楼梯卡住确认",
    "STAIR_RETRACT": "卡脚收腿",
    "STAIR_SETTLE": "恢复稳定",
    "STAIR_RETRY": "楼梯低速重试",
    "STAIR_RELEASE": "恢复正常控制",
    "FAILSAFE": "安全退出",
}


def number(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        value = float(row.get(key, ""))
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def sessions(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(path for path in root.iterdir() if path.is_dir() and path.name.startswith("session_"))


def resolve_session(root: Path, requested: str | None) -> Path:
    if requested:
        direct = Path(requested)
        candidate = direct if direct.is_dir() else root / requested
        if candidate.is_dir():
            return candidate
        raise SystemExit(f"session not found: {requested}")
    found = sessions(root)
    if not found:
        raise SystemExit(f"no telemetry sessions under {root}")
    return found[-1]


def summarize(session: Path) -> None:
    manifest_path = session / "manifest.json"
    summary_path = session / "summary.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    final_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    telemetry_path = session / "telemetry.csv"
    if not telemetry_path.exists():
        raise SystemExit(f"missing {telemetry_path}")

    rows = 0
    operation_rows: Counter[str] = Counter()
    operation_time_ms: defaultdict[str, float] = defaultdict(float)
    valid_uwb = 0
    fresh_depth = 0
    feedback_valid = 0
    max_abs_cmd = [0.0, 0.0, 0.0]
    max_abs_feedback_error = [0.0, 0.0, 0.0]
    max_tracking_error = 0.0
    max_abs_tau = 0.0
    max_temperature = 0.0
    last_clip_counts = (0.0, 0.0, 0.0)
    timestamps: list[float] = []
    operations: list[str] = []

    with telemetry_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows += 1
            operation = row.get("operation", "UNKNOWN")
            operation_rows[operation] += 1
            operations.append(operation)
            timestamps.append(number(row, "t_ms"))
            valid_uwb += int(number(row, "uwb_valid") != 0)
            fresh_depth += int(number(row, "depth_fresh") != 0)
            feedback_valid += int(number(row, "feedback_valid") != 0)
            for index, key in enumerate(("vx", "vy", "wz")):
                max_abs_cmd[index] = max(max_abs_cmd[index], abs(number(row, key)))
            for index, key in enumerate(
                ("feedback_err_vx", "feedback_err_vy", "feedback_err_wz")
            ):
                max_abs_feedback_error[index] = max(
                    max_abs_feedback_error[index], abs(number(row, key))
                )
            for index in range(12):
                max_tracking_error = max(
                    max_tracking_error, abs(number(row, f"tracking_error{index}"))
                )
                max_abs_tau = max(max_abs_tau, abs(number(row, f"tau_est{index}")))
                max_temperature = max(max_temperature, number(row, f"temperature{index}"))
            last_clip_counts = (
                number(row, "raw_clip_count"),
                number(row, "raw_rate_clip_count"),
                number(row, "target_clip_count"),
            )

    deltas = [
        timestamps[index + 1] - timestamps[index]
        for index in range(len(timestamps) - 1)
        if 0.0 < timestamps[index + 1] - timestamps[index] < 1000.0
    ]
    fallback_delta = median(deltas) if deltas else 0.0
    for index, operation in enumerate(operations):
        if index + 1 < len(timestamps):
            delta = max(0.0, timestamps[index + 1] - timestamps[index])
        else:
            delta = fallback_delta
        operation_time_ms[operation] += min(delta, 1000.0)

    event_path = session / "events.csv"
    events: list[dict[str, str]] = []
    if event_path.exists():
        with event_path.open("r", encoding="utf-8", newline="") as handle:
            events = list(csv.DictReader(handle))

    pid = manifest.get("pid")
    process_running = isinstance(pid, int) and Path(f"/proc/{pid}").exists()
    status = final_summary.get("status") or ("running" if process_running else "unclean_exit")
    duration_ms = final_summary.get("duration_ms")
    if duration_ms is None and timestamps:
        duration_ms = timestamps[-1] - timestamps[0]
    if duration_ms is None and process_running and manifest.get("start_unix_ms"):
        duration_ms = max(0.0, time.time() * 1000.0 - float(manifest["start_unix_ms"]))
    print(f"会话: {session.name}")
    print(f"模型: {manifest.get('model_label', 'unknown')}  SHA256: {manifest.get('model_sha256', '')}")
    print(f"状态: {status}")
    print(f"时长: {(float(duration_ms or 0) / 1000.0):.1f}s  遥测行: {rows}  事件: {len(events)}")
    if rows:
        print(
            "有效率: "
            f"UWB {100.0 * valid_uwb / rows:.1f}%  "
            f"深度 {100.0 * fresh_depth / rows:.1f}%  "
            f"速度反馈 {100.0 * feedback_valid / rows:.1f}%"
        )
        print(
            "峰值: "
            f"cmd=({max_abs_cmd[0]:.3f},{max_abs_cmd[1]:.3f},{max_abs_cmd[2]:.3f})  "
            f"反馈误差=({max_abs_feedback_error[0]:.3f},"
            f"{max_abs_feedback_error[1]:.3f},{max_abs_feedback_error[2]:.3f})  "
            f"关节跟踪误差={max_tracking_error:.3f}rad  "
            f"扭矩={max_abs_tau:.1f}  温度={max_temperature:.0f}C"
        )
        print(
            "保护累计: "
            f"动作限幅={last_clip_counts[0]:.0f}  "
            f"动作限速={last_clip_counts[1]:.0f}  "
            f"关节目标限位={last_clip_counts[2]:.0f}"
        )
    print("操作时长:")
    for operation, duration in sorted(
        operation_time_ms.items(), key=lambda item: item[1], reverse=True
    ):
        print(
            f"  {OPERATION_CN.get(operation, operation):<12} "
            f"{duration / 1000.0:8.2f}s  ({operation_rows[operation]} samples)"
        )
    if events:
        print("最近事件:")
        for event in events[-15:]:
            print(
                f"  {number(event, 't_ms') / 1000.0:8.2f}s "
                f"{event.get('severity', ''):<5} {event.get('event', ''):<24} "
                f"{event.get('operation', '')} {event.get('detail', '')}"
            )


def extract_depth(session: Path, record_number: int, output: Path | None) -> Path:
    index_path = session / "depth_index.csv"
    binary_path = session / "depth_preview_u8.bin"
    with index_path.open("r", encoding="utf-8", newline="") as handle:
        records = list(csv.DictReader(handle))
    if not records:
        raise SystemExit("session has no depth preview records")
    record = records[record_number]
    offset = int(record["offset_bytes"])
    length = int(record["length_bytes"])
    height = int(record["height"])
    width = int(record["width"])
    with binary_path.open("rb") as handle:
        handle.seek(offset)
        payload = handle.read(length)
    if len(payload) != width * height:
        raise SystemExit("depth record length does not match index")
    destination = output or session / f"depth_{record['record']}_{record['operation']}.pgm"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        handle.write(f"P5\n{width} {height}\n255\n".encode("ascii"))
        handle.write(payload)
    print(destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("logs/loco/logs/telemetry"),
        help="telemetry root directory",
    )
    parser.add_argument("--session", help="session name or directory; defaults to latest")
    parser.add_argument("--list", action="store_true", help="list available sessions")
    parser.add_argument(
        "--extract-depth",
        type=int,
        metavar="INDEX",
        help="extract a depth record as PGM; -1 selects the latest record",
    )
    parser.add_argument("--output", type=Path, help="output PGM path")
    args = parser.parse_args()

    if args.list:
        for item in sessions(args.root):
            print(item.name)
        return
    selected = resolve_session(args.root, args.session)
    if args.extract_depth is not None:
        extract_depth(selected, args.extract_depth, args.output)
    else:
        summarize(selected)


if __name__ == "__main__":
    main()
