"""P0 Hardware Diagnostics & 115200-Baud Serial Bandwidth Benchmark for SignBridge AI."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np

from ml.firmware_adapter import (
    FirmwareConfig,
    ProtocolMode,
    VALID_PROTOCOL_MODES,
    format_firmware_v1_jsonl,
    parse_firmware_line,
    protocol_mode_to_scale,
)
from ml.preprocess import CalibrationProfile, RollingSensorBuffer
from ml.protocol import (
    ALL_CHANNELS,
    BAUD_RATE,
    FLEX_CHANNELS,
    TARGET_SAMPLE_RATE_HZ,
    format_sensor_jsonl,
)
from ml.serial_io import iter_serial_lines
from ml.simulator import VirtualGloveSimulator, replay_jsonl_lines


def benchmark_jsonl_bandwidth(
    *,
    sample_rate_hz: float = float(TARGET_SAMPLE_RATE_HZ),
    baud_rate: int = BAUD_RATE,
    decimals: int = 3,
    protocol_mode: ProtocolMode = "firmware_0_1",
) -> dict[str, Any]:
    """Benchmark theoretical 8N1 UART load for typical and worst-case JSONL packets."""
    if protocol_mode == "firmware_v1_raw":
        typical_line = format_firmware_v1_jsonl(
            1234567,
            12345,
            [1200, 1350, 1400, 1500, 1600],
            [120, -50, 16300, 10, -20, 5],
        )
        worst_line = format_firmware_v1_jsonl(
            4294967295,
            4294967295,
            [4095, 4095, 4095, 4095, 4095],
            [-32768, -32768, -32768, -32768, -32768, -32768],
        )
    elif protocol_mode == "raw_adc":
        typical_line = format_sensor_jsonl(
            1234567,
            [1200, 1350, 1400, 1500, 1600, -1.234, 0.512, 9.812, -0.312, 1.204, -0.031],
            flex_decimals=0,
            imu_decimals=decimals,
        )
        worst_line = format_sensor_jsonl(
            4294967295,
            [4095, 4095, 4095, 4095, 4095, -19.613, -19.613, -19.613, -4.363, -4.363, -4.363],
            flex_decimals=0,
            imu_decimals=decimals,
        )
    else:
        typical_line = format_sensor_jsonl(
            1234567,
            [-0.123, 0.254, 0.321, 0.402, 0.984, -1.234, 0.512, 9.812, -0.312, 1.204, -0.031],
            flex_decimals=decimals,
            imu_decimals=decimals,
        )
        worst_line = format_sensor_jsonl(
            4294967295,
            [-0.250, 1.000, 1.000, 1.000, 1.000, -19.613, -19.613, -19.613, -4.363, -4.363, -4.363],
            flex_decimals=decimals,
            imu_decimals=decimals,
        )

    # Account for \r\n if Arduino Serial.println is used (+1 byte over \n)
    bytes_per_packet = len(typical_line.encode("utf-8")) + 1
    worst_bytes = len(worst_line.encode("utf-8")) + 1
    max_bytes_per_sec = baud_rate / 10.0  # 8N1 framing = 10 bits per byte
    bytes_per_sec = bytes_per_packet * sample_rate_hz
    worst_bytes_per_sec = worst_bytes * sample_rate_hz
    utilization_pct = 100.0 * bytes_per_sec / max_bytes_per_sec
    worst_utilization_pct = 100.0 * worst_bytes_per_sec / max_bytes_per_sec
    return {
        "protocol_mode": protocol_mode,
        "baud_rate": baud_rate,
        "sample_rate_hz": sample_rate_hz,
        "decimals": decimals,
        "bytes_per_packet": bytes_per_packet,
        "worst_case_bytes_per_packet": worst_bytes,
        "bytes_per_sec": round(bytes_per_sec, 1),
        "max_bytes_per_sec": round(max_bytes_per_sec, 1),
        "utilization_pct": round(utilization_pct, 2),
        "worst_case_utilization_pct": round(worst_utilization_pct, 2),
        # Safe UART sustained ceiling without TX FIFO blocking jitter is ~80%
        "can_sustain_target_hz": utilization_pct <= 80.0,
        "worst_case_within_budget": worst_utilization_pct <= 80.0,
    }


def analyze_sensor_stream(
    lines: Iterable[str],
    *,
    calibration: CalibrationProfile | None = None,
    movement_expected: bool = False,
    baud_rate: int = BAUD_RATE,
    target_hz: float = float(TARGET_SAMPLE_RATE_HZ),
    gap_threshold_ms: float = 250.0,
    min_guided_flex_span: float = 0.06,
    input_scale_mode: str | None = None,
    protocol_mode: ProtocolMode | None = None,
    firmware_config: FirmwareConfig | None = None,
) -> dict[str, Any]:
    """Diagnose liveness, rate, bandwidth, errors, sequence/ts health, IMU gravity, and sensor health.

    Stationary fingers during passive/static gestures (movement_expected=False) are NEVER
    classified as failed sensors; stuck-sensor checks run only during guided movement or calibration.
    """
    if firmware_config is not None:
        resolved_protocol: ProtocolMode = firmware_config.protocol_mode
    elif protocol_mode is not None:
        if protocol_mode not in VALID_PROTOCOL_MODES:
            raise ValueError(f"Unknown protocol_mode={protocol_mode!r}; expected one of {VALID_PROTOCOL_MODES}.")
        resolved_protocol = protocol_mode
    elif input_scale_mode is not None:
        if input_scale_mode not in ("firmware_0_1", "raw_adc"):
            raise ValueError(f"Unknown input_scale_mode={input_scale_mode!r}; expected 'firmware_0_1' or 'raw_adc'.")
        resolved_protocol = input_scale_mode  # type: ignore[assignment]
    elif calibration is not None:
        resolved_protocol = (
            calibration.protocol_mode
            if calibration.protocol_mode in VALID_PROTOCOL_MODES
            else calibration.input_scale_mode
        )  # type: ignore[assignment]
    else:
        resolved_protocol = "firmware_0_1"

    resolved_scale = input_scale_mode if input_scale_mode is not None else protocol_mode_to_scale(resolved_protocol)
    if resolved_scale not in ("firmware_0_1", "raw_adc"):
        raise ValueError(
            f"Unknown input_scale_mode={resolved_scale!r}; expected 'firmware_0_1' or 'raw_adc'."
        )
    if calibration is not None and calibration.input_scale_mode != resolved_scale:
        raise ValueError(
            f"Input scale {resolved_scale!r} does not match calibration profile {calibration.input_scale_mode!r}."
        )
    fw_cfg = firmware_config or FirmwareConfig(protocol_mode=resolved_protocol)
    if fw_cfg.protocol_mode != resolved_protocol or fw_cfg.input_scale_mode != resolved_scale:
        raise ValueError("Diagnostic protocol, scale and hardware configuration disagree.")
    if calibration is not None and (
            (calibration.protocol_mode or calibration.input_scale_mode) != resolved_protocol
            or calibration.adc_attenuation != fw_cfg.adc_attenuation):
        raise ValueError("Diagnostic configuration differs from the active calibration.")

    error_counts: Counter[str] = Counter()
    detected_protocols: Counter[str] = Counter()
    status_messages: list[str] = []
    timestamps: list[int] = []
    sequences: list[int | None] = []
    rows: list[tuple[float, ...]] = []
    total_bytes = 0
    total_lines = 0

    ignored_frames = 0
    seq_missing = 0
    seq_duplicates = 0
    seq_ooo = 0
    seq_resets = 0
    seq_wraps = 0
    prev_seq: int | None = None

    for line in lines:
        total_lines += 1
        total_bytes += len(line.encode("utf-8", errors="replace"))
        parsed = parse_firmware_line(line, config=fw_cfg)
        if parsed.detected_protocol:
            detected_protocols[parsed.detected_protocol] += 1
        if parsed.kind == "ignore":
            ignored_frames += 1
            continue
        if parsed.kind == "status" and parsed.status_msg is not None:
            status_messages.append(parsed.status_msg.status)
            continue
        if parsed.kind != "sensor" or parsed.packet is None:
            if parsed.error:
                error_counts[parsed.error] += 1
            continue

        pkt = parsed.packet
        if pkt.sequence is not None:
            if prev_seq is not None:
                if pkt.sequence == prev_seq:
                    seq_duplicates += 1
                    continue
                if RollingSensorBuffer.is_uint32_wrap(prev_seq, pkt.sequence, margin=1000):
                    seq_wraps += 1
                    wrapped_delta = (pkt.sequence - prev_seq) & 0xFFFFFFFF
                    if wrapped_delta > 1:
                        seq_missing += wrapped_delta - 1
                elif pkt.sequence > prev_seq:
                    if pkt.sequence - prev_seq > 1:
                        seq_missing += pkt.sequence - prev_seq - 1
                else:
                    if prev_seq - pkt.sequence <= 50:
                        seq_ooo += 1
                        continue
                    seq_resets += 1
            prev_seq = pkt.sequence

        timestamps.append(pkt.timestamp_ms)
        sequences.append(pkt.sequence)
        rows.append(pkt.values)

    packet_errors = int(sum(error_counts.values()))
    accounting = {
        "received_frames": total_lines,
        "control_frames": len(status_messages),
        "ignored_frames": ignored_frames,
        "parsed_sensor_frames": len(rows) + seq_duplicates + seq_ooo,
        "malformed_frames": packet_errors,
        "duplicate_sequence_frames": seq_duplicates,
        "out_of_order_sequence_frames": seq_ooo,
        "samples_after_sequence_filter": len(rows),
    }
    if not rows:
        actions = [
            f"Check USB COM connection, 115200 baud, and ensure ESP32 sends {resolved_protocol} packets."
        ]
        if error_counts.get("protocol_mismatch"):
            actions.append(
                f"Detected protocol mismatch ({dict(detected_protocols)}); switch input protocol to match firmware."
            )
        return {
            **accounting,
            "stream_active": False,
            "overall_status": "FAIL",
            "configured_protocol": resolved_protocol,
            "detected_protocols": dict(detected_protocols),
            "input_scale_mode": resolved_scale,
            "total_lines": total_lines,
            "valid_packets": 0,
            "packet_errors": packet_errors,
            "status_message_count": len(status_messages),
            "status_messages": status_messages[:10],
            "error_breakdown": dict(error_counts),
            "warnings": ["No valid ESP32 sensor packets received."],
            "corrective_actions": actions,
        }

    arr = np.asarray(rows, dtype=np.float64)
    ts = np.asarray(timestamps, dtype=np.int64)

    # Analyze monotonic intervals, missing packets, gaps, and resets
    diffs = np.diff(ts)
    positive_diffs = diffs[(diffs > 0) & (diffs <= gap_threshold_ms)]
    median_dt_ms = float(np.median(positive_diffs)) if len(positive_diffs) > 0 else (1000.0 / target_hz)
    actual_hz = (1000.0 / median_dt_ms) if median_dt_ms > 0 else 0.0

    timestamp_gaps = int(np.sum(diffs > gap_threshold_ms))
    backwards_timestamps = int(np.sum((diffs <= 0) & (diffs > -1000)))
    timestamp_resets = int(np.sum(diffs <= -1000))

    estimated_missing = 0
    for d in positive_diffs:
        if d > 1.6 * median_dt_ms:
            estimated_missing += max(0, int(round(d / median_dt_ms)) - 1)

    elapsed_s = max(len(rows) / max(actual_hz, 1.0), 1e-3)
    bytes_per_sec = total_bytes / elapsed_s
    baud_utilization_pct = 100.0 * bytes_per_sec / (baud_rate / 10.0)

    # Per-channel summary
    channel_stats: dict[str, dict[str, float]] = {}
    for idx, ch_name in enumerate(ALL_CHANNELS):
        col = arr[:, idx]
        channel_stats[ch_name] = {
            "min": round(float(np.min(col)), 4),
            "max": round(float(np.max(col)), 4),
            "mean": round(float(np.mean(col)), 4),
            "std": round(float(np.std(col)), 4),
            "span": round(float(np.max(col) - np.min(col)), 4),
        }

    # Saturated rail check (hard electrical rails, not calm mid-range static poses)
    rail_lo, rail_hi = (1.0, 4094.0) if resolved_scale == "raw_adc" else (0.001, 0.999)
    saturated_channels: list[str] = []
    stuck_channels: list[str] = []
    for idx, ch_name in enumerate(FLEX_CHANNELS):
        col = arr[:, idx]
        frac_lo = float(np.mean(col <= rail_lo))
        frac_hi = float(np.mean(col >= rail_hi))
        if len(col) >= 15 and (frac_lo >= 0.98 or frac_hi >= 0.98):
            saturated_channels.append(ch_name)
        if movement_expected:
            req_span = 150.0 if resolved_scale == "raw_adc" else min_guided_flex_span
            if float(np.max(col) - np.min(col)) < req_span:
                stuck_channels.append(ch_name)

    # IMU gravity & gyro rest stability sanity check (resting Earth gravity ~9.81 m/s^2)
    accel_mean_norm = float(np.linalg.norm(arr[:, 5:8].mean(axis=0)))
    gyro_rms = float(np.sqrt(np.mean(arr[:, 8:11] ** 2)))
    gyro_std = float(np.mean(np.std(arr[:, 8:11], axis=0)))

    warnings: list[str] = []
    corrective_actions: list[str] = []
    flex_min = float(np.min(arr[:, :5]))
    flex_max = float(np.max(arr[:, :5]))
    scale_mismatch = False
    if resolved_scale == "firmware_0_1" and (flex_min < -0.25 or flex_max > 1.5):
        scale_mismatch = True
        warnings.append(
            f"Flex values [{flex_min:.2f}, {flex_max:.2f}] exceed firmware_0_1 [-0.25, 1.5]; check if firmware sends raw_adc (0..4095)."
        )
        corrective_actions.append("Switch input protocol to raw_adc or firmware_v1_raw.")
    elif resolved_scale == "raw_adc" and (flex_min < 0.0 or flex_max > 4095.0):
        scale_mismatch = True
        warnings.append(
            f"Flex values [{flex_min:.2f}, {flex_max:.2f}] exceed raw_adc [0, 4095]."
        )
        corrective_actions.append("Check 12-bit ADC configuration and voltage divider wiring.")
    elif resolved_scale == "raw_adc" and flex_max <= 1.5:
        warnings.append(
            f"Flex max {flex_max:.3f} looks normalized [0, 1] while raw_adc scale is selected."
        )
        corrective_actions.append("Switch input protocol to firmware_0_1 or update firmware to send raw ADC counts.")
    if actual_hz < 40.0 or actual_hz > 60.0:
        warnings.append(f"Sampling rate {actual_hz:.1f} Hz outside initial 40-60 Hz target range (nominal {target_hz:.1f} Hz).")
        corrective_actions.append("Verify ESP32 SAMPLE_INTERVAL_MS=20 and ensure Serial TX does not block.")
    if baud_utilization_pct > 80.0:
        warnings.append(f"High UART utilization ({baud_utilization_pct:.1f}%): risk of TX buffer jitter.")
        corrective_actions.append("Reduce JSON whitespace or coordinate compact packet format with Member 2.")
    if accel_mean_norm < 4.0:
        warnings.append(
            f"Mean accel magnitude is {accel_mean_norm:.2f} (expected ~9.81 m/s^2); check if firmware sent 'g' instead of m/s^2."
        )
        corrective_actions.append("Verify MPU6050 ±2g configuration (16384 LSB/g) and I2C connection.")
    if packet_errors > 0:
        warnings.append(f"Detected {packet_errors} malformed serial packets: {dict(error_counts)}.")
        corrective_actions.append("Inspect USB cable/baud rate and check error_breakdown for protocol mismatch.")
    if timestamp_gaps > 0 or timestamp_resets > 0 or seq_missing > 0 or seq_resets > 0:
        warnings.append(
            f"Stream discontinuities: {timestamp_gaps} ts gaps, {timestamp_resets} ts resets, "
            f"{seq_missing} missing seq, {seq_resets} seq resets."
        )
        corrective_actions.append("Check USB power stability and ESP32 brownout/reset causes.")
    if stuck_channels:
        corrective_actions.append(f"Inspect flex sensor wiring/divider on stuck channel(s): {stuck_channels}.")
    if saturated_channels:
        corrective_actions.append(
            f"Electrical rail saturation on {saturated_channels}: adjust pull-down resistor or ADC attenuation."
        )

    calib_info: dict[str, Any] = {"provided": calibration is not None, "valid": calibration is not None}
    if calibration is not None:
        polarities = {
            FLEX_CHANNELS[i]: (
                "increasing" if calibration.flex_fist[i] > calibration.flex_open[i] else "decreasing"
            )
            for i in range(5)
        }
        spans = {
            FLEX_CHANNELS[i]: round(abs(calibration.flex_fist[i] - calibration.flex_open[i]), 4)
            for i in range(5)
        }
        calib_info.update({"polarities": polarities, "open_fist_spans": spans})

    hard_fail = bool(
        saturated_channels
        or stuck_channels
        or scale_mismatch
        or actual_hz < 25.0
        or (packet_errors > max(3, int(0.15 * total_lines)))
        or timestamp_gaps > 0 or timestamp_resets > 0 or seq_resets > 0 or backwards_timestamps > 0
        or any("not_ready" in msg.lower().replace(" ", "_") for msg in status_messages)
    )
    overall = "FAIL" if hard_fail else ("WARN" if warnings else "PASS")

    return {
        **accounting,
        "stream_active": True,
        "overall_status": overall,
        "configured_protocol": resolved_protocol,
        "detected_protocols": dict(detected_protocols),
        "input_scale_mode": resolved_scale,
        "total_lines": total_lines,
        "valid_packets": len(rows),
        "packet_errors": packet_errors,
        "status_message_count": len(status_messages),
        "status_messages": status_messages[:10],
        "error_breakdown": dict(error_counts),
        "estimated_missing_samples": estimated_missing,
        "missing_sequence_count": seq_missing,
        "duplicate_sequence_count": seq_duplicates,
        "out_of_order_sequence_count": seq_ooo,
        "sequence_reset_count": seq_resets,
        "sequence_wraparound_count": seq_wraps,
        "timestamp_gaps": timestamp_gaps,
        "backwards_timestamps": backwards_timestamps,
        "timestamp_resets": timestamp_resets,
        "actual_hz": round(actual_hz, 2),  # nominal cadence from median sensor interval
        "accepted_device_hz": (round((len(ts)-1)*1000/(ts[-1]-ts[0]), 3)
                               if len(ts) > 1 and np.all(diffs > 0) else None),
        "bytes_per_sec": round(bytes_per_sec, 1),
        "baud_utilization_pct": round(baud_utilization_pct, 2),
        "accel_mean_norm_ms2": round(accel_mean_norm, 3),
        "gyro_rms_rads": round(gyro_rms, 4),
        "gyro_std_rads": round(gyro_std, 4),
        "stuck_channels": stuck_channels,
        "saturated_channels": saturated_channels,
        "calibration_quality": calib_info,
        "channel_stats": channel_stats,
        "warnings": warnings,
        "corrective_actions": corrective_actions,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SignBridge P0 Hardware Stream Diagnostics")
    parser.add_argument("--source", choices=["sim", "serial", "file"], default="sim")
    parser.add_argument("--protocol", choices=list(VALID_PROTOCOL_MODES), default=None)
    parser.add_argument("--port", default="COM5")
    parser.add_argument("--baud", type=int, default=BAUD_RATE)
    parser.add_argument("--file", type=Path, default=None)
    parser.add_argument("--duration-s", type=float, default=4.0)
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--input-scale", choices=["firmware_0_1", "raw_adc"], default=None)
    parser.add_argument(
        "--guided-movement",
        action="store_true",
        help="Prompt/expect full finger movement during check to detect unresponsive flex sensors",
    )
    parser.add_argument("--benchmark-only", action="store_true")
    args = parser.parse_args(argv)

    proto: ProtocolMode = args.protocol or (args.input_scale or "firmware_v1_raw")  # type: ignore[assignment]
    if args.benchmark_only:
        sys.stdout.write(
            json.dumps(
                {
                    "firmware_v1_raw": benchmark_jsonl_bandwidth(baud_rate=args.baud, protocol_mode="firmware_v1_raw"),
                    "firmware_0_1": benchmark_jsonl_bandwidth(baud_rate=args.baud, protocol_mode="firmware_0_1"),
                    "raw_adc": benchmark_jsonl_bandwidth(baud_rate=args.baud, protocol_mode="raw_adc"),
                },
                indent=2,
            )
            + "\n"
        )
        return 0

    cal = CalibrationProfile.load(args.calibration) if args.calibration else None
    if args.protocol is None and args.input_scale is None and cal is not None:
        proto = (cal.protocol_mode if cal.protocol_mode in VALID_PROTOCOL_MODES else cal.input_scale_mode)  # type: ignore[assignment]

    if args.source == "serial":
        if args.guided_movement:
            sys.stderr.write("GUIDED CHECK: Open and close all 5 fingers repeatedly now...\n")
        lines: Iterable[str] = iter_serial_lines(
            args.port, baud=args.baud, duration_s=args.duration_s, reconnect=False
        )
    elif args.source == "file":
        if args.file is None:
            raise SystemExit("--file is required when --source file")
        lines = replay_jsonl_lines(args.file)
    else:
        sim = VirtualGloveSimulator(seed=42, protocol_mode=proto)
        label = "SIM_DYNAMIC_01" if args.guided_movement else "SIM_STATIC_01"
        lines = list(sim.stream_trial(label, duration_ms=int(args.duration_s * 1000), protocol_mode=proto))

    report = analyze_sensor_stream(
        lines,
        calibration=cal,
        movement_expected=args.guided_movement,
        baud_rate=args.baud,
        input_scale_mode=args.input_scale,
        protocol_mode=proto,
    )
    report["protocol_bandwidth_benchmark"] = benchmark_jsonl_bandwidth(baud_rate=args.baud, protocol_mode=proto)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0 if report["overall_status"] != "FAIL" else 2


if __name__ == "__main__":
    raise SystemExit(main())
