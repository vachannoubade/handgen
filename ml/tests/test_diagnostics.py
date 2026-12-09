"""Stage 3 tests for ml/diagnostics.py: P0 hardware stream diagnostics and 115200-baud benchmark."""

from __future__ import annotations

import numpy as np

from ml.diagnostics import analyze_sensor_stream, benchmark_jsonl_bandwidth
from ml.preprocess import CalibrationProfile
from ml.protocol import format_sensor_jsonl
from ml.simulator import FaultConfig, VirtualGloveSimulator


def test_jsonl_115200_baud_bandwidth_benchmark() -> None:
    bench = benchmark_jsonl_bandwidth(sample_rate_hz=50.0, baud_rate=115200, decimals=3)
    assert bench["can_sustain_target_hz"] is True
    assert 40.0 <= bench["utilization_pct"] <= 70.0
    assert bench["bytes_per_packet"] <= 135


def test_diagnostics_does_not_flag_stationary_fingers_during_static_gesture() -> None:
    # Static gesture: fingers stay completely still at valid mid-range posture (0.18..0.75)
    lines = [
        format_sensor_jsonl(1000 + i * 20, [0.18, 0.72, 0.74, 0.75, 0.22, 0.1, 0.2, 9.81, 0.0, 0.0, 0.0])
        for i in range(60)
    ]
    cal_open = np.tile([0.10, 0.10, 0.10, 0.10, 0.10, 0, 0, 9.81, 0, 0, 0], (20, 1))
    cal_fist = np.tile([0.85, 0.85, 0.85, 0.85, 0.85, 0, 0, 9.81, 0, 0, 0], (20, 1))
    cal = CalibrationProfile.from_recordings(cal_open, cal_fist, cal_open)

    report = analyze_sensor_stream(lines, calibration=cal, movement_expected=False)
    assert report["stream_active"] is True
    assert 48.0 <= report["actual_hz"] <= 52.0
    assert report["stuck_channels"] == []
    assert report["saturated_channels"] == []
    assert report["calibration_quality"]["valid"] is True
    assert report["overall_status"] == "PASS"


def test_diagnostics_detects_guided_movement_stuck_saturated_gaps_errors_and_wrong_imu_units() -> None:
    faults = FaultConfig(
        drop_prob=0.08,
        corrupt_prob=0.08,
        disconnect_at_index=25,
        disconnect_gap_ms=400,
        stuck_channels={0: 0.45},     # Thumb stuck during guided movement!
        saturated_channels={2: 1.0},  # Middle railed at 1.000!
    )
    sim = VirtualGloveSimulator(seed=5, faults=faults)
    raw_lines = list(sim.stream_trial("SIM_DYNAMIC_01", duration_ms=2000))

    report = analyze_sensor_stream(raw_lines, movement_expected=True)
    assert report["stream_active"] is True
    assert report["packet_errors"] >= 1
    assert report["timestamp_gaps"] >= 1
    assert "flex_thumb" in report["stuck_channels"]
    assert "flex_middle" in report["saturated_channels"]
    assert report["overall_status"] == "FAIL"

    # Also verify detection of firmware mistakenly sending accel in 'g' (1.0) instead of m/s^2 (9.81)
    wrong_unit_lines = [
        format_sensor_jsonl(1000 + i * 20, [0.2, 0.3, 0.4, 0.5, 0.6, 0.0, 0.0, 1.00, 0.0, 0.0, 0.0])
        for i in range(40)
    ]
    unit_rep = analyze_sensor_stream(wrong_unit_lines, movement_expected=False)
    assert any("m/s^2" in w for w in unit_rep["warnings"])


def test_diagnostics_supports_raw_adc_static_and_rejects_raw_adc_saturation() -> None:
    from ml.diagnostics import main as diagnostics_main
    import io
    import json
    from contextlib import redirect_stdout

    # Valid static raw_adc posture (e.g. mid-range 400..2800 counts) must PASS
    cal_open = np.tile([300.0, 320.0, 310.0, 330.0, 340.0, 0, 0, 9.81, 0, 0, 0], (20, 1))
    cal_fist = np.tile([2800.0, 2900.0, 2850.0, 2750.0, 2700.0, 0, 0, 9.81, 0, 0, 0], (20, 1))
    cal = CalibrationProfile.from_recordings(cal_open, cal_fist, cal_open, input_scale_mode="raw_adc")

    valid_raw_lines = [
        format_sensor_jsonl(1000 + i * 20, [500.0, 1800.0, 2100.0, 2050.0, 600.0, 0.1, 0.2, 9.81, 0.0, 0.0, 0.0])
        for i in range(60)
    ]
    rep_ok = analyze_sensor_stream(valid_raw_lines, calibration=cal, movement_expected=False)
    assert rep_ok["overall_status"] == "PASS"
    assert rep_ok["input_scale_mode"] == "raw_adc"
    assert rep_ok["saturated_channels"] == []

    # True electrical rail saturation at 4095 ADC counts must FAIL
    sat_raw_lines = [
        format_sensor_jsonl(1000 + i * 20, [4095.0, 1800.0, 2100.0, 2050.0, 600.0, 0.1, 0.2, 9.81, 0.0, 0.0, 0.0])
        for i in range(60)
    ]
    rep_fail = analyze_sensor_stream(sat_raw_lines, calibration=cal, movement_expected=False)
    assert rep_fail["overall_status"] == "FAIL"
    assert "flex_thumb" in rep_fail["saturated_channels"]

    # CLI --input-scale raw_adc works end-to-end
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = diagnostics_main(["--source", "sim", "--duration-s", "1.5", "--input-scale", "raw_adc", "--guided-movement"])
    assert rc == 0
    cli_rep = json.loads(buf.getvalue())
    assert cli_rep["input_scale_mode"] == "raw_adc"
    assert cli_rep["overall_status"] == "PASS"
