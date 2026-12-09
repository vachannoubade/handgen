"""Comprehensive regression tests for Member 2 firmware v1.0 compatibility, sequence reliability, raw storage, and Member 4 contract."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
import _tkinter
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import numpy as np
import pytest

from ml.collect_data import CollectorEngine, run_tkinter_dashboard
from ml.dataset import audit_dataset_integrity, load_dataset_trials
from ml.diagnostics import analyze_sensor_stream, benchmark_jsonl_bandwidth
from ml.firmware_adapter import (
    FirmwareConfig,
    convert_raw_mpu6050,
    format_firmware_status_jsonl,
    format_firmware_v1_jsonl,
    parse_firmware_line,
)
from ml.predict import SignBridgePredictor, run_stream_inference
from ml.preprocess import CalibrationError, CalibrationProfile, RollingSensorBuffer
from ml.protocol import REPO_ROOT, SensorPacket, format_sensor_jsonl, parse_sensor_line
from ml.registry import ModelRegistry
from ml.simulator import FaultConfig, VirtualGloveSimulator, generate_simulated_sessions, save_trial_files
from ml.train import run_training_workflow


# ---------------------------------------------------------------------------
# Phase 1, 2, 3: Protocol Adapter, Strict Validation & Raw Sensor Conversion
# ---------------------------------------------------------------------------

def test_firmware_v1_raw_packet_parsing_and_exact_si_conversion() -> None:
    line = (
        '{"protocol_version":"1.0","timestamp_ms":1200,"sequence":42,'
        '"flex_adc":[1200,1350,1400,1500,1600],'
        '"mpu6050_raw":[16384,-8192,0,131,-262,0]}\n'
    )
    res = parse_firmware_line(line, protocol_mode="firmware_v1_raw")
    assert res.kind == "sensor"
    assert res.detected_protocol == "firmware_v1_raw"
    pkt = res.packet
    assert pkt is not None
    assert pkt.timestamp_ms == 1200
    assert pkt.sequence == 42
    assert pkt.protocol_mode == "firmware_v1_raw"
    assert pkt.values[:5] == pytest.approx((1200.0, 1350.0, 1400.0, 1500.0, 1600.0))
    # Exact ±2g accel conversion: raw / 16384 * 9.80665
    assert pkt.values[5] == pytest.approx(9.80665, rel=1e-9)
    assert pkt.values[6] == pytest.approx(-4.903325, rel=1e-9)
    assert pkt.values[7] == pytest.approx(0.0, abs=1e-12)
    # Exact ±250 dps gyro conversion: raw / 131 * (pi / 180)
    assert pkt.values[8] == pytest.approx(math.pi / 180.0, rel=1e-9)
    assert pkt.values[9] == pytest.approx(-2.0 * math.pi / 180.0, rel=1e-9)
    assert pkt.values[10] == pytest.approx(0.0, abs=1e-12)


def test_firmware_config_rejects_unsupported_ranges() -> None:
    with pytest.raises(ValueError, match="accel_range_g"):
        FirmwareConfig(protocol_mode="firmware_v1_raw", accel_range_g=4)
    with pytest.raises(ValueError, match="gyro_range_dps"):
        FirmwareConfig(protocol_mode="firmware_v1_raw", gyro_range_dps=500)
    with pytest.raises(ValueError, match="protocol_version"):
        FirmwareConfig(protocol_mode="firmware_v1_raw", protocol_version="2.0")
    with pytest.raises(ValueError, match="adc_resolution_bits"):
        FirmwareConfig(protocol_mode="firmware_v1_raw", adc_resolution_bits=10)


@pytest.mark.parametrize(
    "line,mode,expected_err",
    [
        ('{"protocol_version":"2.0","timestamp_ms":100,"sequence":0,"flex_adc":[1,2,3,4,5],"mpu6050_raw":[0,0,16384,0,0,0]}', "firmware_v1_raw", "unsupported_protocol"),
        ('{"protocol_version":"1.0","timestamp_ms":100,"sequence":0,"flex":[1,2,3,4,5],"mpu6050_raw":[0,0,16384,0,0,0]}', "firmware_v1_raw", "mixed_format"),
        ('{"protocol_version":"1.0","timestamp_ms":100,"sequence":0,"flex_adc":[1,2,3,4],"mpu6050_raw":[0,0,16384,0,0,0]}', "firmware_v1_raw", "wrong_shape"),
        ('{"protocol_version":"1.0","timestamp_ms":100,"sequence":0,"flex_adc":[1,2,3,4,5],"mpu6050_raw":[0,0,16384,0,0]}', "firmware_v1_raw", "wrong_shape"),
        ('{"protocol_version":"1.0","timestamp_ms":100,"sequence":0,"flex_adc":[0,1,2,3,4096],"mpu6050_raw":[0,0,16384,0,0,0]}', "firmware_v1_raw", "out_of_range_adc"),
        ('{"protocol_version":"1.0","timestamp_ms":100,"sequence":0,"flex_adc":[-1,1,2,3,4],"mpu6050_raw":[0,0,16384,0,0,0]}', "firmware_v1_raw", "out_of_range_adc"),
        ('{"protocol_version":"1.0","timestamp_ms":100,"sequence":0,"flex_adc":[1,2,3,4,5],"mpu6050_raw":[0,0,32768,0,0,0]}', "firmware_v1_raw", "out_of_range_imu"),
        ('{"protocol_version":"1.0","timestamp_ms":100,"sequence":0,"flex_adc":[1,2,3,4,5],"mpu6050_raw":[0,0,-32769,0,0,0]}', "firmware_v1_raw", "out_of_range_imu"),
        ('{"protocol_version":"1.0","timestamp_ms":100,"sequence":0,"flex_adc":[true,2,3,4,5],"mpu6050_raw":[0,0,16384,0,0,0]}', "firmware_v1_raw", "invalid_sensor_type"),
        ('{"protocol_version":"1.0","timestamp_ms":100,"sequence":0,"flex_adc":[1,2,3,4,5],"mpu6050_raw":[0,0,false,0,0,0]}', "firmware_v1_raw", "invalid_sensor_type"),
        ('{"protocol_version":"1.0","timestamp_ms":100,"sequence":true,"flex_adc":[1,2,3,4,5],"mpu6050_raw":[0,0,16384,0,0,0]}', "firmware_v1_raw", "invalid_sequence"),
        ('{"protocol_version":"1.0","timestamp_ms":100,"sequence":0,"flex_adc":[NaN,2,3,4,5],"mpu6050_raw":[0,0,16384,0,0,0]}', "firmware_v1_raw", "non_finite"),
        ('{"protocol_version":"1.0","timestamp_ms":100,"sequence":0,"flex_adc":[1,2,3,4,5],"mpu6050_raw":[0,0,16384,0,0,0],"extra":1}', "firmware_v1_raw", "unexpected_field"),
        ('{"timestamp_ms":100,"flex":[0.1,0.2,0.3,0.4,0.5],"accel":[0,0,9.81],"gyro":[0,0,0]}', "firmware_v1_raw", "protocol_mismatch"),
        ('{"protocol_version":"1.0","timestamp_ms":100,"sequence":0,"flex_adc":[100,200,300,400,500],"mpu6050_raw":[0,0,16384,0,0,0]}', "firmware_0_1", "protocol_mismatch"),
        ('{"timestamp_ms":100,"flex":[1200,1300,1400,1500,1600],"accel":[0,0,9.81],"gyro":[0,0,0]}', "firmware_0_1", "out_of_scale_flex"),
    ],
)
def test_strict_validation_rejects_protocol_and_format_errors(line: str, mode: str, expected_err: str) -> None:
    res = parse_firmware_line(line, protocol_mode=mode)  # type: ignore[arg-type]
    assert res.kind == "error"
    assert res.error == expected_err


def test_firmware_status_messages_never_count_as_errors_or_gestures() -> None:
    for msg in (
        '{"status":"SignBridge firmware started"}\n',
        '{"status":"sensors_not_ready"}\n',
    ):
        res = parse_firmware_line(msg, protocol_mode="firmware_v1_raw")
        assert res.kind == "status"
        assert res.status_msg is not None
        pkt, err = parse_sensor_line(msg, protocol_mode="firmware_v1_raw")
        assert pkt is None and err == "status"


def test_double_conversion_and_incompatible_calibration_prevented() -> None:
    # Calibration captured with raw_adc polarity-mixed flex sensors
    open_arr = np.tile([400.0, 420.0, 2900.0, 2850.0, 450.0, 0.0, 0.0, 9.81, 0.0, 0.0, 0.0], (20, 1))
    fist_arr = np.tile([2900.0, 2950.0, 450.0, 420.0, 2800.0, 0.0, 0.0, 9.81, 0.0, 0.0, 0.0], (20, 1))
    prof = CalibrationProfile.from_recordings(
        open_arr,
        fist_arr,
        open_arr,
        input_scale_mode="raw_adc",
        protocol_mode="firmware_v1_raw",
        data_source="genuine_isl_glove",
        participant_id="P01",
        session_id="S1",
    )
    cal_open = prof.apply_array(open_arr)
    cal_fist = prof.apply_array(fist_arr)
    assert np.allclose(cal_open[:, :5], 0.0, atol=1e-6)
    assert np.allclose(cal_fist[:, :5], 1.0, atol=1e-6)

    with pytest.raises(CalibrationError, match="Double calibration"):
        prof.apply_array(cal_open, already_calibrated=True)
    with pytest.raises(CalibrationError, match="incompatible"):
        prof.verify_compatible(input_scale_mode="firmware_0_1")
    with pytest.raises(CalibrationError, match="incompatible"):
        prof.verify_compatible(data_source="simulated")
    with pytest.raises(CalibrationError, match="preprocessing_version"):
        CalibrationProfile(
            input_scale_mode="raw_adc",
            flex_open=(400.0,) * 5,
            flex_fist=(2900.0,) * 5,
            gyro_bias=(0.0, 0.0, 0.0),
            accel_rest_norm=9.81,
            preprocessing_version="v2.0",
        )


# ---------------------------------------------------------------------------
# Phase 4: Timestamp, Sequence & Wraparound Stream Reliability
# ---------------------------------------------------------------------------

def test_rolling_buffer_sequence_duplicate_ooo_gap_reset_and_wraparound() -> None:
    buf = RollingSensorBuffer(window_duration_ms=1000, max_gap_ms=250)
    vals = (0.2, 0.3, 0.4, 0.5, 0.6, 0.0, 0.0, 9.81, 0.0, 0.0, 0.0)

    # Normal stream up to seq near uint32 max
    base_seq = 2**32 - 3
    for i in range(6):
        seq = (base_seq + i) & 0xFFFFFFFF
        status = buf.push(SensorPacket(1000 + i * 20, vals, 120, sequence=seq, protocol_mode="firmware_v1_raw"))
        assert status == "ok"
    assert buf.stats["sequence_wraparound"] == 1
    assert len(buf) == 6  # Wraparound in sequence MUST NOT wipe valid rolling window

    # Duplicate sequence
    assert buf.push(SensorPacket(1100, vals, 120, sequence=2, protocol_mode="firmware_v1_raw")) == "duplicate_sequence"
    assert buf.stats["duplicate_sequence"] == 1
    assert len(buf) == 6

    # Small out-of-order sequence (2 -> 1) ignored safely without wiping
    assert buf.push(SensorPacket(1080, vals, 120, sequence=1, protocol_mode="firmware_v1_raw")) == "out_of_order_sequence"
    assert buf.stats["out_of_order_sequence"] == 1
    assert len(buf) == 6

    # Sequence gap (2 -> 5 => 2 missing packets)
    assert buf.push(SensorPacket(1160, vals, 120, sequence=5, protocol_mode="firmware_v1_raw")) == "ok"
    assert buf.stats["sequence_gaps"] == 1
    assert buf.stats["missing_packets"] == 2

    # Advance to seq 200, then reboot sequence reset (200 -> 0)
    for k in range(6, 201):
        buf.push(SensorPacket(1160 + (k - 5) * 20, vals, 120, sequence=k, protocol_mode="firmware_v1_raw"))
    assert buf.push(SensorPacket(20, vals, 120, sequence=0, protocol_mode="firmware_v1_raw")) == "sequence_reset"
    assert buf.stats["sequence_reset"] == 1
    assert len(buf) == 1


def test_predictor_handles_duplicate_and_sequence_reset_safely(tmp_path: Path) -> None:
    from ml.tests.test_predict import _make_predictor

    pred = _make_predictor(tmp_path, [{"HELLO": 1.0}], protocol_mode="firmware_v1_raw")
    vals = (0.2, 0.3, 0.4, 0.5, 0.6, 0.0, 0.0, 9.81, 0.1, 0.0, 0.0)
    emitted = []
    for i in range(120):
        pkt = SensorPacket(1000 + i * 20, vals, 120, sequence=1000 + i, protocol_mode="firmware_v1_raw")
        ev = pred.push_packet(pkt)
        if ev is not None:
            emitted.append(ev)
        # Duplicate packet should never cause duplicate emission
        assert pred.push_packet(pkt) is None
    assert len(emitted) == 1
    assert pred.buffer.stats["duplicate_sequence"] == 120

    # Reboot: seq drops from 1119 to 0 -> single packet doesn't reset yet, second advancing confirms reset
    assert pred.push_packet(SensorPacket(20, vals, 120, sequence=0, protocol_mode="firmware_v1_raw")) is None
    assert pred.push_packet(SensorPacket(40, vals, 120, sequence=1, protocol_mode="firmware_v1_raw")) is None
    assert pred.buffer.stats["sequence_reset"] >= 1
    # Incomplete window (< 1000ms) after reset -> no speech yet
    for i in range(2, 40):
        assert pred.push_packet(SensorPacket(20 + i * 20, vals, 120, sequence=i, protocol_mode="firmware_v1_raw")) is None
    # Complete fresh window -> emits once cleanly
    recovered = []
    for i in range(40, 110):
        ev = pred.push_packet(SensorPacket(20 + i * 20, vals, 120, sequence=i, protocol_mode="firmware_v1_raw"))
        if ev is not None:
            recovered.append(ev)
    assert len(recovered) == 1


# ---------------------------------------------------------------------------
# Phase 5 & 8: Raw JSONL Preservation, Atomic Save, Integrity Audit & Diagnostics
# ---------------------------------------------------------------------------

def test_raw_jsonl_preserved_atomically_and_no_duplicate_trials(tmp_path: Path, monkeypatch) -> None:
    data_root = tmp_path / "data"
    eng = CollectorEngine(data_root=data_root, mode="genuine_isl_glove")
    eng.record_consent("P01", consented=True)

    # Unmarked hardware-wire fixtures; simulator output carries explicit provenance.
    def pose(adc, start):
        return [format_firmware_v1_jsonl(i*20, i, [adc]*5, [0,0,16384,0,0,0]) for i in range(start, start+50)]
    open_lines, fist_lines, rest_lines = pose(500, 0), pose(3100, 50), pose(750, 100)

    cal_path = eng.calibrate_from_streams(
        open_lines, fist_lines, rest_lines, session_id="S1_train", protocol_mode="firmware_v1_raw", glove_id="G01"
    )
    assert cal_path.is_file()

    # Build genuine-like raw v1 lines including startup status line
    raw_lines = [format_firmware_status_jsonl("SignBridge firmware started")] + [
        format_firmware_v1_jsonl(
            5000 + i * 20,
            i,
            [600, 1500, 1600, 1700, 650],
            [120, -40, 16300, 10, -15, 5],
        )
        for i in range(100)
    ]
    staged = eng.stage_trial_from_lines(
        raw_lines,
        gesture="WATER",
        session_id="S1_train",
        split="train",
        protocol_mode="firmware_v1_raw",
        glove_id="G01",
    )
    assert staged["quality"]["overall_status"] == "PASS"
    csv_p, meta_p = eng.save_staged_trial()
    raw_p = csv_p.with_suffix(".raw.jsonl")
    assert csv_p.is_file() and meta_p.is_file() and raw_p.is_file()

    # Verify raw JSONL kept exact original packets (excluding status line)
    saved_raw = raw_p.read_text(encoding="utf-8").splitlines()
    assert len(saved_raw) == 100
    first_raw = json.loads(saved_raw[0])
    assert first_raw["protocol_version"] == "1.0"
    assert first_raw["flex_adc"] == [600, 1500, 1600, 1700, 650]
    assert first_raw["mpu6050_raw"] == [120, -40, 16300, 10, -15, 5]

    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    assert meta["protocol_mode"] == "firmware_v1_raw"
    assert meta["protocol_version"] == "1.0"
    assert meta["glove_id"] == "G01"
    assert meta["adc_resolution_bits"] == 12
    assert meta["adc_attenuation"] == "unverified"
    assert meta["preprocessing_version"] == "v1.0"
    assert meta["raw_jsonl_file"] == raw_p.name

    # Loader loads exactly 1 trial (no duplicate from .raw.jsonl)
    loaded = load_dataset_trials(data_root / "raw", require_genuine=True)
    assert len(loaded) == 1 and loaded[0].raw_jsonl_path == raw_p
    assert audit_dataset_integrity(data_root / "raw")["clean"] is True

    # Interrupted save must clean up tmp/partial files cleanly
    import os as _os

    def boom(*_args, **_kwargs):
        raise OSError("simulated disk error")

    monkeypatch.setattr(_os, "replace", boom)
    with pytest.raises(OSError, match="simulated disk error"):
        save_trial_files(
            tmp_path / "broken",
            trial_id="t_fail",
            gesture="WATER",
            timestamps_ms=np.array([1000, 1020, 1040, 1060, 1080]),
            values=np.zeros((5, 11)),
            data_source="genuine_isl_glove",
            participant_id="P01",
            session_id="S1",
            split="train",
            consent_recorded=True,
            raw_jsonl_lines=raw_lines[:5],
        )
    assert not list((tmp_path / "broken").glob("*"))


def test_diagnostics_v1_raw_bandwidth_status_and_sequence_metrics() -> None:
    bench = benchmark_jsonl_bandwidth(protocol_mode="firmware_v1_raw", sample_rate_hz=50.0, baud_rate=115200)
    assert bench["protocol_mode"] == "firmware_v1_raw"
    assert bench["can_sustain_target_hz"] is True
    assert bench["worst_case_within_budget"] is True

    faults = FaultConfig(
        emit_startup_status=True,
        duplicate_prob=0.05,
        drop_prob=0.05,
    )
    sim = VirtualGloveSimulator(seed=11, faults=faults, protocol_mode="firmware_v1_raw")
    lines = list(sim.stream_trial("SIM_DYNAMIC_01", duration_ms=2000))
    rep = analyze_sensor_stream(lines, protocol_mode="firmware_v1_raw", movement_expected=True)
    assert rep["configured_protocol"] == "firmware_v1_raw"
    assert rep["status_message_count"] == 1
    assert rep["packet_errors"] == 0
    assert rep["missing_sequence_count"] >= 1
    assert 40.0 <= rep["actual_hz"] <= 60.0
    assert 8.5 <= rep["accel_mean_norm_ms2"] <= 11.0


# ---------------------------------------------------------------------------
# Phase 7, 10, 11, 13, 14: End-to-End Raw-First Pipeline, Studio & Member 4 Contract
# ---------------------------------------------------------------------------

def test_raw_first_end_to_end_training_registry_mismatch_and_subprocess_contract(tmp_path: Path) -> None:
    sim_dir = tmp_path / "data" / "simulated"
    models_root = tmp_path / "models"
    words = ["SIM_WORD_01", "SIM_WORD_02", "SIM_WORD_03"]
    generate_simulated_sessions(
        sim_dir,
        words=words,
        trials_per_split={"train": 6, "val": 3, "test": 3},
        duration_ms=2500,
        seed=55,
        protocol_mode="firmware_v1_raw",
    )
    assert audit_dataset_integrity(sim_dir)["clean"] is True
    assert len(list(sim_dir.rglob("*.raw.jsonl"))) == (3 + 2) * (6 + 3 + 3)

    res = run_training_workflow(
        data_dir=sim_dir,
        models_root=models_root,
        model_version="sim_v1_raw",
        window_duration_ms=1500,
        promote=True,
    )
    assert res["promoted"] is True
    reg = ModelRegistry(models_root=models_root, track="simulated")
    bundle = reg.load("sim_v1_raw")
    assert bundle["calibration_requirements"]["protocol_mode"] == "firmware_v1_raw"
    assert bundle["calibration_requirements"]["input_scale_mode"] == "raw_adc"
    assert (models_root / "simulated" / "sim_v1_raw" / "eval_report.json").is_file()

    # Incompatible protocol_mode must fail clearly
    with pytest.raises(CalibrationError, match="incompatible"):
        SignBridgePredictor.from_registry(reg, "sim_v1_raw", protocol_mode="firmware_0_1")

    # Verify subprocess CLI contract (pure JSONL on stdout, logs on stderr)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ml.predict",
            "--track",
            "simulated",
            "--models-root",
            str(models_root),
            "--model-version",
            "sim_v1_raw",
            "--source",
            "sim",
            "--protocol",
            "firmware_v1_raw",
            "--duration-s",
            "3.0",
            "--debug",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[SignBridgePredictor]" in proc.stderr
    stdout_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(stdout_lines) >= 1
    seen_ids: set[int] = set()
    for ln in stdout_lines:
        ev = json.loads(ln)
        assert set(ev.keys()) >= {
            "session_id",
            "event_id",
            "gesture",
            "confidence",
            "text",
            "language",
            "timestamp_ms",
            "data_source",
            "model_version",
            "latency_ms",
        }
        assert ev["data_source"] == "simulated"
        assert ev["model_version"] == "sim_v1_raw"
        assert ev["gesture"] not in ("IDLE", "OTHER")
        assert ev["language"] == "en-IN"
        assert ev["event_id"] not in seen_ids
        seen_ids.add(ev["event_id"])


def test_studio_raw_first_protocol_calibration_recording_and_health(tmp_path: Path, monkeypatch) -> None:
    errors: list[str] = []
    monkeypatch.setattr(messagebox, "askokcancel", lambda *a: True)
    monkeypatch.setattr(messagebox, "showerror", lambda title, msg: errors.append(str(msg)))

    def pump_tk(root):
        for _ in range(64):
            if not root.tk.dooneevent(_tkinter.DONT_WAIT):
                break

    def widgets(parent):
        for child in parent.winfo_children():
            yield child
            yield from widgets(child)

    def drive(root):
        def button(text):
            return next(w for w in widgets(root) if isinstance(w, ttk.Button) and w["text"] == text)

        def wait_for(check, seconds=14):
            end = time.monotonic() + seconds
            while not check() and time.monotonic() < end:
                pump_tk(root)
                time.sleep(0.008)
            assert check(), errors

        try:
            pump_tk(root)
            proto_cb = next(w for w in widgets(root) if isinstance(w, ttk.Combobox) and "firmware_v1_raw" in w["values"])
            assert proto_cb.get() == "firmware_v1_raw"
            next(w for w in widgets(root) if isinstance(w, ttk.Checkbutton)).invoke()
            button("Confirm Consent").invoke()
            button("Guided Calibration").invoke()
            wait_for(lambda: bool(list(tmp_path.rglob("P01_S1_train.json"))) or errors)
            assert not errors

            dur = next(w for w in widgets(root) if isinstance(w, ttk.Spinbox))
            dur.set("600")
            button("Countdown & Record").invoke()
            wait_for(lambda: any(isinstance(w, ttk.Label) and w.cget("text").startswith("Staged ") for w in widgets(root)))
            button("Save Trial").invoke()
            raw_files = list(tmp_path.rglob("*.raw.jsonl"))
            assert len(raw_files) == 1
            first_pkt = json.loads(raw_files[0].read_text(encoding="utf-8").splitlines()[0])
            assert first_pkt["protocol_version"] == "1.0"
            assert "flex_adc" in first_pkt and "mpu6050_raw" in first_pkt
            assert not errors
        finally:
            root.destroy()

    monkeypatch.setattr(tk.Tk, "mainloop", drive)
    run_tkinter_dashboard(data_root=tmp_path, models_root=tmp_path / "models")
