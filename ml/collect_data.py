"""Calibrated ISL Data Collection Engine with shared Headless CLI and Tkinter Studio."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from queue import Empty
from tempfile import TemporaryFile
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Iterable, Literal

import numpy as np

from ml.diagnostics import analyze_sensor_stream
from ml.firmware_adapter import (
    FirmwareConfig,
    ProtocolMode,
    VALID_PROTOCOL_MODES,
    parse_firmware_line,
    protocol_mode_to_scale,
)
from ml.preprocess import CalibrationError, CalibrationProfile, InputScaleMode, RollingSensorBuffer
from ml.protocol import (
    ALL_CHANNELS,
    BAUD_RATE,
    DEFAULT_LABELS_PATH,
    ProvenanceError,
    REPO_ROOT,
    TARGET_SAMPLE_RATE_HZ,
    load_labels_config,
    validate_data_source,
)
from ml.serial_io import SerialFeed
from ml.simulator import VirtualGloveSimulator, save_trial_files, validate_sim_label

ANON_ID_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]{1,11}$")
VALID_SPLITS = ("train", "val", "test")


def validate_anonymous_participant_id(participant_id: str) -> str:
    """Enforce anonymous code IDs (e.g., P01, SIGNER_02); reject names, emails, or phone numbers."""
    pid = participant_id.strip()
    if not ANON_ID_PATTERN.match(pid):
        raise ValueError(
            f"Participant ID {participant_id!r} must be an anonymous uppercase code (e.g. 'P01', 'SIGNER_02') "
            "with no spaces, personal names, emails, or raw phone numbers."
        )
    return pid


def _parse_lines_to_arrays(
    lines: Iterable[str],
    *,
    protocol_mode: ProtocolMode | None = None,
    firmware_config: FirmwareConfig | None = None,
    genuine: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], dict[str, Any]]:
    raw_cache: list[str] = []
    accepted_raw_lines: list[str] = []
    ts_list: list[int] = []
    val_list: list[tuple[float, ...]] = []
    error_counts: Counter[str] = Counter()
    status_count = 0
    duplicate_count = 0
    missing_seq_count = 0
    ooo_seq_count = 0
    prev_seq: int | None = None

    for line in lines:
        raw_cache.append(line)
        parsed = parse_firmware_line(line, config=firmware_config, protocol_mode=protocol_mode)
        if parsed.kind == "ignore":
            continue
        if parsed.kind == "status":
            status_count += 1
            if ts_list or "not_ready" in parsed.status_msg.status.lower().replace(" ", "_"):
                raise ValueError("Firmware status interrupted capture. Repeat after the sensors are ready.")
            continue
        if parsed.kind != "sensor" or parsed.packet is None:
            if parsed.error in {"protocol_mismatch", "mixed_format", "unsupported_protocol"}:
                raise ValueError(f"Incompatible packet during capture: {parsed.error}")
            if parsed.error:
                error_counts[parsed.error] += 1
            continue
        pkt = parsed.packet
        if genuine and pkt.simulated:
            raise ProvenanceError("Simulated packet in a genuine recording.")
        if pkt.sequence is not None:
            if prev_seq is not None:
                if pkt.sequence == prev_seq:
                    duplicate_count += 1
                    continue
                if RollingSensorBuffer.is_uint32_wrap(prev_seq, pkt.sequence, margin=1000):
                    wrapped_delta = (pkt.sequence - prev_seq) & 0xFFFFFFFF
                    if wrapped_delta > 1:
                        missing_seq_count += wrapped_delta - 1
                elif pkt.sequence > prev_seq:
                    if pkt.sequence - prev_seq > 1:
                        missing_seq_count += pkt.sequence - prev_seq - 1
                else:
                    if pkt.sequence == 0 and pkt.timestamp_ms < ts_list[-1] and pkt.timestamp_ms <= 20:
                        raise ValueError("Device restarted during capture. Repeat this trial.")
                    if prev_seq - pkt.sequence <= 50:
                        ooo_seq_count += 1
                        continue
                    raise ValueError("Device sequence restarted during capture.")
            prev_seq = pkt.sequence
        if ts_list and pkt.timestamp_ms <= ts_list[-1]:
            raise ValueError("Device clock restarted or reordered during capture. Repeat this trial.")
        ts_list.append(pkt.timestamp_ms)
        val_list.append(pkt.values)
        accepted_raw_lines.append(line)

    stats = {
        "status_count": status_count,
        "error_count": int(sum(error_counts.values())),
        "error_breakdown": dict(error_counts),
        "duplicate_count": duplicate_count,
        "missing_seq_count": missing_seq_count,
        "ooo_seq_count": ooo_seq_count,
    }
    if not ts_list:
        return np.empty((0,), dtype=np.int64), np.empty((0, 11), dtype=np.float64), raw_cache, accepted_raw_lines, stats
    return np.asarray(ts_list, dtype=np.int64), np.asarray(val_list, dtype=np.float64), raw_cache, accepted_raw_lines, stats


class CollectorEngine:
    """UI-agnostic recording, consent, calibration, validation, and session manager."""

    def __init__(
        self,
        *,
        data_root: Path = REPO_ROOT / "data",
        mode: Literal["simulated", "genuine_isl_glove"] = "genuine_isl_glove",
        labels_path: Path = DEFAULT_LABELS_PATH,
    ) -> None:
        self.data_root = data_root
        self.mode = validate_data_source(mode)
        self.labels_cfg = load_labels_config(labels_path)
        self.participant_id: str | None = None
        self.consent_recorded: bool = False
        self.calibration: CalibrationProfile | None = None
        self.calibration_path: Path | None = None
        self._staged: dict[str, Any] | None = None
        self._sim = VirtualGloveSimulator(seed=42)

    @property
    def target_subdir(self) -> Path:
        return self.data_root / ("simulated" if self.mode == "simulated" else "raw")

    def record_consent(self, participant_id: str, *, consented: bool, handedness: str = "right") -> dict[str, Any]:
        pid = validate_anonymous_participant_id(participant_id)
        if not consented or pid != self.participant_id:
            self.invalidate_calibration()
        if not consented:
            self.consent_recorded = False
            raise ProvenanceError("Explicit participant consent is required before recording.")
        self.participant_id = pid
        self.consent_recorded = True
        log_path = self.target_subdir / "consent_log.json"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        existing: list[dict[str, Any]] = []
        if log_path.is_file():
            try:
                existing = json.loads(log_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                existing = []
        entry = {
            "participant_id": pid,
            "consent_recorded": True,
            "handedness": handedness,
            "data_source": self.mode,
            "recorded_utc": datetime.now(timezone.utc).isoformat(),
        }
        existing.append(entry)
        log_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        return entry

    def invalidate_calibration(self) -> None:
        self.calibration = None
        self.calibration_path = None
        self.discard_staged_trial()

    def _require_ready(self) -> str:
        if not self.consent_recorded or self.participant_id is None:
            raise ProvenanceError("Participant consent and anonymous ID must be recorded first.")
        return self.participant_id

    def calibrate_from_streams(
        self,
        open_lines: Iterable[str],
        fist_lines: Iterable[str],
        rest_lines: Iterable[str],
        *,
        session_id: str,
        input_scale_mode: InputScaleMode | None = None,
        protocol_mode: ProtocolMode | None = None,
        glove_id: str = "unverified",
        adc_attenuation: str = "unverified",
    ) -> Path:
        pid = self._require_ready()
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session_id):
            raise ValueError("Use an alphanumeric session ID.")
        resolved_scale: InputScaleMode = (
            protocol_mode_to_scale(protocol_mode) if protocol_mode is not None else input_scale_mode or "firmware_0_1"
        )
        self.invalidate_calibration()
        if input_scale_mode is not None and input_scale_mode != resolved_scale:
            raise CalibrationError("Calibration protocol and input scale disagree.")
        pose_values = []
        last_ts = None
        for stream in (open_lines, fist_lines, rest_lines):
            ts, values, _, _, stats = _parse_lines_to_arrays(
                stream, protocol_mode=protocol_mode or resolved_scale, genuine=self.mode == "genuine_isl_glove"
            )
            if protocol_mode == "firmware_v1_raw" and len(ts):
                if last_ts is not None and (ts[0] <= last_ts or stats["status_count"]):
                    raise CalibrationError("Device restarted between calibration poses.")
                last_ts = ts[-1]
            pose_values.append(values)
        open_vals, fist_vals, rest_vals = pose_values
        prof = CalibrationProfile.from_recordings(
            open_samples=open_vals,
            fist_samples=fist_vals,
            rest_samples=rest_vals,
            input_scale_mode=resolved_scale,
            data_source=self.mode,
            protocol_mode=protocol_mode or resolved_scale,
            glove_id=glove_id.strip() or "unverified",
            adc_attenuation=adc_attenuation,
            participant_id=pid,
            session_id=session_id,
        )
        cal_path = self.data_root / "calibration" / self.mode / f"{pid}_{session_id}.json"
        if cal_path.exists():
            old = CalibrationProfile.load(cal_path)
            if (old.glove_id, old.protocol_mode, old.adc_attenuation, old.participant_id, old.session_id) != (
                    prof.glove_id, prof.protocol_mode, prof.adc_attenuation, pid, session_id):
                raise CalibrationError("Incompatible existing calibration. Use a new session ID.")
        prof.save(cal_path)
        self.calibration = prof
        self.calibration_path = cal_path
        return cal_path

    def validate_gesture_for_mode(self, gesture: str) -> str:
        if self.mode == "simulated":
            return validate_sim_label(gesture)
        valid = set(self.labels_cfg.phase_vocabulary("E"))
        if gesture not in valid:
            raise ValueError(f"Unknown ISL gesture {gesture!r}; must be defined in labels.json.")
        return gesture

    def stage_trial_from_lines(
        self,
        lines: Iterable[str],
        *,
        gesture: str,
        session_id: str,
        split: str = "train",
        input_scale_mode: InputScaleMode | None = None,
        protocol_mode: ProtocolMode | None = None,
        glove_id: str = "unverified",
        adc_attenuation: str = "unverified",
    ) -> dict[str, Any]:
        pid = self._require_ready()
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", session_id):
            raise ValueError("Use an alphanumeric session ID.")
        self.discard_staged_trial()
        if split == "test" and "pilot" in session_id.lower():
            raise ProvenanceError("Pilot sessions cannot enter the final test split.")
        if protocol_mode is not None and protocol_mode not in VALID_PROTOCOL_MODES:
            raise ValueError(f"Unknown protocol_mode={protocol_mode!r}; expected one of {VALID_PROTOCOL_MODES}.")
        if self.calibration is not None:
            if self.calibration.glove_id != glove_id.strip() or self.calibration.adc_attenuation != adc_attenuation:
                raise CalibrationError("Calibration glove ID or ADC attenuation mismatch.")
            resolved_scale: InputScaleMode = self.calibration.input_scale_mode
            if input_scale_mode is not None and input_scale_mode != resolved_scale:
                raise CalibrationError(
                    f"Input scale {input_scale_mode!r} does not match active calibration {resolved_scale!r}."
                )
            if protocol_mode is not None and protocol_mode_to_scale(protocol_mode) != resolved_scale:
                raise CalibrationError(
                    f"Protocol {protocol_mode!r} does not match active calibration {resolved_scale!r}."
                )
            if (
                protocol_mode is not None
                and self.calibration.protocol_mode in VALID_PROTOCOL_MODES
                and self.calibration.protocol_mode != protocol_mode
            ):
                raise CalibrationError(
                    f"Protocol {protocol_mode!r} does not match calibration protocol {self.calibration.protocol_mode!r}."
                )
            resolved_protocol: ProtocolMode = protocol_mode or (
                self.calibration.protocol_mode
                if self.calibration.protocol_mode in VALID_PROTOCOL_MODES
                else resolved_scale  # type: ignore[assignment]
            )
        else:
            if protocol_mode is not None:
                resolved_protocol = protocol_mode
                resolved_scale = protocol_mode_to_scale(protocol_mode)
            else:
                resolved_scale = input_scale_mode or "firmware_0_1"
                resolved_protocol = resolved_scale  # type: ignore[assignment]
        if resolved_scale not in ("firmware_0_1", "raw_adc"):
            raise ValueError(f"Unknown input_scale_mode={resolved_scale!r}.")
        if self.mode == "genuine_isl_glove" and (self.calibration is None
                or self.calibration.session_id != session_id or self.calibration.participant_id != pid
                or self.calibration.data_source != self.mode):
            raise ProvenanceError("Run Guided Calibration for this participant and session before recording.")
        self.validate_gesture_for_mode(gesture)
        if split not in VALID_SPLITS:
            raise ValueError(f"Invalid split {split!r}; expected one of {VALID_SPLITS}")

        fw_cfg = FirmwareConfig(protocol_mode=resolved_protocol, adc_attenuation=adc_attenuation)
        ts, raw_vals, raw_lines, accepted_raw_lines, parse_stats = _parse_lines_to_arrays(
            lines, protocol_mode=resolved_protocol, genuine=self.mode == "genuine_isl_glove"
        )
        diag = analyze_sensor_stream(
            raw_lines,
            calibration=self.calibration,
            movement_expected=False,
            firmware_config=fw_cfg,
            input_scale_mode=resolved_scale,
            protocol_mode=resolved_protocol,
        )
        if len(ts) < 20:
            raise ValueError(f"Captured too few valid samples ({len(ts)}).")

        if np.any(np.diff(ts) <= 0):
            raise ValueError("Device clock restarted or reordered during capture. Repeat this trial.")
        cal_vals = (
            self.calibration.apply_array(raw_vals, already_calibrated=False)
            if self.calibration is not None
            else raw_vals
        )
        duration_ms = int(ts[-1] - ts[0])
        expected_packets = max(1, int(round((duration_ms / 1000.0) * TARGET_SAMPLE_RATE_HZ)) + 1)
        reasons = list(diag["warnings"])
        if diag["saturated_channels"]:
            reasons.append(f"saturated channels: {', '.join(diag['saturated_channels'])}")
        if duration_ms < 450:
            reasons.append(f"duration {duration_ms} ms < 450 ms minimum")
        quality = {
            "valid": diag["overall_status"] != "FAIL" and duration_ms >= 450,
            "overall_status": diag["overall_status"],
            "protocol_mode": resolved_protocol,
            "input_scale_mode": resolved_scale,
            "actual_hz": diag["actual_hz"],
            "n_samples": int(len(ts)),
            "expected_packets": expected_packets,
            "duration_ms": duration_ms,
            "packet_errors": diag["packet_errors"],
            "missing_sequence_count": diag.get("missing_sequence_count", parse_stats["missing_seq_count"]),
            "duplicate_sequence_count": diag.get("duplicate_sequence_count", parse_stats["duplicate_count"]),
            "timestamp_gaps": diag["timestamp_gaps"],
            "saturated_channels": diag["saturated_channels"],
            "warnings": diag["warnings"],
            "reasons": reasons,
        }
        self._staged = {
            "participant_id": pid,
            "glove_id": glove_id.strip() or (self.calibration.glove_id if self.calibration else "unverified"),
            "gesture": gesture,
            "session_id": session_id,
            "split": split,
            "timestamps_ms": ts,
            "values": cal_vals,
            "raw_jsonl_lines": accepted_raw_lines,
            "firmware_config": fw_cfg,
            "expected_packet_count": expected_packets,
            "missing_packet_count": int(diag.get("missing_sequence_count", 0) or diag.get("estimated_missing_samples", 0)),
            "malformed_packet_count": int(diag["packet_errors"]),
            "duplicate_packet_count": int(diag.get("duplicate_sequence_count", parse_stats["duplicate_count"])),
            "calibrated": self.calibration is not None,
            "calibration_file": str(self.calibration_path.name) if self.calibration_path else None,
            "calibration_params": self.calibration.to_dict() if self.calibration is not None else None,
            "quality": quality,
        }
        return self._staged

    def stage_simulated_trial(
        self,
        gesture: str,
        *,
        session_id: str,
        split: str = "train",
        duration_ms: int = 2500,
        protocol_mode: ProtocolMode = "firmware_0_1",
    ) -> dict[str, Any]:
        if self.mode != "simulated":
            raise ProvenanceError("Simulated streams require simulated collection mode.")
        lines = list(self._sim.stream_trial(gesture, duration_ms=duration_ms, protocol_mode=protocol_mode))
        return self.stage_trial_from_lines(
            lines,
            gesture=gesture,
            session_id=session_id,
            split=split,
            protocol_mode=protocol_mode,
        )

    def discard_staged_trial(self) -> None:
        self._staged = None

    def next_trial_id(self, session_id: str, participant_id: str, gesture: str) -> str:
        folder = self.target_subdir / session_id / participant_id / gesture
        existing = sorted(folder.glob("*.csv")) if folder.is_dir() else []
        idx = len(existing) + 1
        while (folder / f"{session_id}_{participant_id}_{gesture}_{idx:03d}.csv").exists():
            idx += 1
        return f"{session_id}_{participant_id}_{gesture}_{idx:03d}"

    def save_staged_trial(self, *, allow_warn: bool = True) -> tuple[Path, Path]:
        if self._staged is None:
            raise RuntimeError("No staged trial to save.")
        st = self._staged
        if not st["quality"]["valid"] or (st["quality"]["overall_status"] == "WARN" and not allow_warn):
            raise ValueError(f"Refusing to save failed trial: {st['quality']}")
        trial_id = self.next_trial_id(st["session_id"], st["participant_id"], st["gesture"])
        out_dir = self.target_subdir / st["session_id"] / st["participant_id"] / st["gesture"]
        fw_meta = st["firmware_config"].to_metadata()
        csv_p, meta_p = save_trial_files(
            out_dir,
            trial_id=trial_id,
            gesture=st["gesture"],
            timestamps_ms=st["timestamps_ms"],
            values=st["values"],
            data_source=self.mode,
            participant_id=st["participant_id"],
            session_id=st["session_id"],
            split=st["split"],
            consent_recorded=True,
            calibrated=st["calibrated"],
            raw_jsonl_lines=st.get("raw_jsonl_lines"),
            extra_meta={
                "glove_id": st["glove_id"],
                "sampling_rate_hz": TARGET_SAMPLE_RATE_HZ,
                "expected_packet_count": st["expected_packet_count"],
                "missing_packet_count": st["missing_packet_count"],
                "malformed_packet_count": st["malformed_packet_count"],
                "duplicate_packet_count": st["duplicate_packet_count"],
                **fw_meta,
                "calibration_file": st["calibration_file"],
                "calibration_params": st["calibration_params"],
                "quality": st["quality"],
            },
        )
        self._staged = None
        return csv_p, meta_p

    def progress_summary(self, *, phase: str = "C") -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "val": 0, "test": 0})
        if self.mode == "genuine_isl_glove":
            for g in self.labels_cfg.phase_vocabulary(phase):
                _ = counts[g]
        if not self.target_subdir.is_dir():
            return dict(counts)
        for meta_file in self.target_subdir.rglob("*.meta.json"):
            try:
                m = json.loads(meta_file.read_text(encoding="utf-8"))
                g = str(m["gesture"])
                sp = str(m.get("split", "train"))
                if sp in counts[g]:
                    counts[g][sp] += 1
            except (OSError, KeyError, json.JSONDecodeError):
                continue
        return dict(counts)

    def dataset_quality_summary(self, *, phase: str = "C") -> dict[str, Any]:
        total = 0
        warn_count = 0
        breakdown = {"PASS": 0, "WARN": 0, "FAIL": 0, "missing_metadata": 0}
        sessions: set[str] = set()
        participants: set[str] = set()
        if self.target_subdir.is_dir():
            for meta_file in self.target_subdir.rglob("*.meta.json"):
                try:
                    m = json.loads(meta_file.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                total += 1
                sessions.add(str(m.get("session_id", "")))
                participants.add(str(m.get("participant_id", "")))
                q = m.get("quality")
                status = q.get("overall_status") if isinstance(q, dict) else None
                if status in ("PASS", "WARN", "FAIL"):
                    breakdown[status] += 1
                else:
                    breakdown["missing_metadata"] += 1
                if status != "PASS":
                    warn_count += 1
        return {
            "data_source": self.mode,
            "total_trials": total,
            "warn_or_flagged_trials": warn_count,
            "quality_breakdown": breakdown,
            "sessions": sorted(s for s in sessions if s),
            "participants": sorted(p for p in participants if p),
            "per_gesture_splits": self.progress_summary(phase=phase),
        }


def _available_com_ports(default_port: str) -> list[str]:
    ports: list[str] = []
    try:
        from serial.tools import list_ports  # type: ignore[import-untyped]

        ports = [p.device for p in list_ports.comports() if getattr(p, "device", None)]
    except Exception:
        ports = []
    if default_port and default_port not in ports:
        ports.append(default_port)
    return ports or [default_port]


def run_tkinter_dashboard(
    *,
    data_root: Path = REPO_ROOT / "data",
    models_root: Path = REPO_ROOT / "models",
    default_port: str = "COM5",
) -> None:
    """Lightweight offline Tkinter Studio sharing CollectorEngine (zero web/DB dependencies)."""
    import gc
    import os
    import tkinter as tk
    from tkinter import messagebox, ttk

    tcl_root = Path(sys.base_prefix) / "tcl"
    if (tcl_root / "tcl8.6").is_dir():
        os.environ.setdefault("TCL_LIBRARY", str(tcl_root / "tcl8.6"))
    if (tcl_root / "tk8.6").is_dir():
        os.environ.setdefault("TK_LIBRARY", str(tcl_root / "tk8.6"))

    try:
        root = tk.Tk()
    except tk.TclError:
        gc.collect()
        time.sleep(0.05)
        root = tk.Tk()
    root.title("SignBridge AI — Member 03 ISL Data Collection & Live Test Studio")
    root.geometry("1040x780")

    mode_var = tk.StringVar(value="simulated")
    port_var = tk.StringVar(value=default_port)
    pid_var = tk.StringVar(value="P01")
    glove_var = tk.StringVar(value="G01")
    consent_var = tk.BooleanVar(value=False)
    session_var = tk.StringVar(value="S1_train")
    split_var = tk.StringVar(value="train")
    phase_var = tk.StringVar(value="A")
    gesture_var = tk.StringVar(value="SIM_WORD_01")
    duration_var = tk.IntVar(value=2500)
    model_ver_var = tk.StringVar(value="latest")
    status_var = tk.StringVar(value="Ready. Record consent to enable calibration & capture.")
    cue_var = tk.StringVar(value="Mode: SIMULATED (SIM_ namespace — software testing only)")

    from ml.predict import SignBridgePredictor
    from ml.registry import ModelRegistry

    labels_cfg = load_labels_config()
    state: dict[str, Any] = {"engine": CollectorEngine(data_root=data_root, mode="simulated")}

    state.update(
        feed=None,
        connected=False,
        capture=None,
        sim_iter=iter(()),
        job=None,
        timer=None,
        countdown=None,
        sim_tick=time.monotonic(),
        last_sim_ts=0,
        sim_seq=0,
        unavailable_models={},
        stream_active=False,
        display_paused=False,
        calibrating=False,
        closing=False,
        pkt_count=0,
        err_count=0,
        status_count=0,
        missing_seq_count=0,
        last_seq=None,
        last_ts=None,
        hz_ts=deque(maxlen=60),
    )
    link_var = tk.StringVar(value="Simulation stopped")
    monitor_var = tk.StringVar(value="Stopped")
    calibration_var = tk.StringVar(value="Calibration pending")
    protocol_var = tk.StringVar(value="firmware_v1_raw")
    scale_var = tk.StringVar(value="raw_adc")
    units_var = tk.StringVar(
        value="Units: Flex 12-bit ADC [0..4095] | IMU Raw int16 (±2g, ±250dps) -> SI (m/s^2, rad/s)"
    )
    health_var = tk.StringVar(
        value="Rate: -- Hz | Pkts: 0 | Err: 0 | MissSeq: 0 | Seq: -- | Ts: -- | IMU: Raw->SI"
    )

    top = ttk.LabelFrame(root, text="1. Mode, Serial Port & Participant Consent", padding=8)
    top.pack(fill="x", padx=10, pady=5)

    def _protocol_units_text(proto: str) -> str:
        if proto == "firmware_v1_raw":
            return "Units: Flex 12-bit ADC [0..4095] | IMU Raw int16 (±2g, ±250dps) -> SI (m/s^2, rad/s)"
        if proto == "raw_adc":
            return "Units: Flex 12-bit ADC [0..4095] | IMU Converted SI (m/s^2, rad/s)"
        return "Units: Flex Normalized [0..1] | IMU Converted SI (m/s^2, rad/s)"

    def _reset_health_counters() -> None:
        state["pkt_count"] = 0
        state["err_count"] = 0
        state["status_count"] = 0
        state["missing_seq_count"] = 0
        state["last_seq"] = None
        state["last_ts"] = None
        state["hz_ts"].clear()
        imu_tag = "Raw->SI" if protocol_var.get() == "firmware_v1_raw" else "Converted SI"
        health_var.set(f"Rate: -- Hz | Pkts: 0 | Err: 0 | MissSeq: 0 | Seq: -- | Ts: -- | IMU: {imu_tag}")

    def _set_config_lock(locked: bool) -> None:
        cb_state = "disabled" if locked else "readonly"
        entry_state = "disabled" if locked else "normal"
        for w in (mode_cb, protocol_cb, phase_cb, split_cb, gesture_cb):
            w.configure(state=cb_state)
        port_cb.configure(state="disabled" if locked else "normal")
        for w in (pid_entry, consent_chk, session_entry, glove_entry, refresh_ports_btn):
            w.configure(state=entry_state)

    def refresh_ports() -> None:
        port_cb["values"] = _available_com_ports(port_var.get())

    def refresh_gesture_choices(*_: Any) -> None:
        if active_operation() is not None:
            return
        m = mode_var.get()
        if state["engine"].mode != m:
            release()
            consent_var.set(False)
            state["engine"] = CollectorEngine(data_root=data_root, mode=m)
            invalidate()
            link_var.set("Simulation stopped" if m == "simulated" else "USB released")
            update_monitor_status()
            status_var.set(f"Mode switched to {m}. Confirm consent and calibrate.")
        cancel_capture()
        state["engine"].discard_staged_trial()
        if m == "simulated":
            count = len(labels_cfg.phase_words(phase_var.get()))
            choices = [f"SIM_WORD_{i:02}" for i in range(1, count + 1)] + ["IDLE", "OTHER"]
        else:
            choices = labels_cfg.phase_vocabulary(phase_var.get())
        gesture_cb["values"] = choices
        if gesture_var.get() not in choices:
            gesture_var.set(choices[0])
        update_cue()
        refresh_models()
        refresh_progress()

    def update_cue(*_: Any) -> None:
        g = gesture_var.get()
        signs = labels_cfg.raw.get("signs", {})
        if g in signs:
            s = signs[g]
            cue_var.set(f"ISLRTC '{s['islrtc_lookup_term']}' -> '{s['text']}': {s['expected_cues']}")
        else:
            cue_var.set(f"Gesture: {g} ({mode_var.get()})")

    ttk.Label(top, text="Source:").grid(row=0, column=0, sticky="w")
    mode_cb = ttk.Combobox(
        top, textvariable=mode_var, values=["simulated", "genuine_isl_glove"], width=18, state="readonly"
    )
    mode_cb.grid(row=0, column=1, padx=4)
    mode_cb.bind("<<ComboboxSelected>>", refresh_gesture_choices)

    ttk.Label(top, text="COM Port:").grid(row=0, column=2, padx=4)
    port_cb = ttk.Combobox(top, textvariable=port_var, values=_available_com_ports(default_port), width=10)
    port_cb.grid(row=0, column=3, padx=2)
    refresh_ports_btn = ttk.Button(top, text="Refresh Ports", command=refresh_ports)
    refresh_ports_btn.grid(row=0, column=4, padx=2)

    ttk.Label(top, text="Anon ID:").grid(row=0, column=5, padx=4)
    pid_entry = ttk.Entry(top, textvariable=pid_var, width=9)
    pid_entry.grid(row=0, column=6, padx=4)
    consent_chk = ttk.Checkbutton(top, text="Participant Consented (Anonymous)", variable=consent_var)
    consent_chk.grid(row=0, column=7, padx=4)

    def apply_consent() -> None:
        try:
            state["engine"].record_consent(pid_var.get(), consented=consent_var.get())
            status_var.set(f"Consent recorded for {pid_var.get()} ({mode_var.get()}).")
        except Exception as exc:
            messagebox.showerror("Consent Error", str(exc))

    ttk.Button(top, text="Confirm Consent", command=apply_consent).grid(row=0, column=8, padx=4)

    cfg_frame = ttk.LabelFrame(root, text="2. Session, Protocol, Incremental Phase & Gesture Reference", padding=8)
    cfg_frame.pack(fill="x", padx=10, pady=5)

    ttk.Label(cfg_frame, text="Phase:").grid(row=0, column=0)
    phase_cb = ttk.Combobox(cfg_frame, textvariable=phase_var, values=["A", "B", "C", "D", "E"], width=5, state="readonly")
    phase_cb.grid(row=0, column=1, padx=4)
    phase_cb.bind("<<ComboboxSelected>>", refresh_gesture_choices)

    ttk.Label(cfg_frame, text="Session ID:").grid(row=0, column=2)
    session_entry = ttk.Entry(cfg_frame, textvariable=session_var, width=13)
    session_entry.grid(row=0, column=3, padx=4)

    ttk.Label(cfg_frame, text="Split:").grid(row=0, column=4)
    split_cb = ttk.Combobox(cfg_frame, textvariable=split_var, values=list(VALID_SPLITS), width=7, state="readonly")
    split_cb.grid(row=0, column=5, padx=4)

    ttk.Label(cfg_frame, text="Gesture:").grid(row=0, column=6)
    gesture_cb = ttk.Combobox(cfg_frame, textvariable=gesture_var, width=16, state="readonly")
    gesture_cb.grid(row=0, column=7, padx=4)
    gesture_cb.bind("<<ComboboxSelected>>", update_cue)

    ttk.Label(cfg_frame, text="Glove ID:").grid(row=0, column=8)
    glove_entry = ttk.Entry(cfg_frame, textvariable=glove_var, width=8)
    glove_entry.grid(row=0, column=9, padx=4)

    ttk.Label(cfg_frame, textvariable=cue_var, foreground="#1a5276", wraplength=980).grid(
        row=1, column=0, columnspan=10, sticky="w", pady=(6, 0)
    )

    # 11-channel readout panel
    ch_frame = ttk.LabelFrame(root, text="3. Live / Latest 11-Channel Sensor Snapshot & Health", padding=8)
    ch_frame.pack(fill="x", padx=10, pady=5)
    ch_vars = {ch: tk.StringVar(value="--") for ch in ALL_CHANNELS}
    for idx, ch in enumerate(ALL_CHANNELS):
        r, c = divmod(idx, 6)
        ttk.Label(ch_frame, text=f"{ch}:").grid(row=r, column=c * 2, sticky="e", padx=3)
        ttk.Label(ch_frame, textvariable=ch_vars[ch], width=8, relief="sunken").grid(
            row=r, column=c * 2 + 1, sticky="w", padx=3, pady=2
        )

    def update_monitor_status() -> None:
        if mode_var.get() != "simulated" and not state["connected"]:
            monitor_var.set("Disconnected")
        elif not state["stream_active"]:
            monitor_var.set("Stopped")
        elif state["display_paused"]:
            monitor_var.set("Paused")
        else:
            monitor_var.set("Running")

    def active_operation() -> str | None:
        if state["calibrating"]:
            return "calibration"
        if state["countdown"] is not None or state["capture"] is not None:
            return "recording"
        return None

    def confirm_interrupt_if_busy(action_label: str) -> bool:
        op = active_operation()
        if op is None:
            return True
        return bool(
            messagebox.askokcancel(
                action_label,
                f"Active {op} is in progress. {action_label} and cancel {op}?",
            )
        )

    def restore_capture_monitor():
        if state.pop("capture_started_monitor", False):
            state["stream_active"] = False
            state["sim_iter"] = iter(())
            if mode_var.get() == "simulated":
                link_var.set("Simulation stopped")
            update_monitor_status()

    def cancel_capture():
        restore_capture_monitor()
        state["calibrating"] = False
        if state["countdown"] is not None:
            try:
                root.after_cancel(state["countdown"])
            except tk.TclError:
                pass
            status_var.set("Countdown cancelled. Ready to repeat.")
            state["countdown"] = None
        if state["capture"] is not None:
            state["capture"] = None
            status_var.set("Capture cancelled. Ready to repeat.")
        _set_config_lock(False)

    def invalidate(*_):
        if active_operation() is not None:
            return
        cancel_capture()
        state["engine"].invalidate_calibration()
        calibration_var.set("Calibration pending")

    def identity_changed(*_):
        if active_operation() is not None:
            return
        invalidate()
        state["engine"].consent_recorded = False

    def protocol_changed(*_: Any) -> None:
        if active_operation() is not None:
            return
        proto = protocol_var.get()
        scale_var.set(protocol_mode_to_scale(proto))
        units_var.set(_protocol_units_text(proto))
        state["sim_iter"] = iter(())
        _reset_health_counters()
        invalidate()

    def release():
        cancel_capture()
        if state["feed"] is not None:
            state["feed"].close()
            state["feed"] = None
            invalidate()
        state["connected"] = False
        state["stream_active"] = False
        state["display_paused"] = False
        state["sim_iter"] = iter(())
        link_var.set("Simulation stopped" if mode_var.get() == "simulated" else "USB released")
        for var in ch_vars.values():
            var.set("--")
        _reset_health_counters()
        update_monitor_status()

    def release_port():
        if not confirm_interrupt_if_busy("Release COM Port"):
            return
        release()

    def ensure_stream_active() -> None:
        if mode_var.get() == "simulated":
            if not state["stream_active"]:
                state["stream_active"] = True
                state["sim_tick"] = time.monotonic()
                link_var.set("Simulation running")
                update_monitor_status()
            return
        if state["feed"] is None or not state["connected"]:
            raise ValueError("Connect the glove COM port first.")
        state["stream_active"] = True
        update_monitor_status()

    def start_monitoring() -> None:
        state["capture_started_monitor"] = False
        if mode_var.get() == "simulated":
            state["stream_active"] = True
            state["display_paused"] = False
            state["sim_tick"] = time.monotonic()
            link_var.set("Simulation running")
            update_monitor_status()
            status_var.set(f"Monitoring running (simulated, {protocol_var.get()}).")
            return
        state["stream_active"] = True
        state["display_paused"] = False
        if state["feed"] is None or not state["feed"].thread.is_alive():
            connect()
        update_monitor_status()
        status_var.set("Monitoring running." if state["connected"] else "Connecting to glove COM port...")

    def pause_monitoring() -> None:
        if not state["stream_active"] or (mode_var.get() != "simulated" and not state["connected"]):
            status_var.set("Monitoring is not running.")
            return
        state["capture_started_monitor"] = False
        state["display_paused"] = True
        update_monitor_status()
        status_var.set(
            "Monitoring paused (display frozen; active capture continues)."
            if active_operation()
            else "Monitoring paused (display frozen)."
        )

    def stop_monitoring() -> None:
        if not confirm_interrupt_if_busy("Stop Monitoring"):
            return
        cancel_capture()
        state["stream_active"] = False
        state["display_paused"] = False
        state["sim_iter"] = iter(())
        if mode_var.get() == "simulated":
            link_var.set("Simulation stopped")
        update_monitor_status()
        status_var.set("Monitoring stopped.")

    def connect():
        if mode_var.get() == "simulated":
            start_monitoring()
            return
        if state["feed"] is not None:
            if state["feed"].thread.is_alive():
                state["stream_active"] = True
                state["display_paused"] = False
                update_monitor_status()
                return
            state["feed"].close()
            state["feed"] = None
        state["stream_active"] = True
        state["display_paused"] = False
        link_var.set("Connecting...")
        _reset_health_counters()
        state["feed"] = SerialFeed(port_var.get()).__enter__()
        update_monitor_status()

    def capture(duration, done, pose=None, on_line=None):
        if not 500 <= duration <= 10000:
            raise ValueError("Choose a capture duration between 500 and 10000 ms.")
        ensure_stream_active()
        _set_config_lock(True)
        state["capture"] = dict(end=time.monotonic()+duration/1000, done=done, lines=[], pose=pose, on_line=on_line)
        state["sim_iter"] = iter(())
        state["sim_tick"] = time.monotonic()

    def sample(line):
        proto = protocol_var.get()
        parsed = parse_firmware_line(line, protocol_mode=proto)
        pkt = parsed.packet if parsed.kind == "sensor" else None
        if parsed.kind == "status":
            state["status_count"] += 1
        elif parsed.kind == "error":
            state["err_count"] += 1
        elif pkt is not None:
            state["pkt_count"] += 1
            if pkt.sequence is not None:
                prev_seq = state["last_seq"]
                if prev_seq is not None and pkt.sequence > prev_seq + 1:
                    state["missing_seq_count"] += pkt.sequence - prev_seq - 1
                state["last_seq"] = pkt.sequence
            state["last_ts"] = pkt.timestamp_ms
            state["hz_ts"].append(pkt.timestamp_ms)

        cap = state["capture"]
        if cap is not None:
            if cap["on_line"] is None:
                cap["lines"].append(line)
            else:
                cap["on_line"](line)
        if not state["display_paused"]:
            if pkt is not None:
                is_raw_flex = scale_var.get() == "raw_adc"
                for idx, (ch, value) in enumerate(zip(ALL_CHANNELS, pkt.values)):
                    ch_vars[ch].set(f"{int(round(value))}" if (idx < 5 and is_raw_flex) else f"{value:.3f}")
            hz_list = state["hz_ts"]
            hz_str = "--"
            if len(hz_list) >= 5:
                diffs = np.diff(np.asarray(hz_list, dtype=np.int64))
                pos = diffs[(diffs > 0) & (diffs <= 250)]
                if len(pos) > 0:
                    med = float(np.median(pos))
                    if med > 0:
                        hz_str = f"{1000.0 / med:.1f}"
            seq_str = str(state["last_seq"]) if state["last_seq"] is not None else "--"
            ts_str = str(state["last_ts"]) if state["last_ts"] is not None else "--"
            imu_tag = "Raw->SI" if proto == "firmware_v1_raw" else "Converted SI"
            health_var.set(
                f"Rate: {hz_str} Hz | Pkts: {state['pkt_count']} | Err: {state['err_count']} "
                f"| MissSeq: {state['missing_seq_count']} | Seq: {seq_str} | Ts: {ts_str} | IMU: {imu_tag}"
            )

    def emit_sim_packet(slot_tick: float) -> None:
        proto = protocol_var.get()
        sim = state["engine"]._sim
        cap = state["capture"]
        if cap and cap["pose"]:
            pose = cap["pose"]
            bend = {"open": 0.0, "fist": 1.0, "rest": 0.16}[pose]
            ts_ms = max(state["last_sim_ts"] + 1, round(slot_tick * 1000) % 2**32)
            state["last_sim_ts"] = ts_ms
            if proto == "firmware_v1_raw":
                adc_val = int(round(sim.ADC_OPEN_BASE + bend * sim.ADC_SPAN))
                line = sim.format_packet_line(
                    ts_ms,
                    [float(adc_val)] * 5 + [0.0, 0.0, 9.80665, 0.01, -0.01, 0.02],
                    protocol_mode="firmware_v1_raw",
                )
            elif proto == "raw_adc":
                adc_val = float(round(sim.ADC_OPEN_BASE + bend * sim.ADC_SPAN))
                line = sim.format_packet_line(
                    ts_ms,
                    [adc_val] * 5 + [0.0, 0.0, 9.81, 0.01, -0.01, 0.02],
                    protocol_mode="raw_adc",
                )
            else:
                line = sim.format_packet_line(
                    ts_ms,
                    [bend] * 5 + [0.0, 0.0, 9.81, 0.01, -0.01, 0.02],
                    protocol_mode="firmware_0_1",
                )
        else:
            line = next(state["sim_iter"], None)
            if line is None:
                state["sim_iter"] = sim.stream_trial(
                    gesture_var.get(), duration_ms=1000, protocol_mode=proto
                )
                line = next(state["sim_iter"])
            parsed = parse_firmware_line(line, protocol_mode=proto)
            if parsed.kind == "sensor" and parsed.packet is not None:
                state["last_sim_ts"] = max(state["last_sim_ts"], parsed.packet.timestamp_ms)
        sample(line)

    def poll():
        if state["closing"]:
            return
        try:
            now = time.monotonic()
            if mode_var.get() == "simulated":
                if state["stream_active"] and now >= state["sim_tick"]:
                    # Bounded catch-up maintains ~50 Hz simulated sampling despite Windows 15.6 ms timer jitter.
                    slots = min(5, int((now - state["sim_tick"]) / 0.02) + 1)
                    if now - state["sim_tick"] > 0.10:
                        state["sim_tick"] = now - (slots - 1) * 0.02
                    for _ in range(slots):
                        slot_tick = state["sim_tick"]
                        state["sim_tick"] += 0.02
                        emit_sim_packet(slot_tick)
            elif state["feed"] is not None:
                while True:
                    try:
                        kind, value = state["feed"].messages.get_nowait()
                    except Empty:
                        break
                    if kind == "line":
                        if state["stream_active"] or state["capture"] is not None:
                            sample(value)
                    else:
                        state["connected"] = value.startswith("connected:") or value.startswith("overrun:")
                        link_var.set(value)
                        update_monitor_status()
                        if not value.startswith("connected:"):
                            cancel_capture()
                            invalidate()
                            status_var.set("Stream interrupted. Check USB and repeat capture.")
            cap = state["capture"]
            if cap and now >= cap["end"]:
                state["capture"] = None
                if not state["calibrating"]:
                    _set_config_lock(False)
                cap["done"](cap["lines"])
            check_training()
        except Exception as exc:
            fail(exc)
        if not state["closing"]:
            state["timer"] = root.after(10, poll)

    def fail(exc):
        cancel_capture()
        update_monitor_status()
        status_var.set(f"Ready to retry. {exc}")
        messagebox.showerror("Studio", str(exc))

    def run_calib():
        try:
            cancel_capture()
            eng = state["engine"]
            eng._require_ready()
            if mode_var.get() != "simulated" and not state["connected"]:
                raise ValueError("Connect the glove COM port first.")
            invalidate()
            ensure_stream_active()
            state["calibrating"] = True
            _set_config_lock(True)
            poses = iter(("open", "fist", "rest"))
            captures = []
            def next_pose(lines=None):
                if lines is not None:
                    captures.append(lines)
                pose = next(poses, None)
                if pose is None:
                    state["calibrating"] = False
                    _set_config_lock(False)
                    path = eng.calibrate_from_streams(
                        *captures,
                        session_id=session_var.get(),
                        protocol_mode=protocol_var.get(),
                        glove_id=glove_var.get(),
                    )
                    calibration_var.set(f"Calibrated: {path.name}")
                    status_var.set("Calibration complete. Ready to record.")
                elif messagebox.askokcancel("Guided Calibration", f"Hold {pose} steady, then click OK for 2.5 seconds."):
                    ensure_stream_active()
                    status_var.set(f"Calibrating {pose}...")
                    capture(2500, next_pose, pose)
                else:
                    state["calibrating"] = False
                    _set_config_lock(False)
                    status_var.set("Calibration cancelled.")
            next_pose()
        except Exception as exc:
            state["calibrating"] = False
            _set_config_lock(False)
            fail(exc)

    def record_once():
        try:
            cancel_capture()
            eng = state["engine"]
            eng._require_ready()
            state["capture_started_monitor"] = not state["stream_active"]
            ensure_stream_active()
            eng.discard_staged_trial()
            duration = duration_var.get()
            gesture, session, split = gesture_var.get(), session_var.get(), split_var.get()
            proto, glove_id = protocol_var.get(), glove_var.get()
            _set_config_lock(True)
            def finish(lines):
                restore_capture_monitor()
                staged = eng.stage_trial_from_lines(
                    lines,
                    gesture=gesture,
                    session_id=session,
                    split=split,
                    protocol_mode=proto,
                    glove_id=glove_id,
                )
                q = staged["quality"]
                reasons = q.get("reasons", [])
                action = (
                    "Click Save Trial, Reject, or Reject & Repeat."
                    if q["valid"]
                    else "Cannot save FAIL trial — click Reject or Reject & Repeat."
                )
                summary_txt.delete("1.0", "end")
                summary_txt.insert(
                    "end",
                    json.dumps({"staged_gesture": gesture, "recommended_action": action, "quality": q}, indent=2),
                )
                suffix = f" ({'; '.join(reasons)})" if reasons else ""
                status_var.set(
                    f"Staged {gesture} | {q['overall_status']} | {q['n_samples']} samples @ {q['actual_hz']} Hz{suffix}"
                )
            def countdown(sec):
                state["countdown"] = None
                if sec:
                    status_var.set(f"Countdown {sec} for {gesture}")
                    state["countdown"] = root.after(1000, countdown, sec-1)
                else:
                    try:
                        status_var.set(f"Recording {gesture}...")
                        capture(duration, finish)
                    except Exception as exc:
                        fail(exc)
            countdown(3)
        except Exception as exc:
            fail(exc)

    ctrl_mon = ttk.Frame(ch_frame)
    ctrl_mon.grid(row=2, column=0, columnspan=12, sticky="ew", pady=(6, 0))
    ttk.Button(ctrl_mon, text="Start Monitoring", command=start_monitoring).pack(side="left", padx=(0, 4))
    ttk.Button(ctrl_mon, text="Pause Monitoring", command=pause_monitoring).pack(side="left", padx=4)
    ttk.Button(ctrl_mon, text="Stop Monitoring", command=stop_monitoring).pack(side="left", padx=4)
    ttk.Label(ctrl_mon, text="Monitor Status:").pack(side="left", padx=(12, 4))
    ttk.Label(ctrl_mon, textvariable=monitor_var, width=14, relief="sunken", anchor="center").pack(side="left", padx=2)
    ttk.Label(ch_frame, textvariable=health_var, foreground="#1f618d").grid(
        row=3, column=0, columnspan=12, sticky="w", pady=(4, 0)
    )

    def save_trial() -> None:
        try:
            csv_p, _ = state["engine"].save_staged_trial()
            status_var.set(f"Saved: {csv_p.name}")
            refresh_progress()
        except Exception as exc:
            messagebox.showerror("Save Error", str(exc))

    def discard():
        cancel_capture()
        state["engine"].discard_staged_trial()
        status_var.set("Trial rejected. Ready to record.")

    def reject_trial() -> None:
        state["engine"].discard_staged_trial()
        record_once()

    ctrl = ttk.LabelFrame(root, text="4. Calibration, Recording & Model Controls", padding=8)
    ctrl.pack(fill="x", padx=10, pady=5)
    ttk.Button(ctrl, text="Guided Calibration", command=run_calib).pack(side="left", padx=4)
    ttk.Button(ctrl, text="Countdown & Record", command=record_once).pack(side="left", padx=4)
    ttk.Button(ctrl, text="Save Trial", command=save_trial).pack(side="left", padx=4)
    ttk.Button(ctrl, text="Reject", command=discard).pack(side="left", padx=4)
    ttk.Button(ctrl, text="Reject & Repeat", command=reject_trial).pack(side="left", padx=4)

    def run_train_subproc() -> None:
        data_dir = state["engine"].target_subdir
        cmd = [
            sys.executable,
            "-m",
            "ml.train",
            "--validation-only",
            "--data",
            str(data_dir),
            "--models-root",
            str(models_root),
            "--phase",
            phase_var.get(),
        ]
        if state["job"] is not None:
            return
        out = TemporaryFile(mode="w+", encoding="utf-8")
        try:
            proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=REPO_ROOT)
        except OSError as exc:
            out.close()
            fail(exc)
            return
        state["job"] = (proc, out)
        status_var.set("Training phase model...")

    def check_training():
        if state["job"] is None:
            return
        proc, out = state["job"]
        if proc.poll() is None:
            return
        state["job"] = None
        out.seek(0)
        output_text = out.read()
        out.close()
        refresh_models()
        busy = active_operation()
        if busy is None:
            if state["engine"]._staged is None:
                summary_txt.delete("1.0", "end")
                summary_txt.insert("end", output_text)
            status_var.set("Training completed." if not proc.returncode else "Training failed. See output.")

    def registry():
        return ModelRegistry(models_root=models_root, track="simulated" if mode_var.get()=="simulated" else "genuine")

    def refresh_models():
        reg = registry()
        if reg.index_path.is_file():
            inspected = reg.inspect_versions()
            usable = [v for v, info in inspected.items() if info["usable"]]
            state["unavailable_models"] = {
                v: {"status": info["status"], "reason": info["reason"]}
                for v, info in inspected.items()
                if not info["usable"]
            }
        else:
            usable = list(reg.list_versions())
            state["unavailable_models"] = {}
        versions = ["latest", *usable]
        model_cb["values"] = versions
        if model_ver_var.get() not in versions:
            model_ver_var.set("latest")

    def run_live_check():
        try:
            cancel_capture()
            eng = state["engine"]
            if eng.mode != "simulated" and eng.calibration is None:
                raise ValueError("Run Guided Calibration for this wearer and session first.")
            pred = SignBridgePredictor.from_registry(registry(), model_ver_var.get(), calibration=eng.calibration)
            active_proto = protocol_var.get()
            if hasattr(pred, "bundle") and isinstance(pred.bundle, dict):
                req = pred.bundle.get("calibration_requirements", {})
                req_proto = req.get("protocol_mode")
                req_scale = req.get("input_scale_mode")
                if req_scale and req_scale != scale_var.get():
                    raise CalibrationError(
                        f"Selected model requires input_scale_mode={req_scale!r}, "
                        f"but Studio protocol {active_proto!r} uses {scale_var.get()!r}."
                    )
                if req_proto in VALID_PROTOCOL_MODES and req_proto != active_proto:
                    raise CalibrationError(
                        f"Selected model requires protocol={req_proto!r}, not {active_proto!r}."
                    )
                if hasattr(pred, "set_protocol_mode"):
                    pred.set_protocol_mode(active_proto)
            summary_txt.delete("1.0", "end")
            summary_txt.insert("end", f"{pred.data_source} | {pred.model_version}\n")
            def live_line(line):
                ev = pred.push_line(line)
                if ev:
                    summary_txt.insert("end", ev.to_json() + "\n")
            def finish(_lines):
                status_var.set(f"Live check complete: {pred.model_version} ({pred.data_source})")
            capture(3000, finish, on_line=live_line)
            status_var.set(f"Checking {pred.model_version} on {pred.data_source} input...")
        except Exception as exc:
            fail(exc)

    ttk.Label(ctrl, text="Model").pack(side="left")
    model_cb = ttk.Combobox(ctrl, textvariable=model_ver_var, width=18, state="readonly", postcommand=refresh_models)
    model_cb.pack(side="left")
    ttk.Button(ctrl, text="Train Phase Model", command=run_train_subproc).pack(side="left", padx=4)
    ttk.Button(ctrl, text="3s Live Predict Check", command=run_live_check).pack(side="left", padx=4)

    prog_frame = ttk.LabelFrame(root, text="5. Per-Word Progress, Dataset Quality & Output", padding=8)
    prog_frame.pack(fill="both", expand=True, padx=10, pady=5)
    summary_txt = tk.Text(prog_frame, height=13, font=("Consolas", 10))
    summary_txt.pack(fill="both", expand=True)

    def refresh_progress() -> None:
        qsum = state["engine"].dataset_quality_summary(phase=phase_var.get())
        if state["unavailable_models"]:
            qsum["unavailable_models"] = state["unavailable_models"]
        summary_txt.delete("1.0", "end")
        summary_txt.insert("end", json.dumps(qsum, indent=2))

    ttk.Label(root, textvariable=status_var, relief="groove", padding=5).pack(fill="x", padx=10, pady=4)
    ttk.Button(top, text="Connect COM Port", command=connect).grid(row=1, column=0, columnspan=2)
    ttk.Button(top, text="Release COM Port", command=release_port).grid(row=1, column=2, columnspan=2)
    ttk.Label(top, textvariable=link_var).grid(row=1, column=4, columnspan=5, sticky="w")
    ttk.Label(cfg_frame, text="Duration (ms)").grid(row=2, column=0)
    ttk.Spinbox(cfg_frame, from_=500, to=10000, increment=100, width=8, textvariable=duration_var).grid(row=2, column=1)
    ttk.Label(cfg_frame, text="Protocol:").grid(row=2, column=2)
    protocol_cb = ttk.Combobox(
        cfg_frame,
        textvariable=protocol_var,
        values=list(VALID_PROTOCOL_MODES),
        state="readonly",
        width=16,
    )
    protocol_cb.grid(row=2, column=3)
    protocol_cb.bind("<<ComboboxSelected>>", protocol_changed)
    ttk.Label(cfg_frame, textvariable=calibration_var).grid(row=2, column=4, columnspan=6, sticky="w")
    ttk.Label(cfg_frame, textvariable=units_var, foreground="#424949").grid(
        row=3, column=0, columnspan=10, sticky="w", pady=(4, 0)
    )
    pid_var.trace_add("write", identity_changed)
    consent_var.trace_add("write", identity_changed)
    session_var.trace_add("write", invalidate)
    glove_var.trace_add("write", invalidate)
    def port_changed(*_):
        if active_operation() is not None:
            return
        release()
        invalidate()
    port_var.trace_add("write", port_changed)
    for var in (split_var, gesture_var):
        var.trace_add("write", lambda *_: cancel_capture() if active_operation() is None else None)

    def cancel_timer(event):
        if event.widget is root:
            state["closing"] = True
            for key in ("timer", "countdown"):
                timer = state[key]
                if timer is not None:
                    try:
                        root.after_cancel(timer)
                    except tk.TclError:
                        pass
                    state[key] = None
    root.bind("<Destroy>", cancel_timer, add="+")
    refresh_gesture_choices()
    poll()
    try:
        root.mainloop()
    finally:
        release_feed = state["feed"]
        if release_feed is not None:
            release_feed.close()
        if state["job"] is not None:
            proc, out = state["job"]
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=5)
            out.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SignBridge Calibrated ISL Data Collector")
    parser.add_argument("--gui", action="store_true", help="Launch offline Tkinter Studio")
    parser.add_argument("--mode", choices=["simulated", "genuine_isl_glove"], default="simulated")
    parser.add_argument("--source", choices=["sim", "serial"], default="sim")
    parser.add_argument("--protocol", choices=list(VALID_PROTOCOL_MODES), default="firmware_v1_raw")
    parser.add_argument("--port", default="COM5")
    parser.add_argument("--baud", type=int, default=BAUD_RATE)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--participant", default="P_SIM01")
    parser.add_argument("--glove", default="G01")
    parser.add_argument("--adc-attenuation", default="unverified")
    parser.add_argument("--consent", action="store_true", help="Confirm explicit participant consent")
    parser.add_argument("--session", default="S1_train")
    parser.add_argument("--split", choices=list(VALID_SPLITS), default="train")
    parser.add_argument("--gesture", default="SIM_WORD_01")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--duration-ms", type=int, default=2500)
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data")
    args = parser.parse_args(argv)

    if args.gui:
        run_tkinter_dashboard(data_root=args.data_root, default_port=args.port)
        return 0

    if (args.mode == "simulated") != (args.source == "sim"):
        parser.error("Pair simulated mode with sim input and genuine_isl_glove with serial.")
    eng = CollectorEngine(data_root=args.data_root, mode=args.mode)  # type: ignore[arg-type]
    eng.record_consent(args.participant, consented=args.consent)
    if args.source == "serial":
        if args.calibration is None:
            parser.error("Supply --calibration for this wearer and session.")
        eng.calibration = CalibrationProfile.load(args.calibration)
        eng.calibration_path = args.calibration
    with SerialFeed(args.port, args.baud) if args.source == "serial" else nullcontext() as feed:
        for idx in range(args.trials):
            if args.source == "serial":
                lines = feed.capture(args.duration_ms / 1000)
                staged = eng.stage_trial_from_lines(
                    lines,
                    gesture=args.gesture,
                    session_id=args.session,
                    split=args.split,
                    protocol_mode=args.protocol,
                    glove_id=args.glove,
                    adc_attenuation=args.adc_attenuation,
                )
            else:
                staged = eng.stage_simulated_trial(
                    args.gesture,
                    session_id=args.session,
                    split=args.split,
                    duration_ms=args.duration_ms,
                    protocol_mode=args.protocol,
                )
            csv_p, _ = eng.save_staged_trial()
            sys.stdout.write(
                f"[{idx + 1}/{args.trials}] Saved {csv_p.name} | quality={staged['quality']['overall_status']}\n"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
