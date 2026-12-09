"""Virtual ESP32 11-channel glove simulator with fault injection, replay, and SIM_ isolation."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Iterator, Sequence

import numpy as np

from ml.firmware_adapter import (
    ADC_MAX_COUNT,
    FirmwareConfig,
    ProtocolMode,
    format_firmware_status_jsonl,
    format_firmware_v1_jsonl,
    invert_si_to_mpu6050_raw,
)
from ml.protocol import (
    ALL_CHANNELS,
    BACKGROUND_LABELS,
    MonotonicEventIdGenerator,
    PredictionEvent,
    SIMULATED_PREFIX,
    TARGET_SAMPLE_RATE_HZ,
    format_sensor_jsonl,
    parse_sensor_line,
)


@dataclass(frozen=True)
class FaultConfig:
    """Configurable hardware/serial faults for testing parser, diagnostics, and inference."""

    jitter_std_ms: float = 1.0
    flex_noise_std: float = 0.012
    accel_noise_std: float = 0.08
    gyro_noise_std: float = 0.02
    drop_prob: float = 0.0
    corrupt_prob: float = 0.0
    duplicate_prob: float = 0.0
    out_of_order_prob: float = 0.0
    emit_startup_status: bool = False
    unsupported_protocol_prob: float = 0.0
    wrong_shape_prob: float = 0.0
    out_of_range_adc_prob: float = 0.0
    disconnect_at_index: int | None = None
    disconnect_gap_ms: int = 450
    reset_at_index: int | None = None
    seq_reset_at_index: int | None = None
    wraparound_at_index: int | None = None
    backwards_at_index: int | None = None
    stuck_channels: dict[int, float] = field(default_factory=dict)
    saturated_channels: dict[int, float] = field(default_factory=dict)


def validate_sim_label(label: str) -> str:
    if label in BACKGROUND_LABELS:
        return label
    if not label.startswith(SIMULATED_PREFIX):
        raise ValueError(
            f"Simulated foreground gestures must use '{SIMULATED_PREFIX}' prefix; got {label!r}."
        )
    return label


def _archetype_params(label: str) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Deterministic class prototype (flex_pose, gravity_vec, motion_freq_hz, is_dynamic)."""
    if label == "IDLE":
        return (
            np.array([0.12, 0.15, 0.16, 0.18, 0.20]),
            np.array([0.1, 0.2, 9.80]),
            0.0,
            False,
        )
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    if label == "OTHER":
        flex = rng.uniform(0.05, 0.55, size=5)
        grav = np.array([rng.uniform(-4.0, 4.0), rng.uniform(-4.0, 4.0), rng.uniform(6.0, 9.5)])
        return flex, grav, 2.2, True

    flex = np.round(rng.uniform(0.05, 0.95, size=5), 3)
    angles = rng.uniform(-1.1, 1.1, size=2)
    gz = 9.81 * np.cos(angles[0]) * np.cos(angles[1])
    gx = 9.81 * np.sin(angles[0])
    gy = 9.81 * np.cos(angles[0]) * np.sin(angles[1])
    grav = np.array([gx, gy, gz])

    if "STATIC" in label:
        is_dyn = False
    elif "DYNAMIC" in label:
        is_dyn = True
    else:
        is_dyn = bool(digest[8] % 2 == 1)
    freq = float(rng.uniform(1.0, 2.6)) if is_dyn else 0.0
    return flex, grav, freq, is_dyn


class VirtualGloveSimulator:
    """Generates synthetic 11-channel ESP32 JSONL packets for software verification only."""

    ADC_OPEN_BASE = 420.0
    ADC_SPAN = 2500.0

    def __init__(
        self,
        *,
        seed: int = 42,
        sample_rate_hz: float = float(TARGET_SAMPLE_RATE_HZ),
        faults: FaultConfig | None = None,
        start_timestamp_ms: int = 1000,
        start_sequence: int = 0,
        protocol_mode: ProtocolMode = "firmware_0_1",
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.sample_rate_hz = float(sample_rate_hz)
        self.faults = faults or FaultConfig()
        self._clock_ms = float(start_timestamp_ms)
        self._seq = int(start_sequence) & 0xFFFFFFFF
        self.protocol_mode: ProtocolMode = protocol_mode

    @classmethod
    def normalized_to_adc(cls, norm_flex: Sequence[float] | np.ndarray) -> list[int]:
        return [
            int(max(0, min(ADC_MAX_COUNT, round(cls.ADC_OPEN_BASE + float(v) * cls.ADC_SPAN))))
            for v in norm_flex
        ]

    def format_packet_line(
        self,
        timestamp_ms: int,
        values: Sequence[float] | np.ndarray,
        *,
        protocol_mode: ProtocolMode | None = None,
        sequence: int | None = None,
    ) -> str:
        mode = protocol_mode or self.protocol_mode
        if mode == "firmware_v1_raw":
            seq = self._seq if sequence is None else int(sequence)
            if sequence is None:
                self._seq = (self._seq + 1) & 0xFFFFFFFF
            flex_raw = [
                int(max(0, min(ADC_MAX_COUNT, round(float(v)))))
                if float(v) > 1.5
                else self.normalized_to_adc([v])[0]
                for v in values[:5]
            ]
            # Preserve exact saturated endpoint when simulated fault requests rail saturation (1.0 or 4095)
            for idx, ch_val in enumerate(values[:5]):
                if idx in self.faults.saturated_channels:
                    sat = self.faults.saturated_channels[idx]
                    flex_raw[idx] = ADC_MAX_COUNT if sat >= 1.0 else 0
                elif idx in self.faults.stuck_channels:
                    st = self.faults.stuck_channels[idx]
                    flex_raw[idx] = int(round(st)) if st > 1.5 else self.normalized_to_adc([st])[0]
            mpu_raw = invert_si_to_mpu6050_raw(values[5:8], values[8:11])
            return format_firmware_v1_jsonl(int(timestamp_ms), seq, flex_raw, mpu_raw, simulated=True)
        if mode == "raw_adc":
            scaled_flex = [
                float(round(float(v))) if float(v) > 1.5 else float(self.normalized_to_adc([v])[0])
                for v in values[:5]
            ]
            for idx in range(5):
                if idx in self.faults.saturated_channels:
                    sat = self.faults.saturated_channels[idx]
                    scaled_flex[idx] = float(ADC_MAX_COUNT if sat >= 1.0 else 0)
            return format_sensor_jsonl(int(timestamp_ms), [*scaled_flex, *[float(x) for x in values[5:]]])
        return format_sensor_jsonl(int(timestamp_ms), [float(x) for x in values])

    def synthesize_calibration_pose(
        self,
        pose: str,
        *,
        duration_ms: int = 2500,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate clean calibration pose arrays (open, fist, rest) in normalized [0..1]+SI units."""
        bend_map = {"open": 0.02, "fist": 0.96, "rest": 0.16}
        if pose not in bend_map:
            raise ValueError(f"Unknown calibration pose {pose!r}; expected 'open', 'fist', or 'rest'.")
        n_samples = max(5, int(round(duration_ms * self.sample_rate_hz / 1000.0)))
        period_ms = 1000.0 / self.sample_rate_hz
        timestamps = np.empty(n_samples, dtype=np.int64)
        values = np.empty((n_samples, 11), dtype=np.float64)
        base_bend = bend_map[pose]
        for i in range(n_samples):
            self._clock_ms += period_ms
            timestamps[i] = int(round(self._clock_ms))
            flex = np.clip(base_bend + self.rng.normal(0.0, 0.006, size=5), 0.0, 1.0)
            accel = np.array([0.05, -0.04, 9.80665]) + self.rng.normal(0.0, 0.03, size=3)
            gyro = np.array([0.005, -0.004, 0.003]) + self.rng.normal(0.0, 0.005, size=3)
            values[i] = np.concatenate([flex, accel, gyro])
        return timestamps, values

    def stream_calibration_pose(
        self,
        pose: str,
        *,
        duration_ms: int = 2500,
        protocol_mode: ProtocolMode | None = None,
        realtime: bool = False,
    ) -> Iterator[str]:
        timestamps, values = self.synthesize_calibration_pose(pose, duration_ms=duration_ms)
        period_s = 1.0 / self.sample_rate_hz
        mode = protocol_mode or self.protocol_mode
        for ts, row in zip(timestamps, values):
            if realtime:
                time.sleep(period_s)
            yield self.format_packet_line(int(ts), row, protocol_mode=mode)

    def synthesize_trial_arrays(
        self,
        label: str,
        *,
        duration_ms: int = 2500,
        session_offset_scale: float = 0.015,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return clean (timestamps_ms, values_n_x_11) before serial wire faults."""
        validate_sim_label(label)
        n_samples = max(5, int(round(duration_ms * self.sample_rate_hz / 1000.0)))
        period_ms = 1000.0 / self.sample_rate_hz

        flex_base, grav_base, freq_hz, is_dyn = _archetype_params(label)
        if label == "OTHER":
            # Randomize each OTHER trial so non-sign movements span broad motion patterns
            flex_base = self.rng.uniform(0.05, 0.70, size=5)
            freq_hz = float(self.rng.uniform(0.8, 3.2))

        trial_flex_shift = self.rng.normal(0.0, session_offset_scale, size=5)
        speed_scale = float(self.rng.uniform(0.85, 1.15))

        timestamps = np.empty(n_samples, dtype=np.int64)
        values = np.empty((n_samples, 11), dtype=np.float64)

        for i in range(n_samples):
            jitter = float(self.rng.normal(0.0, self.faults.jitter_std_ms))
            step = max(2.0, period_ms + jitter)
            if self.faults.wraparound_at_index is not None and i == self.faults.wraparound_at_index:
                self._clock_ms = float((2**32) - 40)
                self._seq = (2**32) - 2
            elif self.faults.disconnect_at_index is not None and i == self.faults.disconnect_at_index:
                self._clock_ms += float(self.faults.disconnect_gap_ms)
            if self.faults.reset_at_index is not None and i == self.faults.reset_at_index:
                self._clock_ms = 20.0
            else:
                self._clock_ms += step

            ts = int(round(self._clock_ms)) & 0xFFFFFFFF
            if self.faults.backwards_at_index is not None and i == self.faults.backwards_at_index:
                ts = max(0, int(timestamps[i - 1]) - 25) if i > 0 else ts
            timestamps[i] = ts

            t_sec = (i / self.sample_rate_hz) * speed_scale
            phase_env = np.sin(np.pi * min(1.0, i / max(1, n_samples - 1)))

            if is_dyn:
                wave = np.sin(2.0 * np.pi * freq_hz * t_sec + np.arange(5) * 0.4)
                flex = np.clip(flex_base + trial_flex_shift + 0.14 * phase_env * wave, 0.0, 1.0)
                lin_acc = 1.8 * phase_env * np.array(
                    [
                        np.sin(2.0 * np.pi * freq_hz * t_sec),
                        np.cos(2.0 * np.pi * freq_hz * t_sec),
                        0.5 * np.sin(4.0 * np.pi * freq_hz * t_sec),
                    ]
                )
                gyro = 1.6 * phase_env * np.array(
                    [
                        np.cos(2.0 * np.pi * freq_hz * t_sec),
                        np.sin(2.0 * np.pi * freq_hz * t_sec + 0.5),
                        0.7 * np.cos(2.0 * np.pi * freq_hz * t_sec - 0.3),
                    ]
                )
            else:
                flex = np.clip(flex_base + trial_flex_shift, 0.0, 1.0)
                lin_acc = np.zeros(3)
                gyro = np.zeros(3)

            flex_noisy = np.clip(
                flex + self.rng.normal(0.0, self.faults.flex_noise_std, size=5), 0.0, 1.0
            )
            accel_noisy = (
                grav_base + lin_acc + self.rng.normal(0.0, self.faults.accel_noise_std, size=3)
            )
            gyro_noisy = gyro + self.rng.normal(0.0, self.faults.gyro_noise_std, size=3)

            row = np.concatenate([flex_noisy, accel_noisy, gyro_noisy])
            for ch, stuck_val in self.faults.stuck_channels.items():
                row[ch] = stuck_val
            for ch, sat_val in self.faults.saturated_channels.items():
                row[ch] = sat_val
            values[i] = row

        return timestamps, values

    def stream_trial(
        self,
        label: str,
        *,
        duration_ms: int = 2500,
        realtime: bool = False,
        protocol_mode: ProtocolMode | None = None,
    ) -> Iterator[str]:
        """Yield JSONL lines with configured packet drops, sequence/protocol faults, and wire corruption."""
        mode = protocol_mode or self.protocol_mode
        if self.faults.emit_startup_status:
            yield format_firmware_status_jsonl("SignBridge firmware started")
        timestamps, values = self.synthesize_trial_arrays(label, duration_ms=duration_ms)
        period_s = 1.0 / self.sample_rate_hz
        corrupted_emitted = False
        last_valid_line: str | None = None
        pending_ooo: str | None = None

        for i in range(len(timestamps)):
            if self.faults.seq_reset_at_index is not None and i == self.faults.seq_reset_at_index:
                self._seq = 0
            if self.faults.drop_prob > 0.0 and self.rng.random() < self.faults.drop_prob:
                if mode == "firmware_v1_raw":
                    self._seq = (self._seq + 1) & 0xFFFFFFFF
                continue
            if self.faults.corrupt_prob > 0.0 and self.rng.random() < self.faults.corrupt_prob:
                corrupted_emitted = True
                yield '{"timestamp_ms":corrupt_uart_frame\n'
                continue
            if mode == "firmware_v1_raw":
                if self.faults.unsupported_protocol_prob > 0.0 and self.rng.random() < self.faults.unsupported_protocol_prob:
                    yield format_firmware_v1_jsonl(
                        int(timestamps[i]), self._seq, [1000, 1000, 1000, 1000, 1000], [0, 0, 16384, 0, 0, 0], protocol_version="2.0"
                    )
                    self._seq = (self._seq + 1) & 0xFFFFFFFF
                    continue
                if self.faults.wrong_shape_prob > 0.0 and self.rng.random() < self.faults.wrong_shape_prob:
                    yield f'{{"protocol_version":"1.0","timestamp_ms":{int(timestamps[i])},"sequence":{self._seq},"flex_adc":[1000,1000,1000,1000],"mpu6050_raw":[0,0,16384,0,0,0]}}\n'
                    self._seq = (self._seq + 1) & 0xFFFFFFFF
                    continue
                if self.faults.out_of_range_adc_prob > 0.0 and self.rng.random() < self.faults.out_of_range_adc_prob:
                    yield format_firmware_v1_jsonl(
                        int(timestamps[i]), self._seq, [5000, 1000, 1000, 1000, 1000], [0, 0, 16384, 0, 0, 0]
                    )
                    self._seq = (self._seq + 1) & 0xFFFFFFFF
                    continue

            if realtime:
                time.sleep(period_s)
            line = self.format_packet_line(int(timestamps[i]), values[i], protocol_mode=mode)
            if self.faults.out_of_order_prob > 0.0 and pending_ooo is None and self.rng.random() < self.faults.out_of_order_prob:
                pending_ooo = line
                continue
            yield line
            if pending_ooo is not None:
                yield pending_ooo
                pending_ooo = None
            if self.faults.duplicate_prob > 0.0 and self.rng.random() < self.faults.duplicate_prob:
                yield line
            last_valid_line = line

        if pending_ooo is not None:
            yield pending_ooo
        # Guarantee deterministic fault presence on short test runs when probability > 0
        if self.faults.corrupt_prob > 0.0 and not corrupted_emitted:
            yield '{"timestamp_ms":corrupt_uart_frame\n'
        _ = last_valid_line


def replay_jsonl_lines(path: Path, *, realtime: bool = False) -> Iterator[str]:
    """Replay recorded JSONL lines, optionally pacing by inter-packet timestamp_ms."""
    prev_ts: int | None = None
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if realtime:
                pkt, err = parse_sensor_line(line)
                if err is None and pkt is not None:
                    if prev_ts is not None and 0 < (pkt.timestamp_ms - prev_ts) <= 500:
                        time.sleep((pkt.timestamp_ms - prev_ts) / 1000.0)
                    prev_ts = pkt.timestamp_ms
            yield line


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def save_trial_files(
    trial_dir: Path,
    *,
    trial_id: str,
    gesture: str,
    timestamps_ms: np.ndarray,
    values: np.ndarray,
    data_source: str,
    participant_id: str,
    session_id: str,
    split: str,
    consent_recorded: bool,
    calibrated: bool = True,
    raw_jsonl_lines: Sequence[str] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Atomically write paired CSV + .meta.json (and optional .raw.jsonl) files."""
    trial_dir.mkdir(parents=True, exist_ok=True)
    csv_path = trial_dir / f"{trial_id}.csv"
    meta_path = trial_dir / f"{trial_id}.meta.json"
    raw_path = trial_dir / f"{trial_id}.raw.jsonl"
    csv_tmp = csv_path.with_name(f".{csv_path.name}.tmp")
    meta_tmp = meta_path.with_name(f".{meta_path.name}.tmp")
    raw_tmp = raw_path.with_name(f".{raw_path.name}.tmp")

    # Exclusive reservation serializes writers for this trial, including retries.
    reservation = csv_path.with_suffix(".writing.tmp")
    with reservation.open("x"):
        pass
    created: list[Path] = []
    try:
        if any(p.exists() for p in (csv_path, meta_path, raw_path, csv_tmp, meta_tmp, raw_tmp)):
            raise FileExistsError(f"Trial {trial_id} already exists or is incomplete")
        with csv_tmp.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["timestamp_ms", *ALL_CHANNELS])
            for ts, row in zip(timestamps_ms, values):
                writer.writerow([int(ts), *[f"{float(v):.5f}" for v in row]])

        if raw_jsonl_lines:
            raw_text = "".join(ln if ln.endswith("\n") else f"{ln}\n" for ln in raw_jsonl_lines)
            raw_tmp.write_text(raw_text, encoding="utf-8")

        meta: dict[str, Any] = {
            "recording_id": trial_id,
            "trial_id": trial_id,
            "gesture": gesture,
            "gesture_label": gesture,
            "data_source": data_source,
            "participant_id": participant_id,
            "session_id": session_id,
            "split": split,
            "consent_recorded": bool(consent_recorded),
            "calibrated": bool(calibrated),
            "n_samples": int(len(timestamps_ms)),
            "observed_packet_count": int(len(timestamps_ms)),
            "duration_ms": int(timestamps_ms[-1] - timestamps_ms[0]) if len(timestamps_ms) > 1 else 0,
            "channels": list(ALL_CHANNELS),
            "raw_jsonl_file": raw_path.name if raw_jsonl_lines else None,
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        if extra_meta:
            meta.update(extra_meta)
        meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        if raw_jsonl_lines:
            os.replace(raw_tmp, raw_path)
            created.append(raw_path)
        os.replace(csv_tmp, csv_path)
        created.append(csv_path)
        os.replace(meta_tmp, meta_path)
        created.append(meta_path)
    except FileExistsError:
        raise
    except Exception:
        for p in (csv_tmp, meta_tmp, raw_tmp, *created):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
        raise
    finally:
        reservation.unlink()
    return csv_path, meta_path


def generate_simulated_sessions(
    out_dir: Path,
    *,
    words: list[str] | None = None,
    trials_per_split: dict[str, int] | None = None,
    duration_ms: int = 2500,
    seed: int = 42,
    protocol_mode: ProtocolMode = "firmware_0_1",
) -> dict[str, Any]:
    """Generate multi-session simulated dataset (train / val / test) for pipeline testing."""
    sim_words = words or ["SIM_WORD_01", "SIM_WORD_02", "SIM_WORD_03"]
    for w in sim_words:
        validate_sim_label(w)
    splits = trials_per_split or {"train": 8, "val": 4, "test": 4}
    all_labels = [*sim_words, *BACKGROUND_LABELS]

    sim = VirtualGloveSimulator(seed=seed, protocol_mode=protocol_mode)
    fw_cfg = FirmwareConfig(protocol_mode=protocol_mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    total_trials = 0

    for split_idx, (split_name, n_trials) in enumerate(splits.items(), start=1):
        session_id = f"sim_S{split_idx}_{split_name}"
        for label in all_labels:
            label_dir = out_dir / session_id / "P_SIM01" / label
            for t_idx in range(1, n_trials + 1):
                trial_id = f"{session_id}_{label}_{t_idx:03d}"
                raw_lines: list[str] | None = None
                if protocol_mode == "firmware_v1_raw":
                    raw_lines = list(sim.stream_trial(label, duration_ms=duration_ms, protocol_mode="firmware_v1_raw"))
                    ts_list: list[int] = []
                    val_list: list[np.ndarray] = []
                    for ln in raw_lines:
                        pkt, err = parse_sensor_line(ln, protocol_mode="firmware_v1_raw")
                        if err is None and pkt is not None:
                            ts_list.append(pkt.timestamp_ms)
                            arr = np.asarray(pkt.values, dtype=np.float64)
                            arr[:5] = np.clip((arr[:5] - sim.ADC_OPEN_BASE) / sim.ADC_SPAN, 0.0, 1.0)
                            val_list.append(arr)
                    ts = np.asarray(ts_list, dtype=np.int64)
                    vals = np.vstack(val_list)
                else:
                    ts, vals = sim.synthesize_trial_arrays(
                        label, duration_ms=duration_ms, session_offset_scale=0.02
                    )
                save_trial_files(
                    label_dir,
                    trial_id=trial_id,
                    gesture=label,
                    timestamps_ms=ts,
                    values=vals,
                    data_source="simulated",
                    participant_id="P_SIM01",
                    session_id=session_id,
                    split=split_name,
                    consent_recorded=True,
                    raw_jsonl_lines=raw_lines,
                    extra_meta=fw_cfg.to_metadata(),
                )
                total_trials += 1

    manifest = {
        "data_source": "simulated",
        "protocol_mode": protocol_mode,
        "warning": "SOFTWARE VERIFICATION ONLY — NOT GENUINE ISL DATA",
        "words": sim_words,
        "background_labels": list(BACKGROUND_LABELS),
        "splits": splits,
        "total_trials": total_trials,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_text(out_dir / "manifest.json", json.dumps(manifest, indent=2))
    return manifest


def generate_sample_mock_events(n_events: int = 5, *, seed: int = 42) -> list[str]:
    """Generate simulated §7 prediction events so Member 4 can test backend + TTS early."""
    rng = np.random.default_rng(seed)
    gen = MonotonicEventIdGenerator(state_path=None)
    gestures = ["SIM_WORD_01", "SIM_WORD_02", "SIM_WORD_03"]
    events: list[str] = []
    for i in range(n_events):
        g = gestures[i % len(gestures)]
        ev = PredictionEvent(
            session_id=gen.session_id,
            event_id=gen.next_id(),
            gesture=g,
            confidence=float(rng.uniform(0.80, 0.98)),
            text=f"Simulated {g.lower().replace('_', ' ')}",
            language="en-IN",
            timestamp_ms=2000 + i * 2500,
            data_source="simulated",
            model_version="sim_mock_v0",
            latency_ms={"feature_ms": 0.22, "model_ms": 1.15, "recognition_lag_ms": 400.0},
        )
        events.append(ev.to_json())
    return events


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SignBridge Virtual ESP32 Simulator (SIM_ only)")
    parser.add_argument("--label", default="SIM_WORD_01", help="SIM_ label or IDLE/OTHER")
    parser.add_argument("--protocol", choices=["firmware_v1_raw", "firmware_0_1", "raw_adc"], default="firmware_0_1")
    parser.add_argument("--duration-ms", type=int, default=2000)
    parser.add_argument("--hz", type=float, default=50.0)
    parser.add_argument("--drop-prob", type=float, default=0.0)
    parser.add_argument("--corrupt-prob", type=float, default=0.0)
    parser.add_argument("--duplicate-prob", type=float, default=0.0)
    parser.add_argument("--startup-status", action="store_true")
    parser.add_argument("--realtime", action="store_true")
    parser.add_argument("--replay", type=Path, default=None, help="Replay an existing JSONL file")
    parser.add_argument("--generate-dataset", type=Path, default=None)
    parser.add_argument("--emit-mock-events", type=int, default=0, help="Emit N mock Member-4 events")
    args = parser.parse_args(argv)

    if args.emit_mock_events > 0:
        for line in generate_sample_mock_events(args.emit_mock_events):
            sys.stdout.write(line + "\n")
        return 0

    if args.generate_dataset is not None:
        manifest = generate_simulated_sessions(args.generate_dataset, protocol_mode=args.protocol)
        sys.stdout.write(json.dumps(manifest, indent=2) + "\n")
        return 0

    if args.replay is not None:
        for line in replay_jsonl_lines(args.replay, realtime=args.realtime):
            sys.stdout.write(line)
        return 0

    faults = FaultConfig(
        drop_prob=args.drop_prob,
        corrupt_prob=args.corrupt_prob,
        duplicate_prob=args.duplicate_prob,
        emit_startup_status=args.startup_status,
    )
    sim = VirtualGloveSimulator(sample_rate_hz=args.hz, faults=faults, protocol_mode=args.protocol)
    for line in sim.stream_trial(args.label, duration_ms=args.duration_ms, realtime=args.realtime):
        sys.stdout.write(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
