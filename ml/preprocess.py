"""Calibration, timestamp anomaly sanitization, and configurable 0.5-2.0s window resampling."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from tempfile import NamedTemporaryFile
from pathlib import Path
from typing import Any, Literal

import numpy as np

from ml.firmware_adapter import FirmwareConfig, protocol_mode_to_scale
from ml.protocol import (
    FLEX_CHANNELS,
    N_CHANNELS,
    SUPPORTED_WINDOW_MS,
    TARGET_SAMPLE_RATE_HZ,
    SensorPacket,
)

InputScaleMode = Literal["raw_adc", "firmware_0_1"]


class CalibrationError(ValueError):
    """Raised on invalid calibration recordings or double-calibration attempts."""


def window_sample_count(
    window_duration_ms: int, target_hz: int = TARGET_SAMPLE_RATE_HZ
) -> int:
    if window_duration_ms not in SUPPORTED_WINDOW_MS:
        raise ValueError(
            f"Unsupported window_duration_ms={window_duration_ms}; expected one of {SUPPORTED_WINDOW_MS}."
        )
    return int(round(window_duration_ms * target_hz / 1000.0))


@dataclass(frozen=True)
class CalibrationProfile:
    """Single-pass polarity-aware calibration for 5 flex sensors + 3-axis rest gyro bias."""

    input_scale_mode: InputScaleMode
    flex_open: tuple[float, ...]
    flex_fist: tuple[float, ...]
    gyro_bias: tuple[float, float, float]
    accel_rest_norm: float
    participant_id: str = "P01"
    session_id: str = "S1"
    created_utc: str = ""

    data_source: str = "unspecified"
    protocol_mode: str = ""
    preprocessing_version: str = "v1.0"
    glove_id: str = "unverified"
    adc_attenuation: str = "unverified"

    def __post_init__(self) -> None:
        if self.data_source not in ("unspecified", "simulated", "genuine_isl_glove"):
            raise CalibrationError("Unknown calibration provenance.")
        if self.input_scale_mode not in ("raw_adc", "firmware_0_1"):
            raise CalibrationError("Unknown calibration input scale.")
        if self.protocol_mode and protocol_mode_to_scale(self.protocol_mode) != self.input_scale_mode:
            raise CalibrationError("Calibration protocol and input scale disagree.")
        if self.preprocessing_version != "v1.0":
            raise CalibrationError(
                f"Incompatible preprocessing_version={self.preprocessing_version!r}; expected 'v1.0'. Repeat Guided Calibration."
            )
        opened, fist, bias = map(np.asarray, (self.flex_open, self.flex_fist, self.gyro_bias))
        if opened.shape != (5,) or fist.shape != (5,) or bias.shape != (3,):
            raise CalibrationError("Invalid calibration dimensions. Repeat Guided Calibration.")
        if self.data_source == "genuine_isl_glove" and not (self.participant_id and self.session_id and self.created_utc):
            raise CalibrationError("Missing wearer/session calibration metadata. Repeat Guided Calibration.")
        low, high = (0.0, 4095.0) if self.input_scale_mode == "raw_adc" else (-0.25, 1.5)
        min_span = 150.0 if self.input_scale_mode == "raw_adc" else 0.05
        if (not np.all(np.isfinite([*opened, *fist, *bias, self.accel_rest_norm]))
                or np.any(np.abs(fist - opened) < min_span)
                or min(*opened, *fist) < low or max(*opened, *fist) > high):
            raise CalibrationError("Invalid calibration values or open/fist span. Repeat Guided Calibration.")

    def verify_compatible(
        self,
        *,
        input_scale_mode: InputScaleMode | None = None,
        data_source: str | None = None,
        preprocessing_version: str = "v1.0",
    ) -> None:
        if self.preprocessing_version != preprocessing_version:
            raise CalibrationError(
                f"Calibration preprocessing_version={self.preprocessing_version!r} does not match {preprocessing_version!r}."
            )
        if input_scale_mode is not None and self.input_scale_mode != input_scale_mode:
            raise CalibrationError(
                f"Calibration input_scale_mode={self.input_scale_mode!r} is incompatible with {input_scale_mode!r}."
            )
        if data_source is not None and self.data_source != "unspecified" and self.data_source != data_source:
            raise CalibrationError(
                f"Calibration data_source={self.data_source!r} is incompatible with {data_source!r}."
            )

    @classmethod
    def identity(cls, input_scale_mode: InputScaleMode = "firmware_0_1") -> CalibrationProfile:
        return cls(
            input_scale_mode=input_scale_mode,
            flex_open=(0.0, 0.0, 0.0, 0.0, 0.0),
            flex_fist=(4095.0 if input_scale_mode == "raw_adc" else 1.0,) * 5,
            gyro_bias=(0.0, 0.0, 0.0),
            accel_rest_norm=9.81,
            created_utc=datetime.now(timezone.utc).isoformat(),
        )

    @classmethod
    def from_recordings(
        cls,
        open_samples: np.ndarray,
        fist_samples: np.ndarray,
        rest_samples: np.ndarray,
        *,
        input_scale_mode: InputScaleMode = "firmware_0_1",
        participant_id: str = "P01",
        session_id: str = "S1",
        data_source: str = "unspecified",
        protocol_mode: str = "",
        glove_id: str = "unverified",
        adc_attenuation: str = "unverified",
        min_span_0_1: float = 0.05,
        min_span_adc: float = 150.0,
    ) -> CalibrationProfile:
        open_arr = np.asarray(open_samples, dtype=np.float64)
        fist_arr = np.asarray(fist_samples, dtype=np.float64)
        rest_arr = np.asarray(rest_samples, dtype=np.float64)
        for name, arr in (("open", open_arr), ("fist", fist_arr), ("rest", rest_arr)):
            if arr.ndim != 2 or arr.shape[1] != N_CHANNELS or len(arr) < 5:
                raise CalibrationError(
                    f"Calibration '{name}' array must have shape (>=5, {N_CHANNELS}); got {arr.shape}."
                )
            if not np.all(np.isfinite(arr)):
                raise CalibrationError(f"Calibration '{name}' contains non-finite values.")

        min_span = min_span_adc if input_scale_mode == "raw_adc" else min_span_0_1
        flex_open = open_arr[:, :5].mean(axis=0)
        flex_fist = fist_arr[:, :5].mean(axis=0)
        spans = np.abs(flex_fist - flex_open)
        bad_idx = [i for i, sp in enumerate(spans) if sp < min_span]
        if bad_idx:
            names = ", ".join(f"{FLEX_CHANNELS[i]} (span={spans[i]:.4f})" for i in bad_idx)
            raise CalibrationError(
                f"Insufficient open-to-fist sensor response on: {names}. Check wiring/resistor divider."
            )

        gyro_bias = rest_arr[:, 8:11].mean(axis=0)
        accel_norm = float(np.linalg.norm(rest_arr[:, 5:8].mean(axis=0)))
        return cls(
            input_scale_mode=input_scale_mode,
            flex_open=tuple(float(x) for x in flex_open),
            flex_fist=tuple(float(x) for x in flex_fist),
            gyro_bias=(float(gyro_bias[0]), float(gyro_bias[1]), float(gyro_bias[2])),
            accel_rest_norm=accel_norm,
            data_source=data_source,
            protocol_mode=protocol_mode or input_scale_mode,
            preprocessing_version="v1.0",
            glove_id=glove_id,
            adc_attenuation=adc_attenuation,
            participant_id=participant_id,
            session_id=session_id,
            created_utc=datetime.now(timezone.utc).isoformat(),
        )

    def _validate_input_scale(self, flex: np.ndarray) -> None:
        if self.data_source == "genuine_isl_glove":
            low, high = (0.0, 4095.0) if self.input_scale_mode == "raw_adc" else (-0.25, 1.5)
            if not np.all((flex >= low) & (flex <= high)):
                raise CalibrationError(f"Flex values exceed the active {self.input_scale_mode} calibration. Check firmware scale and recalibrate.")

    def apply_values(
        self,
        values: tuple[float, ...] | np.ndarray,
        *,
        already_calibrated: bool = False,
        clip_margin: float = 0.15,
    ) -> np.ndarray:
        if already_calibrated:
            raise CalibrationError("Double calibration blocked: values are already calibrated.")
        arr = np.asarray(values, dtype=np.float64)
        if arr.shape != (N_CHANNELS,):
            raise CalibrationError(f"Expected ({N_CHANNELS},), got {arr.shape}")
        self._validate_input_scale(arr[..., :5])
        out = arr.copy()
        open_v = np.asarray(self.flex_open, dtype=np.float64)
        denom = np.asarray(self.flex_fist, dtype=np.float64) - open_v
        # Signed projection maps open -> 0.0 and fist -> 1.0 for BOTH divider polarities
        out[:5] = np.clip((out[:5] - open_v) / denom, -clip_margin, 1.0 + clip_margin)
        out[8:11] = out[8:11] - np.asarray(self.gyro_bias, dtype=np.float64)
        return out

    def apply_array(
        self,
        samples: np.ndarray,
        *,
        already_calibrated: bool = False,
        clip_margin: float = 0.15,
    ) -> np.ndarray:
        if already_calibrated:
            raise CalibrationError("Double calibration blocked: array is already calibrated.")
        arr = np.asarray(samples, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != N_CHANNELS:
            raise CalibrationError(f"Expected (N, {N_CHANNELS}), got {arr.shape}")
        self._validate_input_scale(arr[..., :5])
        out = arr.copy()
        open_v = np.asarray(self.flex_open, dtype=np.float64)
        denom = np.asarray(self.flex_fist, dtype=np.float64) - open_v
        out[:, :5] = np.clip((out[:, :5] - open_v) / denom, -clip_margin, 1.0 + clip_margin)
        out[:, 8:11] = out[:, 8:11] - np.asarray(self.gyro_bias, dtype=np.float64)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "data_source": self.data_source,
            "input_scale_mode": self.input_scale_mode,
            "protocol_mode": self.protocol_mode or self.input_scale_mode,
            "preprocessing_version": self.preprocessing_version,
            "glove_id": self.glove_id,
            "adc_attenuation": self.adc_attenuation,
            "hardware_config": FirmwareConfig(protocol_mode=self.protocol_mode or self.input_scale_mode,
                                              adc_attenuation=self.adc_attenuation).to_metadata(),
            "flex_open": list(self.flex_open),
            "flex_fist": list(self.flex_fist),
            "gyro_bias": list(self.gyro_bias),
            "accel_rest_norm": self.accel_rest_norm,
            "participant_id": self.participant_id,
            "session_id": self.session_id,
            "created_utc": self.created_utc,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as temp:
            tmp = Path(temp.name)
        try:
            tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> CalibrationProfile:
        try:
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (KeyError, TypeError, IndexError, ValueError, OSError) as exc:
            raise CalibrationError(f"Invalid calibration file {path}. Repeat Guided Calibration. {exc}") from exc

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CalibrationProfile:
        if "hardware_config" in d:
            expected = FirmwareConfig(protocol_mode=d.get("protocol_mode") or d["input_scale_mode"],
                                      adc_attenuation=d.get("adc_attenuation", "unverified"))
            if d["hardware_config"] != expected.to_metadata():
                raise CalibrationError("Incompatible calibration hardware configuration.")
        return cls(
            data_source=d.get("data_source", "unspecified"),
            input_scale_mode=d["input_scale_mode"],
            protocol_mode=str(d.get("protocol_mode") or d["input_scale_mode"]),
            preprocessing_version=str(d.get("preprocessing_version") or "v1.0"),
            adc_attenuation=str(d.get("adc_attenuation") or "unverified"),
            glove_id=str(d.get("glove_id") or "unverified"),
            flex_open=tuple(float(x) for x in d["flex_open"]),
            flex_fist=tuple(float(x) for x in d["flex_fist"]),
            gyro_bias=tuple(map(float, d["gyro_bias"])),
            accel_rest_norm=float(d.get("accel_rest_norm", 9.81)),
            participant_id=str(d.get("participant_id") or ""),
            session_id=str(d.get("session_id") or ""),
            created_utc=str(d.get("created_utc", "")),
        )


def resample_window(
    timestamps_ms: np.ndarray,
    values: np.ndarray,
    *,
    window_duration_ms: int = 2000,
    window_end_ms: int | None = None,
    target_hz: int = TARGET_SAMPLE_RATE_HZ,
    max_interp_gap_ms: float = 150.0,
    min_coverage_ratio: float = 0.70,
    edge_tolerance_ms: float = 45.0,
) -> np.ndarray | None:
    """Resample an irregular timestamped span onto a uniform (target_n, 11) grid."""
    target_n = window_sample_count(window_duration_ms, target_hz)
    t = np.asarray(timestamps_ms, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if t.ndim != 1 or v.ndim != 2 or len(t) != len(v) or v.shape[1] != N_CHANNELS:
        raise ValueError(f"Mismatched timestamps {t.shape} and values {v.shape}")
    if len(t) < max(4, int(target_n * min_coverage_ratio)):
        return None
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(v))):
        return None

    t_end = float(t[-1] if window_end_ms is None else window_end_ms)
    t_start = t_end - float(window_duration_ms)

    # Causal upper bound (t <= t_end) guarantees byte-for-byte batch vs live streaming parity
    mask = (t >= t_start - edge_tolerance_ms) & (t <= t_end)
    t_sub = t[mask]
    v_sub = v[mask]
    if len(t_sub) < max(4, int(target_n * min_coverage_ratio)):
        return None
    if t_sub[0] > t_start + edge_tolerance_ms or t_sub[-1] < t_end - edge_tolerance_ms:
        return None

    diffs = np.diff(t_sub)
    if np.any(diffs <= 0) or np.any(diffs > max_interp_gap_ms):
        return None

    step_ms = 1000.0 / float(target_hz)
    grid = t_start + np.arange(target_n, dtype=np.float64) * step_ms
    # Adjust final endpoint so grid spans [t_start, t_end - step_ms] or exact linspace
    grid = np.linspace(t_start, t_end, target_n, dtype=np.float64)
    out = np.empty((target_n, N_CHANNELS), dtype=np.float64)
    for ch in range(N_CHANNELS):
        out[:, ch] = np.interp(grid, t_sub, v_sub[:, ch])
    return out


def slice_trial_windows(
    timestamps_ms: np.ndarray,
    values: np.ndarray,
    *,
    window_duration_ms: int = 2000,
    hop_ms: int = 200,
    target_hz: int = TARGET_SAMPLE_RATE_HZ,
    max_interp_gap_ms: float = 150.0,
) -> np.ndarray:
    """Slice a single recorded trial into overlapping uniformly resampled windows."""
    target_n = window_sample_count(window_duration_ms, target_hz)
    t = np.asarray(timestamps_ms, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if len(t) == 0 or (t[-1] - t[0]) < window_duration_ms - 40.0:
        return np.empty((0, target_n, N_CHANNELS), dtype=np.float64)

    windows: list[np.ndarray] = []
    first_end = int(t[0] + window_duration_ms)
    last_end = int(t[-1])
    for t_end in range(first_end, last_end + 1, hop_ms):
        win = resample_window(
            t,
            v,
            window_duration_ms=window_duration_ms,
            window_end_ms=t_end,
            target_hz=target_hz,
            max_interp_gap_ms=max_interp_gap_ms,
        )
        if win is not None:
            windows.append(win)
    if not windows:
        return np.empty((0, target_n, N_CHANNELS), dtype=np.float64)
    return np.stack(windows, axis=0)


class RollingSensorBuffer:
    """Streaming sensor buffer handling resets, sequence faults, wraparound, and disconnect gaps."""

    UINT32_MOD = 2**32

    def __init__(
        self,
        *,
        window_duration_ms: int = 2000,
        max_gap_ms: int = 250,
        reset_drop_ms: int = 1000,
        calibration: CalibrationProfile | None = None,
    ) -> None:
        window_sample_count(window_duration_ms)  # Validate early
        self.window_duration_ms = window_duration_ms
        self.max_gap_ms = max_gap_ms
        self.reset_drop_ms = reset_drop_ms
        self.calibration = calibration
        max_items = max(256, int(window_duration_ms * 0.25) + 64)
        self._timestamps: deque[int] = deque(maxlen=max_items)
        self._values: deque[np.ndarray] = deque(maxlen=max_items)
        self._last_seq: int | None = None
        self.stats: dict[str, int] = {
            "ok": 0,
            "unconfirmed_rewind": 0,
            "backwards_timestamp": 0,
            "timestamp_reset": 0,
            "gap_reset": 0,
            "duplicate_sequence": 0,
            "out_of_order_sequence": 0,
            "sequence_gaps": 0,
            "missing_packets": 0,
            "sequence_reset": 0,
            "sequence_wraparound": 0,
            "timestamp_wraparound": 0,
        }

    def __len__(self) -> int:
        return len(self._timestamps)

    @property
    def latest_timestamp_ms(self) -> int | None:
        return self._timestamps[-1] if self._timestamps else None

    @property
    def latest_sequence(self) -> int | None:
        return self._last_seq

    def clear(self) -> None:
        self._timestamps.clear()
        self._values.clear()
        self._last_seq = None

    @staticmethod
    def is_uint32_wrap(prev_val: int, curr_val: int, *, margin: int = 10_000) -> bool:
        return prev_val >= (2**32 - margin) and curr_val < margin

    def push(self, packet: SensorPacket, *, already_calibrated: bool = False) -> str:
        cal_vals = (
            self.calibration.apply_values(packet.values, already_calibrated=already_calibrated)
            if self.calibration is not None and not already_calibrated
            else np.asarray(packet.values, dtype=np.float64)
        )

        seq = getattr(packet, "sequence", None)
        if seq is not None and self._last_seq is not None:
            prev_seq = self._last_seq
            if seq == prev_seq:
                self.stats["duplicate_sequence"] += 1
                return "duplicate_sequence"
            if self.is_uint32_wrap(prev_seq, seq, margin=1000):
                wrapped_delta = (seq - prev_seq) & 0xFFFFFFFF
                self.stats["sequence_wraparound"] += 1
                if wrapped_delta > 1:
                    self.stats["sequence_gaps"] += 1
                    self.stats["missing_packets"] += wrapped_delta - 1
            elif seq > prev_seq:
                seq_delta = seq - prev_seq
                if seq_delta > 1:
                    self.stats["sequence_gaps"] += 1
                    self.stats["missing_packets"] += seq_delta - 1
            else:
                drop_seq = prev_seq - seq
                if drop_seq <= 50:
                    self.stats["out_of_order_sequence"] += 1
                    if self._timestamps and packet.timestamp_ms <= self._timestamps[-1]:
                        self.stats["backwards_timestamp"] += 1
                    return "out_of_order_sequence"
                self.clear()
                self._timestamps.append(packet.timestamp_ms)
                self._values.append(cal_vals)
                self._last_seq = seq
                self.stats["sequence_reset"] += 1
                return "sequence_reset"

        if self._timestamps:
            prev_ts = self._timestamps[-1]
            delta = packet.timestamp_ms - prev_ts
            if self.is_uint32_wrap(prev_ts, packet.timestamp_ms, margin=10_000):
                self.clear()
                self._timestamps.append(packet.timestamp_ms)
                self._values.append(cal_vals)
                self._last_seq = seq
                self.stats["timestamp_wraparound"] += 1
                self.stats["timestamp_reset"] += 1
                return "timestamp_reset"
            if delta <= 0:
                # Reboot reset: timestamp jumped far backwards toward boot zero
                if (prev_ts - packet.timestamp_ms) >= self.reset_drop_ms:
                    self.clear()
                    self._timestamps.append(packet.timestamp_ms)
                    self._values.append(cal_vals)
                    self._last_seq = seq
                    self.stats["timestamp_reset"] += 1
                    return "timestamp_reset"
                self.stats["backwards_timestamp"] += 1
                return "backwards_timestamp"
            if delta > self.max_gap_ms:
                self.clear()
                self._timestamps.append(packet.timestamp_ms)
                self._values.append(cal_vals)
                self._last_seq = seq
                self.stats["gap_reset"] += 1
                return "gap_reset"

        self._timestamps.append(packet.timestamp_ms)
        self._values.append(cal_vals)
        self._last_seq = seq
        # Prune old samples well prior to current window horizon
        cutoff = packet.timestamp_ms - self.window_duration_ms - 100
        while len(self._timestamps) > 2 and self._timestamps[0] < cutoff:
            self._timestamps.popleft()
            self._values.popleft()
        self.stats["ok"] += 1
        return "ok"

    def extract_latest_window(self, *, target_hz: int = TARGET_SAMPLE_RATE_HZ) -> np.ndarray | None:
        if len(self._timestamps) < 4:
            return None
        t_arr = np.fromiter(self._timestamps, dtype=np.float64, count=len(self._timestamps))
        v_arr = np.vstack(list(self._values))
        return resample_window(
            t_arr,
            v_arr,
            window_duration_ms=self.window_duration_ms,
            window_end_ms=int(t_arr[-1]),
            target_hz=target_hz,
            max_interp_gap_ms=float(self.max_gap_ms),
        )
