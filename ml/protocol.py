"""Shared sensor packet protocol, provenance guards, labels config, and prediction event contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import secrets
import time
from typing import Any, NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABELS_PATH = Path(__file__).resolve().parent / "labels.json"
DEFAULT_EVENT_STATE_PATH = REPO_ROOT / "models" / ".last_event_id.json"

FLEX_CHANNELS: tuple[str, ...] = (
    "flex_thumb",
    "flex_index",
    "flex_middle",
    "flex_ring",
    "flex_little",
)
ACCEL_CHANNELS: tuple[str, ...] = ("accel_x", "accel_y", "accel_z")
GYRO_CHANNELS: tuple[str, ...] = ("gyro_x", "gyro_y", "gyro_z")
ALL_CHANNELS: tuple[str, ...] = (*FLEX_CHANNELS, *ACCEL_CHANNELS, *GYRO_CHANNELS)
N_CHANNELS: int = len(ALL_CHANNELS)

TARGET_SAMPLE_RATE_HZ: int = 50
BAUD_RATE: int = 115200
BAUD_MAX_BYTES_PER_SEC: float = BAUD_RATE / 10.0  # 8N1 = 10 bits/byte
SUPPORTED_WINDOW_MS: tuple[int, ...] = (500, 1000, 1500, 2000)
BACKGROUND_LABELS: tuple[str, ...] = ("IDLE", "OTHER")
VALID_DATA_SOURCES: tuple[str, ...] = ("simulated", "genuine_isl_glove")
SIMULATED_PREFIX: str = "SIM_"


class ProvenanceError(ValueError):
    """Raised when dataset or model provenance metadata is missing, mixed, or invalid."""


class ChannelMismatchError(ValueError):
    """Raised when active sensor channels do not match a trained model's required channels."""


class SensorPacket(NamedTuple):
    timestamp_ms: int
    values: tuple[float, ...]
    raw_bytes: int
    sequence: int | None = None
    protocol_mode: str = "firmware_0_1"
    simulated: bool = False


def validate_data_source(source: str | None, *, require_genuine: bool = False) -> str:
    """Validate explicit provenance; never infer genuine status from a missing flag."""
    if not isinstance(source, str) or source not in VALID_DATA_SOURCES:
        raise ProvenanceError(
            f"Explicit data_source in {VALID_DATA_SOURCES} is required; got {source!r}."
        )
    if require_genuine and source != "genuine_isl_glove":
        raise ProvenanceError(
            f"Genuine ISL data required ('genuine_isl_glove'), but got {source!r}."
        )
    return source


def format_sensor_jsonl(
    timestamp_ms: int,
    values: tuple[float, ...] | list[float],
    *,
    flex_decimals: int = 3,
    imu_decimals: int = 3,
) -> str:
    """Format an 11-channel reading as compact Master Prompt §6 JSONL."""
    if len(values) != N_CHANNELS:
        raise ValueError(f"Expected {N_CHANNELS} channel values, got {len(values)}")
    flex_s = ",".join(f"{float(v):.{flex_decimals}f}" for v in values[:5])
    accel_s = ",".join(f"{float(v):.{imu_decimals}f}" for v in values[5:8])
    gyro_s = ",".join(f"{float(v):.{imu_decimals}f}" for v in values[8:11])
    return (
        f'{{"timestamp_ms":{int(timestamp_ms)},'
        f'"flex":[{flex_s}],"accel":[{accel_s}],"gyro":[{gyro_s}]}}\n'
    )


def parse_sensor_line(
    raw_line: str,
    *,
    allow_csv: bool = False,
    protocol_mode: str | None = None,
    firmware_config: Any | None = None,
    max_flex_abs: float = 5000.0,
    max_accel_abs: float = 78.5,
    max_gyro_abs: float = 40.0,
) -> tuple[SensorPacket | None, str | None]:
    """Parse one serial JSONL line safely via the canonical firmware adapter."""
    if not isinstance(raw_line, str):
        return None, "invalid_json"
    raw_bytes = len(raw_line.encode("utf-8", errors="replace"))
    if raw_bytes > 2048:
        return None, "oversized_frame"
    stripped = raw_line.strip()
    if not stripped:
        return None, "empty"
    if stripped.startswith("#"):
        return None, "comment"

    if allow_csv and not stripped.startswith("{"):
        parts = stripped.split(",")
        if len(parts) != 1 + N_CHANNELS:
            return None, "wrong_shape"
        try:
            ts = int(parts[0].strip())
            vals = tuple(float(x.strip()) for x in parts[1:])
        except ValueError:
            return None, "invalid_json"
        return _validate_parsed(ts, vals, raw_bytes, max_flex_abs, max_accel_abs, max_gyro_abs)

    from ml.firmware_adapter import parse_firmware_line

    res = parse_firmware_line(
        raw_line,
        config=firmware_config,
        protocol_mode=protocol_mode,
        max_flex_abs=max_flex_abs,
        max_accel_abs=max_accel_abs,
        max_gyro_abs=max_gyro_abs,
    )
    if res.kind == "sensor" and res.packet is not None:
        return res.packet, None
    if res.kind == "status":
        return None, "status"
    return None, res.error


def _validate_parsed(
    ts: int,
    vals: tuple[float, ...],
    raw_bytes: int,
    max_flex_abs: float,
    max_accel_abs: float,
    max_gyro_abs: float,
) -> tuple[SensorPacket | None, str | None]:
    if ts < 0:
        return None, "invalid_timestamp"
    if any(not math.isfinite(v) for v in vals):
        return None, "non_finite"
    if any(abs(v) > max_flex_abs for v in vals[:5]):
        return None, "implausible_value"
    if any(abs(v) > max_accel_abs for v in vals[5:8]):
        return None, "implausible_value"
    if any(abs(v) > max_gyro_abs for v in vals[8:11]):
        return None, "implausible_value"
    return SensorPacket(timestamp_ms=ts, values=vals, raw_bytes=raw_bytes), None


class MonotonicEventIdGenerator:
    """Generates unique session_id + strictly increasing integer event_ids across restarts."""

    def __init__(self, state_path: Path | None = DEFAULT_EVENT_STATE_PATH) -> None:
        now_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.session_id: str = f"sess_{now_tag}_{secrets.token_hex(3)}"
        self._state_path = state_path
        self._last_id: int = self._load_persisted_id()

    def _load_persisted_id(self) -> int:
        if self._state_path is None or not self._state_path.is_file():
            return 0
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8"))
            return int(data.get("last_event_id", 0))
        except (OSError, ValueError, TypeError):
            return 0

    def _persist_id(self, event_id: int) -> None:
        if self._state_path is None:
            return
        try:
            self._state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"last_event_id": event_id}), encoding="utf-8")
            tmp.replace(self._state_path)
        except OSError:
            pass

    def next_id(self) -> int:
        now_ms = int(time.time() * 1000)
        nxt = max(now_ms, self._last_id + 1)
        self._last_id = nxt
        self._persist_id(nxt)
        return nxt


@dataclass(frozen=True)
class PredictionEvent:
    """Master Prompt §7 prediction event contract with provenance and latency telemetry."""

    session_id: str
    event_id: int
    gesture: str
    confidence: float
    text: str
    language: str
    timestamp_ms: int
    data_source: str
    model_version: str
    latency_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "event_id": int(self.event_id),
            "gesture": self.gesture,
            "confidence": round(float(self.confidence), 4),
            "text": self.text,
            "language": self.language,
            "timestamp_ms": int(self.timestamp_ms),
            "data_source": self.data_source,
            "model_version": self.model_version,
            "latency_ms": {k: round(float(v), 3) for k, v in self.latency_ms.items()},
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))


@dataclass(frozen=True)
class LabelsConfig:
    raw: dict[str, Any]

    @property
    def language(self) -> str:
        return str(self.raw.get("output_language", "en-IN"))

    @property
    def background_labels(self) -> tuple[str, ...]:
        return tuple(self.raw.get("background_classes", {}).keys())

    def is_background(self, label: str) -> bool:
        return label in self.raw.get("background_classes", {})

    def phase_words(self, phase: str) -> list[str]:
        phases = self.raw.get("phases", {})
        if phase not in phases:
            raise KeyError(f"Unknown vocabulary phase {phase!r}; valid: {sorted(phases)}")
        return list(phases[phase])

    def phase_vocabulary(self, phase: str) -> list[str]:
        return [*self.phase_words(phase), *self.background_labels]

    def text_for(self, label: str) -> str:
        if self.is_background(label):
            return ""
        signs = self.raw.get("signs", {})
        if label in signs:
            return str(signs[label]["text"])
        if label.startswith(SIMULATED_PREFIX):
            return f"[SIM] {label}"
        return label


def load_labels_config(path: Path = DEFAULT_LABELS_PATH) -> LabelsConfig:
    return LabelsConfig(json.loads(path.read_text(encoding="utf-8")))
