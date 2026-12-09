"""Canonical ESP32 firmware protocol adapter (v1.0 raw-first, firmware_0_1, raw_adc)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Any, Literal, Sequence

from ml.protocol import N_CHANNELS, SensorPacket

ProtocolMode = Literal["firmware_v1_raw", "firmware_0_1", "raw_adc"]
VALID_PROTOCOL_MODES: tuple[str, ...] = ("firmware_v1_raw", "firmware_0_1", "raw_adc")
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = ("1.0",)

ACCEL_RANGE_G_EXPECTED = 2
GYRO_RANGE_DPS_EXPECTED = 250
ADC_RESOLUTION_BITS_EXPECTED = 12
ADC_MAX_COUNT = (1 << ADC_RESOLUTION_BITS_EXPECTED) - 1  # 4095
MPU_ACCEL_SENSITIVITY_2G = 16384.0
MPU_GYRO_SENSITIVITY_250DPS = 131.0
STANDARD_GRAVITY_MS2 = 9.80665
DEG_TO_RAD = math.pi / 180.0
MAX_FRAME_BYTES = 2048

V1_RAW_KEYS = frozenset({"protocol_version", "timestamp_ms", "sequence", "flex_adc", "mpu6050_raw"})
CANONICAL_KEYS = frozenset({"timestamp_ms", "flex", "accel", "gyro"})


@dataclass(frozen=True)
class FirmwareConfig:
    """Explicit protocol and hardware configuration metadata (never silently guessed)."""

    protocol_mode: ProtocolMode = "firmware_v1_raw"
    protocol_version: str = "1.0"
    adc_resolution_bits: int = ADC_RESOLUTION_BITS_EXPECTED
    adc_attenuation: str = "unverified"
    accel_range_g: int = ACCEL_RANGE_G_EXPECTED
    gyro_range_dps: int = GYRO_RANGE_DPS_EXPECTED
    preprocessing_version: str = "v1.0"

    def __post_init__(self) -> None:
        if self.protocol_mode not in VALID_PROTOCOL_MODES:
            raise ValueError(
                f"Unsupported protocol_mode={self.protocol_mode!r}; expected one of {VALID_PROTOCOL_MODES}."
            )
        if self.protocol_version not in SUPPORTED_PROTOCOL_VERSIONS:
            raise ValueError(
                f"Unsupported protocol_version={self.protocol_version!r}; supported: {SUPPORTED_PROTOCOL_VERSIONS}."
            )
        if self.adc_resolution_bits != ADC_RESOLUTION_BITS_EXPECTED:
            raise ValueError(
                f"Unsupported adc_resolution_bits={self.adc_resolution_bits}; expected {ADC_RESOLUTION_BITS_EXPECTED}."
            )
        if self.accel_range_g != ACCEL_RANGE_G_EXPECTED:
            raise ValueError(
                f"Unsupported accel_range_g={self.accel_range_g}; expected ±{ACCEL_RANGE_G_EXPECTED}g for 16384 LSB/g."
            )
        if self.gyro_range_dps != GYRO_RANGE_DPS_EXPECTED:
            raise ValueError(
                f"Unsupported gyro_range_dps={self.gyro_range_dps}; expected ±{GYRO_RANGE_DPS_EXPECTED} dps for 131 LSB/(deg/s)."
            )

    @property
    def input_scale_mode(self) -> Literal["raw_adc", "firmware_0_1"]:
        return "firmware_0_1" if self.protocol_mode == "firmware_0_1" else "raw_adc"

    @property
    def units_summary(self) -> dict[str, str]:
        if self.protocol_mode == "firmware_v1_raw":
            return {
                "wire_flex": "raw_adc_12bit (0..4095)",
                "wire_imu": "mpu6050_raw_int16 (±2g, ±250dps)",
                "ml_flex": "raw_adc (calibrated once via CalibrationProfile)",
                "ml_accel": "m/s^2",
                "ml_gyro": "rad/s",
            }
        if self.protocol_mode == "raw_adc":
            return {
                "wire_flex": "raw_adc_12bit (0..4095)",
                "wire_imu": "accel m/s^2, gyro rad/s",
                "ml_flex": "raw_adc (calibrated once via CalibrationProfile)",
                "ml_accel": "m/s^2",
                "ml_gyro": "rad/s",
            }
        return {
            "wire_flex": "normalized_0_1",
            "wire_imu": "accel m/s^2, gyro rad/s",
            "ml_flex": "firmware_0_1 (calibrated once via CalibrationProfile)",
            "ml_accel": "m/s^2",
            "ml_gyro": "rad/s",
        }

    def to_metadata(self) -> dict[str, Any]:
        return {
            "protocol_mode": self.protocol_mode,
            "protocol_version": self.protocol_version,
            "input_scale_mode": self.input_scale_mode,
            "preprocessing_version": self.preprocessing_version,
            "adc_resolution_bits": self.adc_resolution_bits,
            "adc_attenuation": self.adc_attenuation,
            "accel_range_g": f"±{self.accel_range_g}g",
            "gyro_range_dps": f"±{self.gyro_range_dps}dps",
            "sensor_units": self.units_summary,
        }


@dataclass(frozen=True)
class FirmwareStatusMessage:
    status: str
    raw_bytes: int


@dataclass(frozen=True)
class ParsedFirmwareLine:
    kind: Literal["sensor", "status", "ignore", "error"]
    packet: SensorPacket | None = None
    status_msg: FirmwareStatusMessage | None = None
    error: str | None = None
    detected_protocol: str | None = None


def protocol_mode_to_scale(protocol_mode: ProtocolMode | str) -> Literal["raw_adc", "firmware_0_1"]:
    if protocol_mode not in VALID_PROTOCOL_MODES:
        raise ValueError(
            f"Unknown protocol_mode={protocol_mode!r}; expected one of {VALID_PROTOCOL_MODES}."
        )
    return "firmware_0_1" if protocol_mode == "firmware_0_1" else "raw_adc"


def convert_raw_mpu6050(
    mpu_raw: Sequence[int],
    *,
    config: FirmwareConfig | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Convert signed 16-bit MPU6050 counts (±2g, ±250 dps) to SI units once."""
    if len(mpu_raw) != 6:
        raise ValueError(f"Expected 6 MPU6050 channels, got {len(mpu_raw)}.")
    cfg = config or FirmwareConfig(protocol_mode="firmware_v1_raw")
    if cfg.accel_range_g != ACCEL_RANGE_G_EXPECTED or cfg.gyro_range_dps != GYRO_RANGE_DPS_EXPECTED:
        raise ValueError("Unsupported MPU6050 configuration for raw conversion.")

    ax, ay, az, gx, gy, gz = mpu_raw
    accel = (
        (float(ax) / MPU_ACCEL_SENSITIVITY_2G) * STANDARD_GRAVITY_MS2,
        (float(ay) / MPU_ACCEL_SENSITIVITY_2G) * STANDARD_GRAVITY_MS2,
        (float(az) / MPU_ACCEL_SENSITIVITY_2G) * STANDARD_GRAVITY_MS2,
    )
    gyro = (
        (float(gx) / MPU_GYRO_SENSITIVITY_250DPS) * DEG_TO_RAD,
        (float(gy) / MPU_GYRO_SENSITIVITY_250DPS) * DEG_TO_RAD,
        (float(gz) / MPU_GYRO_SENSITIVITY_250DPS) * DEG_TO_RAD,
    )
    return accel, gyro


def invert_si_to_mpu6050_raw(
    accel_ms2: Sequence[float],
    gyro_rads: Sequence[float],
) -> tuple[int, int, int, int, int, int]:
    """Convert SI accel (m/s^2) and gyro (rad/s) into signed 16-bit MPU6050 counts (±2g, ±250dps)."""
    if len(accel_ms2) != 3 or len(gyro_rads) != 3:
        raise ValueError("Expected 3 accel and 3 gyro values.")
    raw_acc = [
        int(max(-32768, min(32767, round((float(v) / STANDARD_GRAVITY_MS2) * MPU_ACCEL_SENSITIVITY_2G))))
        for v in accel_ms2
    ]
    raw_gyr = [
        int(max(-32768, min(32767, round((float(v) / DEG_TO_RAD) * MPU_GYRO_SENSITIVITY_250DPS))))
        for v in gyro_rads
    ]
    return (raw_acc[0], raw_acc[1], raw_acc[2], raw_gyr[0], raw_gyr[1], raw_gyr[2])


def format_firmware_v1_jsonl(
    timestamp_ms: int,
    sequence: int,
    flex_adc: Sequence[int],
    mpu6050_raw: Sequence[int],
    *,
    protocol_version: str = "1.0",
    simulated: bool = False,
) -> str:
    """Format one Member 2 v1.0 raw-first JSONL packet."""
    if len(flex_adc) != 5 or len(mpu6050_raw) != 6:
        raise ValueError("Expected 5 flex_adc and 6 mpu6050_raw channels.")
    source_tag = '"data_source":"simulated",' if simulated else ""
    flex_s = ",".join(str(int(v)) for v in flex_adc)
    mpu_s = ",".join(str(int(v)) for v in mpu6050_raw)
    return (
        f'{{{source_tag}"protocol_version":"{protocol_version}",'
        f'"timestamp_ms":{int(timestamp_ms)},'
        f'"sequence":{int(sequence)},'
        f'"flex_adc":[{flex_s}],'
        f'"mpu6050_raw":[{mpu_s}]}}\n'
    )


def format_firmware_status_jsonl(status: str) -> str:
    return json.dumps({"status": str(status)}, separators=(",", ":")) + "\n"


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_strict_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def parse_firmware_line(
    raw_line: str,
    *,
    config: FirmwareConfig | None = None,
    protocol_mode: ProtocolMode | None = None,
    max_flex_abs: float = 5000.0,
    max_accel_abs: float = 78.5,
    max_gyro_abs: float = 40.0,
) -> ParsedFirmwareLine:
    """Strictly validate and adapt one incoming firmware JSONL line using explicit protocol config.

    Raw-first frames require an explicit protocol. Legacy callers accept canonical frames.
    """
    if not isinstance(raw_line, str):
        return ParsedFirmwareLine(kind="error", error="invalid_json")
    raw_bytes = len(raw_line.encode("utf-8", errors="replace"))
    if raw_bytes > MAX_FRAME_BYTES:
        return ParsedFirmwareLine(kind="error", error="oversized_frame")
    stripped = raw_line.strip()
    if not stripped:
        return ParsedFirmwareLine(kind="ignore", error="empty")
    if stripped.startswith("#"):
        return ParsedFirmwareLine(kind="ignore", error="comment")

    try:
        obj = json.loads(stripped)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return ParsedFirmwareLine(kind="error", error="invalid_json")

    if not isinstance(obj, dict):
        return ParsedFirmwareLine(kind="error", error="invalid_json")

    keys = set(obj.keys())

    # Firmware startup / control status packets must never be classified as sensor frames or errors.
    sensor_keys = {"flex_adc", "mpu6050_raw", "flex", "accel", "gyro"}
    if "status" in keys and isinstance(obj.get("status"), str) and not (keys & sensor_keys):
        return ParsedFirmwareLine(
            kind="status",
            status_msg=FirmwareStatusMessage(status=obj["status"], raw_bytes=raw_bytes),
            detected_protocol="status",
        )

    has_v1_keys = bool(keys & {"protocol_version", "sequence", "flex_adc", "mpu6050_raw"})
    has_canon_keys = bool(keys & {"flex", "accel", "gyro"})
    if has_v1_keys and has_canon_keys:
        return ParsedFirmwareLine(kind="error", error="mixed_format", detected_protocol="mixed")

    if config is not None:
        cfg: FirmwareConfig | None = config
    elif protocol_mode is not None:
        cfg = FirmwareConfig(protocol_mode=protocol_mode)
    else:
        cfg = None

    if cfg is not None and cfg.protocol_mode == "firmware_v1_raw":
        if has_canon_keys:
            return ParsedFirmwareLine(kind="error", error="protocol_mismatch", detected_protocol="canonical")
        simulated = obj.get("data_source") == "simulated"
        extra = keys - V1_RAW_KEYS - ({"data_source"} if simulated else set())
        if extra:
            return ParsedFirmwareLine(kind="error", error="unexpected_field", detected_protocol="firmware_v1_raw")
        missing = [k for k in ("protocol_version", "timestamp_ms", "sequence", "flex_adc", "mpu6050_raw") if k not in obj]
        if missing:
            return ParsedFirmwareLine(kind="error", error="missing_field", detected_protocol="firmware_v1_raw")

        proto_ver = obj["protocol_version"]
        if not isinstance(proto_ver, str) or proto_ver not in SUPPORTED_PROTOCOL_VERSIONS:
            return ParsedFirmwareLine(kind="error", error="unsupported_protocol", detected_protocol=str(proto_ver))

        ts_raw = obj["timestamp_ms"]
        seq_raw = obj["sequence"]
        if isinstance(ts_raw, float) and not math.isfinite(ts_raw):
            return ParsedFirmwareLine(kind="error", error="non_finite", detected_protocol="firmware_v1_raw")
        if not _is_strict_int(ts_raw) or not 0 <= ts_raw <= 2**32 - 1:
            return ParsedFirmwareLine(kind="error", error="invalid_timestamp", detected_protocol="firmware_v1_raw")
        if isinstance(seq_raw, float) and not math.isfinite(seq_raw):
            return ParsedFirmwareLine(kind="error", error="non_finite", detected_protocol="firmware_v1_raw")
        if not _is_strict_int(seq_raw) or not 0 <= seq_raw <= 2**32 - 1:
            return ParsedFirmwareLine(kind="error", error="invalid_sequence", detected_protocol="firmware_v1_raw")

        flex_raw = obj["flex_adc"]
        mpu_raw = obj["mpu6050_raw"]
        if not isinstance(flex_raw, list) or not isinstance(mpu_raw, list) or len(flex_raw) != 5 or len(mpu_raw) != 6:
            return ParsedFirmwareLine(kind="error", error="wrong_shape", detected_protocol="firmware_v1_raw")

        for x in flex_raw:
            if isinstance(x, float) and not math.isfinite(x):
                return ParsedFirmwareLine(kind="error", error="non_finite", detected_protocol="firmware_v1_raw")
            if not _is_strict_int(x):
                return ParsedFirmwareLine(kind="error", error="invalid_sensor_type", detected_protocol="firmware_v1_raw")
            if not 0 <= x <= ADC_MAX_COUNT:
                return ParsedFirmwareLine(kind="error", error="out_of_range_adc", detected_protocol="firmware_v1_raw")

        for x in mpu_raw:
            if isinstance(x, float) and not math.isfinite(x):
                return ParsedFirmwareLine(kind="error", error="non_finite", detected_protocol="firmware_v1_raw")
            if not _is_strict_int(x):
                return ParsedFirmwareLine(kind="error", error="invalid_sensor_type", detected_protocol="firmware_v1_raw")
            if not -32768 <= x <= 32767:
                return ParsedFirmwareLine(kind="error", error="out_of_range_imu", detected_protocol="firmware_v1_raw")

        accel_si, gyro_si = convert_raw_mpu6050(mpu_raw, config=cfg)
        vals = (*(float(v) for v in flex_raw), *accel_si, *gyro_si)
        if len(vals) != N_CHANNELS:
            return ParsedFirmwareLine(kind="error", error="wrong_shape")
        return ParsedFirmwareLine(
            kind="sensor",
            packet=SensorPacket(
                timestamp_ms=ts_raw,
                values=vals,
                raw_bytes=raw_bytes,
                sequence=seq_raw,
                simulated=simulated,
                protocol_mode="firmware_v1_raw",
            ),
            detected_protocol="firmware_v1_raw",
        )

    # Canonical modes: explicit firmware_0_1 / raw_adc or legacy unspecified canonical
    active_mode = cfg.protocol_mode if cfg is not None else "canonical"
    if has_v1_keys:
        return ParsedFirmwareLine(kind="error", error="protocol_mismatch", detected_protocol="firmware_v1_raw")
    extra = keys - CANONICAL_KEYS
    if extra:
        return ParsedFirmwareLine(kind="error", error="unexpected_field", detected_protocol=active_mode)
    for k in ("timestamp_ms", "flex", "accel", "gyro"):
        if k not in obj:
            return ParsedFirmwareLine(kind="error", error="missing_field", detected_protocol=active_mode)

    ts_raw = obj["timestamp_ms"]
    if not _is_strict_int(ts_raw) or not 0 <= ts_raw <= 2**32 - 1:
        return ParsedFirmwareLine(kind="error", error="invalid_timestamp", detected_protocol=active_mode)

    flex, accel, gyro = obj["flex"], obj["accel"], obj["gyro"]
    if (
        not isinstance(flex, list)
        or not isinstance(accel, list)
        or not isinstance(gyro, list)
        or len(flex) != 5
        or len(accel) != 3
        or len(gyro) != 3
    ):
        return ParsedFirmwareLine(kind="error", error="wrong_shape", detected_protocol=active_mode)

    all_raw = [*flex, *accel, *gyro]
    converted: list[float] = []
    for x in all_raw:
        if isinstance(x, bool):
            return ParsedFirmwareLine(kind="error", error="invalid_sensor_type", detected_protocol=active_mode)
        if not _is_strict_number(x):
            return ParsedFirmwareLine(kind="error", error="non_finite", detected_protocol=active_mode)
        try:
            fx = float(x)
        except (TypeError, ValueError, OverflowError):
            return ParsedFirmwareLine(kind="error", error="non_finite", detected_protocol=active_mode)
        if not math.isfinite(fx):
            return ParsedFirmwareLine(kind="error", error="non_finite", detected_protocol=active_mode)
        converted.append(fx)

    vals = tuple(converted)
    if cfg is not None:
        if cfg.protocol_mode == "firmware_0_1":
            if any(v < -0.25 or v > 1.5 for v in vals[:5]):
                return ParsedFirmwareLine(kind="error", error="out_of_scale_flex", detected_protocol="firmware_0_1")
        else:
            if any(v < 0.0 or v > float(ADC_MAX_COUNT) for v in vals[:5]):
                return ParsedFirmwareLine(kind="error", error="out_of_range_adc", detected_protocol="raw_adc")
    else:
        if any(abs(v) > max_flex_abs for v in vals[:5]):
            return ParsedFirmwareLine(kind="error", error="implausible_value", detected_protocol=active_mode)

    if any(abs(v) > max_accel_abs for v in vals[5:8]) or any(abs(v) > max_gyro_abs for v in vals[8:11]):
        return ParsedFirmwareLine(kind="error", error="implausible_value", detected_protocol=active_mode)

    return ParsedFirmwareLine(
        kind="sensor",
        packet=SensorPacket(
            timestamp_ms=ts_raw,
            values=vals,
            raw_bytes=raw_bytes,
            sequence=None,
            protocol_mode=cfg.protocol_mode if cfg is not None else "firmware_0_1",
        ),
        detected_protocol=active_mode,
    )
