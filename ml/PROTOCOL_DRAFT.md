# Shared Sensor & Prediction Protocol Draft (Member 03 Proposal for `docs/protocol.md`)

> **Note:** Stored inside `ml/PROTOCOL_DRAFT.md` to respect repository folder ownership (`ml/`, `data/`, `models/`). Copy/merge into shared `docs/protocol.md` upon team review with Members 1, 2, and 4.

---

## 1. Hardware & Pin Advisory (Members 1 & 2)

- **MCU:** ESP32 DevKit V1 (`115200` baud, `8N1`, UTF-8, `\n` line terminator).
- **Flex Sensors (5 channels):** Wire voltage dividers exclusively to **ESP32 ADC1 pins** (`GPIO 32, 33, 34, 35, 36, 39`) — avoid `ADC2` (conflicts with ESP32 Wi-Fi/BLE radio drivers).
- **Channel Order (`flex[0..4]`):** `[thumb, index, middle, ring, little]`.
- **IMU (`MPU6050`):** Wire to hardware I2C (`GPIO 21 SDA`, `GPIO 22 SCL`, `400 kHz`). Units: `accel` in `m/s^2`, `gyro` in `rad/s`.
- **Single-Pass Calibration Rule:** Avoid tight `constrain(x, 0.0, 1.0)` clipping with guessed constants on ESP32. Send either linear `raw_adc / 4095.0` (`[0.000, 1.000]`) or raw `0..4095` (`input_scale_mode`), and let laptop `ml/preprocess.py` apply per-wearer open-hand / closed-fist calibration once.

---

## 2. Serial Sensor Packet Contract (ESP32 -> Laptop ML, ~50 Hz)

One compact UTF-8 JSON object per line (`<= 130 bytes/line` recommended, `%.3f` precision = ~53% of `115200` baud at `50 Hz`). Lines starting with `#` are treated as non-fatal firmware comments.

```json
{"timestamp_ms":1200,"flex":[0.120,0.250,0.320,0.400,0.180],"accel":[0.200,0.100,9.810],"gyro":[0.010,0.020,-0.010]}
```

| Field | Type | Constraints |
|---|---|---|
| `timestamp_ms` | `int` | Monotonic milliseconds since ESP32 boot (`millis()`). |
| `flex` | `float[5]` | `[thumb, index, middle, ring, little]`, finite numbers. |
| `accel` | `float[3]` | `[ax, ay, az]` in `m/s^2`, finite numbers. |
| `gyro` | `float[3]` | `[gx, gy, gz]` in `rad/s`, finite numbers. |

---

## 3. Prediction Event Contract (Laptop ML -> Member 4 Backend / App)

Emitted only after confidence, top-2 margin, temporal stability, and cooldown/re-arm checks pass. `IDLE` and `OTHER` never trigger speech events.

```json
{
  "session_id": "sess_20261209T101500Z_a1b2",
  "event_id": 1796811300450,
  "gesture": "WATER",
  "confidence": 0.94,
  "text": "Water",
  "language": "en-IN",
  "timestamp_ms": 48200,
  "data_source": "genuine_isl_glove",
  "model_version": "v3_10words",
  "latency_ms": {
    "feature_ms": 0.25,
    "model_ms": 1.40,
    "recognition_lag_ms": 400.0
  }
}
```

- **Restart-Safe Deduplication:** `event_id` is a strictly increasing Unix-millisecond integer (`max(now_ms, last_event_id + 1)`), preserving compatibility with integer `event_id` consumers while remaining unique across predictor restarts.
- **Simulation Watermark:** Member 4's UI must display a clear `[SIMULATION MODE]` badge whenever `data_source != "genuine_isl_glove"`.
