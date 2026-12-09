# SignBridge AI — Proposed Consolidated Protocol (`docs/protocol.md` Proposal)

**Status:** Proposed by Member 03 for team approval (Members 1, 2, 3, 4)
**Note:** Stored under `ml/handover/PROPOSED_SHARED_PROTOCOL.md` to respect folder ownership until the team approves merging into root `docs/protocol.md`.

---

## 1. End-to-End Primary Data Flow

```text
ISL Gesture -> 5 Flex + MPU6050 -> ESP32 (50 Hz, 115200 baud)
  -> Raw-First JSONL v1.0 over USB Serial
  -> Laptop ML (ml/firmware_adapter.py -> Calibration -> Features -> Random Forest)
  -> PredictionEvent JSONL
  -> Member 4 FastAPI WebSocket Server (local phone hotspot Wi-Fi)
  -> Member 4 Expo Mobile App (dedup + en-IN native TTS) -> Phone Speaker
```

---

## 2. Sensor Transport Contract (ESP32 -> Laptop ML)

- **Transport:** USB Serial (`115200` baud, `8N1`, UTF-8, `\n` line terminator, max `2048` bytes/line).
- **Sampling Rate:** `50 Hz` (`20 ms` interval; initial hardware acceptance range `40–60 Hz`).
- **Channel Order:**
  - `flex_adc[0..4]`: `[thumb, index, middle, ring, little]` — 12-bit unsigned integer ADC counts (`0..4095`).
  - `mpu6050_raw[0..5]`: `[ax, ay, az, gx, gy, gz]` — signed 16-bit integer raw counts (`-32768..32767`).
- **Fixed MPU6050 Ranges:**
  - Accelerometer: `±2g` (`16384 LSB/g`) -> ML converts once: `accel_m_s2 = raw_accel / 16384.0 * 9.80665`
  - Gyroscope: `±250 dps` (`131 LSB/(deg/s)`) -> ML converts once: `gyro_rad_s = raw_gyro / 131.0 * (pi / 180.0)`
- **JSONL Schema (`protocol_version: "1.0"`):**
  ```json
  {"protocol_version":"1.0","timestamp_ms":1200,"sequence":0,"flex_adc":[1200,1350,1400,1500,1600],"mpu6050_raw":[120,-50,16300,10,-20,5]}
  ```
- **Firmware Status Messages (Non-Sensor Control Frames):**
  ```json
  {"status":"SignBridge firmware started"}
  {"status":"sensors_not_ready"}
  ```
- **Ownership Boundary:**
  - Firmware reads raw ADC + fixed-range raw IMU and emits monotonic `timestamp_ms` + `sequence`.
  - ML performs validation, sequence/timestamp recovery, raw `.raw.jsonl` archival, unit conversion, single-pass per-wearer open/fist/rest calibration, resampling, feature extraction, and classification.

---

## 3. Prediction Event Contract (Laptop ML -> FastAPI -> Expo App)

- **Emission Ownership:** ML owns confidence (`tau_conf`), top-2 margin (`tau_margin`), temporal stability (`stability_k`), cooldown, and `IDLE`/`OTHER` suppression. Backend/mobile must NOT re-filter accepted ML events.
- **JSON Schema:**
  ```json
  {
    "session_id": "sess_20261209T101500Z_a1b2c3",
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
- **Required Semantics:**
  - `event_id`: Strictly increasing integer across restarts; mobile app deduplicates using `event_id <= last_seen_event_id`.
  - `data_source`: `"genuine_isl_glove"` or `"simulated"`. UI must display `[SIMULATION MODE]` whenever `data_source != "genuine_isl_glove"`.
  - `language`: `"en-IN"` (default for Phase A–E English glosses).

---

## 4. Open Team Decisions Pending Confirmation

1. **Final ESP32 ADC1 GPIO pin assignment** (`GPIO 32, 33, 34, 35, 36` proposed) and **ADC attenuation** (`ADC_11db` proposed) — Members 1 & 2.
2. **Flex voltage divider resistor values** after physical sensor resistance measurement — Member 1.
3. **MPU6050 axis mounting orientation** on the glove — Members 1 & 2.
4. **WebSocket endpoint path/port** (`ws://<laptop-ip>:8000/ws`) and `/health` payload fields — Member 4.
5. **Reconciliation of overlapping `ml/` files on remote `feature/firmware` and outdated `docs/protocol.md` on `main`/`feature/application`** — All members.
