# SignBridge AI — Member 2 (Firmware & IoT) Handover & Compatibility Requirements

**From:** Member 03 (AI & Machine Learning — `feature/ml`)
**To:** Member 02 (Firmware & IoT — `feature/firmware`, `firmware/`, `simulator/`)
**Hardware Integration Date:** 9 December 2026

---

## 1. Inspected Repository Findings (`feature/firmware`)

Inspected commit `1fdc7d67bd413530f79b53480ab0a2201ccce4be` on `feature/firmware`:
- `firmware/include/config.h`: Defines `PROTOCOL_VERSION "1.0"`, `SAMPLING_RATE_HZ 50`, `SAMPLE_INTERVAL_MS 20`, `ACCEL_RANGE_G 2`, `GYRO_RANGE_DPS 250`, `SERIAL_BAUD_RATE 115200`, `ADC_RESOLUTION_BITS 12`, `ACCEL_SENSITIVITY 16384.0f`, `GYRO_SENSITIVITY 131.0f`, `STANDARD_GRAVITY 9.80665f`.
- `firmware/src/protocol.cpp`: Emits raw-first JSONL:
  `{"protocol_version":"1.0","timestamp_ms":<uint32>,"sequence":<uint32>,"flex_adc":[5 uint16],"mpu6050_raw":[6 int16]}\n`
- `firmware/src/main.cpp`: Calls `analogReadResolution(12)`, prints `{"status":"SignBridge firmware started"}`, calls `initializeSensors()`, and prints `{"status":"sensors_not_ready"}` if initialization fails.
- **Blocking Gaps Found:**
  1. `firmware/src/sensors.cpp` contains **placeholder stubs only** (`initializeSensors()` returns `false`, `readSensorPacket()` returns `false`).
  2. `firmware/platformio.ini` lists no MPU6050 library dependency, and no I2C (`Wire`) or MPU6050 register initialization exists.
  3. No flex ADC1 pin definitions or `analogSetAttenuation(ADC_11db)` (or verified attenuation) configuration exist.
  4. `simulator/` directory (owned by Member 2) is empty/missing on `feature/firmware`.
  5. `feature/firmware` also contains older overlapping `ml/` and `tests/` files from commit `8501a7e` — these should be reconciled so `ml/` ownership remains cleanly on `feature/ml`.

---

## 2. ML Adapter Readiness (Completed on Member 03 Side)

Member 03 has implemented `ml/firmware_adapter.py` (`protocol_mode="firmware_v1_raw"`) so our entire pipeline (diagnostics, calibration, Studio recording, `.raw.jsonl` archival, training, and real-time prediction) natively consumes Member 2's raw-first schema:
- **Exact Accel Conversion:** `accel_m_s2 = raw_accel / 16384.0 * 9.80665` (requires fixed `±2g` range).
- **Exact Gyro Conversion:** `gyro_rad_s = raw_gyro / 131.0 * (pi / 180.0)` (requires fixed `±250 dps` range).
- **Flex Preservation:** Raw 12-bit integer `0..4095` ADC counts are preserved verbatim in `*.raw.jsonl` and normalized once per wearer/session by `CalibrationProfile`.
- **Status Frames:** `{"status":"SignBridge firmware started"}` and `{"status":"sensors_not_ready"}` are parsed cleanly as non-error status messages.
- **UART Bandwidth Verified:** Typical packet ~145 B (`~62.9%` of 115200 8N1 baud at 50 Hz) and worst-case packet ~171 B (`~74.2%` of 115200 8N1 baud at 50 Hz) — within the `<= 80%` ceiling.

---

## 3. Required Member 2 Implementation Before Hardware Day

Complete in `firmware/` (and test via compilation + simulation prior to 9 December):

1. **ESP32 ADC Configuration:**
   - Configure the 5 agreed ADC1 pins (`GPIO 32, 33, 34, 35, 36` or agreed Member 1 pinout).
   - Keep `analogReadResolution(12)` (`0..4095`).
   - Explicitly configure and document ADC attenuation (`analogSetAttenuation(ADC_11db)` for ~0–3.3V full-scale, or `analogSetPinAttenuation` per pin) and report the exact setting so ML metadata records it instead of `"unverified"`.
2. **MPU6050 Driver & Fixed Range Configuration:**
   - Initialize hardware I2C (`Wire.begin(21, 22); Wire.setClock(400000);`).
   - Wake MPU6050 (`PWR_MGMT_1 = 0x00`, address `0x68`) and verify `WHO_AM_I` (`0x75 == 0x68`).
   - Explicitly set `ACCEL_CONFIG` (`0x1C`) to `0x00` (`±2g`, `16384 LSB/g`) and `GYRO_CONFIG` (`0x1B`) to `0x00` (`±250 dps`, `131 LSB/(deg/s)`).
   - Read raw 16-bit signed registers `[ax, ay, az, gx, gy, gz]` in that exact order.
3. **Timing & Packet Discipline:**
   - Maintain `SAMPLE_INTERVAL_MS = 20` (`50 Hz`) using `if ((uint32_t)(currentTime - lastSampleTime) >= SAMPLE_INTERVAL_MS)` (advance `lastSampleTime += SAMPLE_INTERVAL_MS` or bound catch-up to avoid drift while handling `millis()` wraparound safely).
   - Increment `sequence` strictly by `+1` (`uint32_t`) per emitted sensor packet.
   - Keep `Serial.begin(115200)` and emit one compact `\n`-terminated JSON object per line (`<= 2048` bytes, no extra unexpected fields).
4. **Error & Status Handling:**
   - Emit `{"status":"SignBridge firmware started"}` on boot.
   - Emit `{"status":"sensors_not_ready"}` (and periodic/clear status, NOT fake `[0,0,0,0,0]` sensor packets!) if MPU6050 I2C initialization fails.
   - If an I2C read fails transiently during `loop()`, skip emitting that corrupt frame rather than sending stale/zeroed IMU counts.
5. **Pre-Hardware Simulation Mode (`#ifdef SIMULATE_SENSORS` / `simulator/`):**
   - Add a compile-time or serial-selectable mock sensor generator in firmware (`sensors.cpp` under `#ifdef SIGNBRIDGE_SIM_MODE`) and/or `simulator/` so `pio run` compilation and host-side serial packet formatting can be verified before physical assembly.
   - **Important:** Clearly distinguish `pio run` compilation + host simulation verification from physical sensor verification (which requires the real ESP32 + glove on 9 December).

---

## 4. Exact Raw JSONL Schema & Sample Packets

```json
{"status":"SignBridge firmware started"}
{"protocol_version":"1.0","timestamp_ms":1200,"sequence":0,"flex_adc":[1200,1350,1400,1500,1600],"mpu6050_raw":[120,-50,16300,10,-20,5]}
{"protocol_version":"1.0","timestamp_ms":1220,"sequence":1,"flex_adc":[1205,1352,1398,1501,1598],"mpu6050_raw":[115,-48,16310,12,-18,4]}
```

---

## 5. Physical Firmware Verification Checklist (9 December)

- [ ] `pio run` compiles cleanly for `esp32dev` with zero warnings on sensor drivers.
- [ ] Upload firmware to physical ESP32 and close Arduino/PlatformIO Serial Monitor (ML needs exclusive COM port ownership).
- [ ] Verify ML diagnostics reports `overall_status: "PASS"`, `configured_protocol: "firmware_v1_raw"`, `actual_hz` in `40..60 Hz`, `missing_sequence_count: 0`, `packet_errors: 0`, `accel_mean_norm_ms2` ~ `9.81`.
- [ ] Verify reboot recovery: pressing ESP32 `EN`/Reset emits `{"status":"SignBridge firmware started"}` and restarts `sequence: 0` cleanly.
