# SignBridge AI — Member 1 (Hardware) Handover & Readiness Requirements

**From:** Member 03 (AI & Machine Learning — `feature/ml`)
**To:** Member 01 (Hardware — `feature/hardware`, `hardware/`)
**Hardware Integration Date:** 9 December 2026

---

## 1. Inspected Repository Findings (`feature/hardware`)

- Remote `feature/hardware` (commit `9addcd3b6f14fa54f16e5766fd0b1769a28e568e`) currently contains only `README.md` and `docs/.gitkeep`.
- No schematics, wiring diagrams, BOM, pin mappings, resistor divider specifications, or mounting documentation exist on `feature/hardware`.
- Because physical hardware is unavailable until 9 December 2026, all electrical conclusions remain **unverified** until physical bring-up.

---

## 2. Mandatory Hardware Requirements for ML Compatibility

### 2.1 Sensor Inventory & Channel Order
- **5 Flex Sensors** mapped consistently to:
  1. `flex_thumb` (index 0)
  2. `flex_index` (index 1)
  3. `flex_middle` (index 2)
  4. `flex_ring` (index 3)
  5. `flex_little` (index 4)
- **1 MPU6050 6-axis IMU** mounted rigidly on the dorsal wrist/back of the glove (stable orientation across sessions).

### 2.2 ESP32 Pin Mapping (Pending Team Confirmation)
- **Flex Sensors MUST use ADC1 pins only** (`GPIO 32, 33, 34, 35, 36, 39`).
  - **Do NOT use ADC2 pins** (`GPIO 0, 2, 4, 12..15, 25..27`) — ADC2 conflicts with ESP32 Wi-Fi/BLE drivers and causes unpredictable failures if radio is ever enabled.
  - **Note on GPIO 34, 35, 36, 39:** Input-only pins on ESP32 without internal pull-up/pull-down resistors (ideal for external voltage dividers).
- **Proposed Flex Pin Mapping (pending Member 1 + Member 2 confirmation):**
  - Thumb: `GPIO 32`
  - Index: `GPIO 33`
  - Middle: `GPIO 34`
  - Ring: `GPIO 35`
  - Little: `GPIO 36` (VP)
- **MPU6050 I2C Pins (standard ESP32 hardware I2C):**
  - `SDA`: `GPIO 21`
  - `SCL`: `GPIO 22`
  - `VCC`: `3.3V` (verify board regulator if breakout expects 3.3V vs 5V)
  - `GND`: common `GND` with ESP32 and flex dividers
  - `AD0`: tied to `GND` for I2C address `0x68` (or document if `0x69`).

### 2.3 Electrical & Voltage Divider Considerations
- ESP32 ADC reference is `3.3V` (12-bit counts `0..4095`).
- Choose a fixed divider resistor matched to the measured flat-to-bent resistance range of your actual flex sensors so that:
  - Straight/open hand and closed-fist readings stay comfortably inside the linear ADC region (avoiding hard rail saturation at `0` or `4095`).
  - Open-to-fist span is at least **150+ ADC counts** (target `>= 400` counts for strong SNR).
  - Do **not** guess or hardcode an unverified resistor value without measuring the actual flex sensors with a multimeter first.
- Increasing-on-bend and decreasing-on-bend divider polarities are both supported by `ml/preprocess.py` (`CalibrationProfile`), provided the wiring does not saturate at `0` or `4095`.

### 2.4 Mechanical Mounting & Glove Stability
- Anchor flex sensors at the knuckle/finger sleeve without sharp kinks or loose sliding sleeves.
- Mount the MPU6050 rigidly to the back of the hand/wrist (not dangling on jumper wires) so gravity vector and wrist angular velocity remain repeatable after glove removal and re-wearing.
- Use strain-relieved solder joints or locking connectors so bending does not intermittently open-circuit a channel.

---

## 3. Required Documentation Before 9 December

Upload to `hardware/` on `feature/hardware`:
1. Exact ESP32 GPIO pinout table (5 flex ADC1 pins + I2C SDA/SCL + power).
2. Voltage divider schematic and measured open/bent sensor resistance + ADC voltage range.
3. Glove physical mounting diagram/photo showing sensor orientation and MPU6050 axis alignment.

---

## 4. Physical Validation Checklist (9 December Bring-Up)

- [ ] Continuity & short-circuit check across 3.3V, GND, SDA/SCL, and all 5 ADC1 dividers before USB power-on.
- [ ] Verify ESP32 enumerates on Windows Device Manager (`COMx`) at `115200` baud without brownouts.
- [ ] Run `python -m ml.diagnostics --source serial --protocol firmware_v1_raw --port COMx --duration-s 5 --guided-movement`.
- [ ] Confirm all 5 flex channels show `span >= 150` counts during open/close movement and `saturated_channels: []`.
- [ ] Confirm `accel_mean_norm_ms2` is near `9.81` when hand is stationary and `gyro_std_rads` is low at rest.
