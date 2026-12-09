# SignBridge AI — Hackathon Day (9 December 2026) Offline Execution & Troubleshooting Runbook

> **Owner:** Member 03 (AI & Machine Learning)
> **Golden Rule:** Zero new feature coding on 9 December. Follow the incremental **3 -> 5 -> 10 word** validation loop and never overwrite a validated genuine model.

---

## 1. Pre-Hardware Checklist (Hours 00–03)

1. Connect laptop to **Android phone's local Wi-Fi Hotspot** (avoids venue Wi-Fi client isolation).
2. Verify Member 4's FastAPI + Expo Speech pipeline using our simulated event stream:
   ```powershell
   python -m ml.simulator --emit-mock-events 5
   ```
3. Review the Phase A–C one-handed signs in `ml/labels.json` against the **ISLRTC Sign Learn app / dictionary videos** with the primary glove wearer (`P01`). Update `"signer_verified": true` only after visual confirmation.

---

## 2. Step-by-Step Physical Bring-Up & Incremental Vocabulary Expansion

### Step 1 — Hardware Stream & Bandwidth Verification (Hour 03)
Plug in the ESP32 USB cable, identify the COM port (Device Manager -> Ports, e.g. `COM5`), and run guided diagnostics while flexing all 5 fingers repeatedly (default `--protocol firmware_v1_raw` for Member 2's raw-first ESP32 firmware; pass `--protocol firmware_0_1` or `--protocol raw_adc` only if using legacy canonical packets):
```powershell
python -m ml.diagnostics --source serial --protocol firmware_v1_raw --port COM5 --duration-s 5 --guided-movement
```
- **Must see:** `overall_status: "PASS"`, `actual_hz` in `40..60 Hz`, `baud_utilization_pct <= 80%`, `missing_sequence_count: 0`, `stuck_channels: []`, `saturated_channels: []`, `accel_mean_norm_ms2` near `9.81`.

### Step 2 — Launch Offline Studio & Run Guided Calibration
```powershell
python -m ml.collect_data --gui --port COM5
```
1. Select `genuine_isl_glove`, enter anonymous ID `P01`, check **Participant Consented**, click **Confirm Consent**.
2. Select or refresh the physical COM port and click **Connect COM Port**. Use **Start Monitoring**, **Pause Monitoring**, and **Stop Monitoring** in Section 3 to control live sensor readouts (`Running`, `Paused`, `Stopped`, `Disconnected`). Set the wearer/session/glove ID and select the firmware protocol (`firmware_v1_raw` default, or `firmware_0_1` / `raw_adc`), then click **Guided Calibration** (captures 2.5s Flat Open Hand -> 2.5s Closed Fist -> 2.5s Relaxed Rest; saves to `data/calibration/genuine_isl_glove/P01_<SESSION>.json` and automatically activates monitoring if stopped).

### Step 3 — Phase A Pilot (`v1`: 3 Words + `IDLE` + `OTHER`)
1. Record **5 pilot trials/word** for `HELLO`, `YES`, `WATER` (`S0_pilot`) and run separability check:
   ```powershell
   python -m ml.separability --data data/raw/S0_pilot --window-ms 1500
   ```
   If `vocabulary_ready: false`, replace the flagged word from `ml/labels.json` immediately.
2. Record **separate sessions** with glove removal, re-wearing, and recalibration between sessions:
   - `S1_train` + `S2_train` (`split=train`, ~16 trials/word + `IDLE` + `OTHER`)
   - `S3_val` (`split=val`, 5 trials/word + `IDLE` + `OTHER`)
   - `S4_test` (`split=test`, 5 trials/word + `IDLE` + `OTHER`)
3. Train and compare window durations (`0.5s, 1.0s, 1.5s, 2.0s`) and feature sets (`66` vs `87`) on `S3_val` (development only — never touches `test` split):
   ```powershell
   python -m ml.train --data data/raw --phase A --validation-only --window-ms 1500 --compare-windows --compare-features --compare-svm --no-promote
   ```
4. Rerun validation with the selected window, feature set, tree count and channel exclusions. Choose a unique model version and check its validation promotion gate. Final scoring loads that exact signed estimator and its thresholds. Save the output locally.
   ```powershell
   python -m ml.train --data data/raw --phase A --validation-only --model-version phase_A_selected --window-ms 1500 --feature-config baseline_66 --n-estimators 100
   python -m ml.train --data data/raw --track genuine --phase A --evaluate-frozen phase_A_selected > models/genuine/phase_A_selected/final-test.json
   ```
5. Create session `LIVE` and calibrate P01 for the current glove fit. Release COM port in GUI and test live speech end-to-end with Member 4:
   ```powershell
   python -m ml.predict --track genuine --source serial --port COM5 --participant P01 --session LIVE --glove G01 --calibration data/calibration/genuine_isl_glove/P01_LIVE.json --debug
   ```

### Step 4 — Expand to Phase B (`v2`: 5 Words) & Phase C (`v3`: 10 Words — Primary Target)
For each expansion phase:
1. Run 5-trial `separability.py` check on the newly added words first.
2. Record new words across `train`, `val`, and `test` sessions **plus 4 anchor `IDLE` and 4 `OTHER` trials per session** (prevents session-baseline drift confounding!).
3. Repeat Phase A's validation comparisons independently for each phase. Insert that phase's selected training options in `$selectedOptions` and run these commands once for B and once for C. Confirm the validation gate before final scoring.
   ```powershell
   $phase = 'B'
   $selectedOptions = @('--window-ms', '1500', '--feature-config', 'baseline_66', '--n-estimators', '100') # replace with this phase's validation selection
   $version = "phase_${phase}_selected"
   python -m ml.train --data data/raw --phase $phase --validation-only --model-version $version @selectedOptions
   python -m ml.train --data data/raw --track genuine --phase $phase --evaluate-frozen $version > "models/genuine/$version/final-test.json"
   ```

### Exact Storage Locations
- **Genuine Recordings & Consent:** `data/raw/<SESSION_ID>/<PARTICIPANT_ID>/<GESTURE>/*.raw.jsonl` (original raw telemetry), `*.csv` (calibrated ML samples), `*.meta.json` (metadata sidecar), and `data/raw/consent_log.json` (simulated isolation track: `data/simulated/`).
- **Calibration Profiles:** `data/calibration/genuine_isl_glove/<PARTICIPANT_ID>_<SESSION_ID>.json` (simulated: `data/calibration/simulated/`).
- **Signed Model Bundles & Evaluation Metadata:** `models/genuine/<VERSION>/bundle.joblib`, `bundle.meta.json`, and `eval_report.json`, active pointer in `models/genuine/registry.json`, local HMAC key in `ml/.local-signing-key` (simulated: `models/simulated/`).

### Offline Wheel-Cache & Backup Recovery
```powershell
# Prepare offline wheelhouse while online (Windows x64, Python 3.14):
pip download -r ml/requirements-lock.txt -d ml/wheelhouse

# Install completely offline at venue:
pip install --no-index --find-links ml/wheelhouse -r ml/requirements-lock.txt
```
Backup `ml/.local-signing-key`, `data/raw/`, `data/calibration/`, and `models/genuine/` onto a USB drive between sessions (never commit private participant recordings or `ml/.local-signing-key` to GitHub).

### Quantitative Go/No-Go Promotion Gate (Required Before Freezing Any New Version)
- Validation `worst_foreground_recall >= 0.75` and `macro_f1` drop `<= 0.05` vs prior version.
- Validation `other_false_positive_rate <= 0.08` AND `<= 1` false speech event during a **2-minute unscripted ordinary-movement test**.
- **`0` duplicate speech events** across 10 held gestures (3-second holds).
- Laptop compute (`feature_ms + model_ms`): target `< 15 ms` (measured `3.3 ms` p50 / `5.6 ms` p95 on the fast 100-tree path; up to `~29 ms` p95 if falling back to `predict_proba`, still well within the `200 ms` hop interval); end-to-end gesture-to-speech `< 800 ms`.
- **Instant 1-Second Rollback if Phase D (15w) or Phase E (20w) degrades reliability:**
  ```powershell
  python -m ml.predict --track genuine --model-version v3_10words --source serial --port COM5 --participant P01 --session LIVE --glove G01 --calibration data/calibration/genuine_isl_glove/P01_LIVE.json
  ```

---

## 3. Offline Failure Troubleshooting Playbook

| Symptom | Root Cause Check (`systematic-debugging`) | Exact Fix |
|---|---|---|
| `Access is denied` opening `COMx` | Another terminal, Arduino Serial Monitor, or Collector GUI holds `COMx` | Close Arduino Serial Monitor / Collector GUI so only `ml.predict` owns `COMx`. |
| `accel_mean_norm_ms2` is `~1.0` instead of `~9.81` | Firmware sending raw `g` instead of `m/s^2` | Coordinate with Member 2 to multiply accel by `9.80665` (or retrain consistently if frozen). |
| One flex sensor breaks permanently mid-hackathon | Broken lead / resistor solder joint identified by `diagnostics.py` | Do **not** feed 10 channels to an 11-channel model. Retrain explicitly excluding that channel:<br>`python -m ml.train --data data/raw --phase C --exclude-channels flex_ring` |
| False triggers during hand return-to-rest | Transition motion resembles a dynamic sign | Record 15 transition clips under label `OTHER` (`2 min`), retrain (`2 s`), or raise `tau_margin` (`0.25`) / `stability_k` (`4`). |
| Same sign won't speak twice in a row | Hand never returned to relaxed `IDLE` between repeats | Pause in relaxed `IDLE` posture for `~0.5 s` (`2` hops) to clear the duplicate-hold latch. |
| Wearer changes (different hand size) | Flex baseline shifted | Run 30-second **Guided Calibration** for the new wearer (`--calibration data/calibration/P02_live.json`). |

## Stabilized operating procedure

- In Studio, confirm anonymous consent, select the session, calibrate and set the recording duration. A phase change preserves the confirmed wearer and calibration. A wearer, session, input-scale or physical port change requires fresh calibration. Release the port before starting another serial owner. Reject discards a clip. Reject & Repeat discards it and starts the countdown again.
- Reserve separate glove-wear sessions for every partition. Use the Studio training button or CLI `--validation-only` while choosing the phase, tree count, features, window or confidence/margin thresholds. Once these decisions are frozen, evaluate the selected signed version once with `--evaluate-frozen` and save the test summary. The exported forest is the same train-only fit that was scored. Interpret validation metrics after tuning as development results.
- Genuine prediction requires a profile captured in genuine mode for the current wearer and session. Previously saved profiles without a source stamp require fresh calibration. Select the actual COM port and session file in the examples. A changed physical glove fit also requires recalibration.
- For trusted model recovery and local activation, see [the model registry guide](../models/README.md). Confirm the selected model version and `data_source` in every downstream event.
