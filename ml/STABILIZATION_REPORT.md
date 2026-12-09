# SignBridge AI — Member 03 Post-Audit Stabilization Report

> **Branch:** `feature/ml` · **Owned Directories:** `ml/`, `data/`, `models/`
> **Verdict:** **PASS — READY FOR HACKATHON HARDWARE INTEGRATION**
> **Scientific Integrity Notice:** All metrics below verify **software functionality, latency, memory stability, and fault recovery** on `SIM_`-namespaced simulated streams (`data_source="simulated"`). Genuine Indian Sign Language (ISL) recognition accuracy can only be established after physical glove recordings on 9 December 2026.

---

## 1. Audit Findings & Resolution Matrix

| ID | Severity | Original Finding | Resolution & Verification |
|---|---|---|---|
| **C1** | Critical | ESP32 reboot (`timestamp_reset`) left `_last_emit_ts` at the prior high epoch and dropped post-boot timestamps `>= 1000 ms`, muting inference. | **FIXED** — `RollingSensorBuffer.push` resets on any drop `>= reset_drop_ms`; `SignBridgePredictor.push_packet` uses two-packet rewind confirmation (`_rewind_candidate`) and `_reset_gates()` resets `_last_emit_ts`, `_latched_gesture`, and `_last_emit_label`. Verified across `(240000->20)`, `(240000->1800)`, `(2**32-2400->0)` and in the 600s soak (`1.88s` recovery). |
| **H1** | High | GUI `"3s Live Predict Check"` ran subprocess `ml.predict` with default `--track simulated` and omitted `--calibration`. | **FIXED** — GUI runs in-process `SignBridgePredictor.from_registry(registry(), ...)` bound to the active mode (`simulated` vs `genuine`) and active `CalibrationProfile` over the shared persistent feed. |
| **H2** | High | Genuine inference silently accepted uncalibrated raw serial readings when `--calibration` was omitted. | **FIXED** — `SignBridgePredictor`, `ml.predict` CLI, and `CollectorEngine` strictly require a genuine wearer `CalibrationProfile` (`data_source="genuine_isl_glove"`). `CalibrationProfile` tolerates slight analog overshoot (`[-0.25, 1.5]` in `firmware_0_1` mode) while still blocking `raw_adc` scale mismatches. |
| **H3** | High | Per-trial `serial.Serial` open/close risked ESP32 DevKit V1 DTR/RTS auto-reset. | **FIXED** — `iter_serial_lines` sets `ser.dtr = False; ser.rts = False` before `ser.open()`. Persistent `SerialFeed` background reader powers both CLI and Tkinter Studio (`Connect COM Port` / `Release COM Port`). |
| **M1** | Medium | GUI simulated calibration reused `IDLE` for all 3 poses and always failed. | **FIXED** — Simulated GUI calibration generates distinct `open` (`0.0`), `fist` (`1.0`), and `rest` (`0.16`) poses (scaled by `4095` in `raw_adc` mode). |
| **M2** | Medium | Changing Phase (`A..E`) recreated `CollectorEngine` and wiped consent/calibration; mode switches left stale status text. | **FIXED** — Engine is recreated only on `mode` switch; phase switches preserve consent and calibration; mode switches reset status bar clearly; Windows Python 3.14 `Tk()` init hardened with `TCL_LIBRARY`/`TK_LIBRARY` + GC retry. |
| **M3** | Medium | `run_stream_inference` overwrote `predictor.on_debug` without chaining, breaking `--debug`. | **FIXED** — `_capture_debug` forwards to `prev_cb(dbg)` and restores `predictor.on_debug` in `finally:`. |
| **M4** | Medium | Session-isolation check could downgrade on shared sessions; `test_metrics` scored pre-refit estimator. | **FIXED** — `resolve_split_indices` strictly requires disjoint sessions across all split pairs (`train`/`val`/`test`); `train.py` exports the exact train-only estimator scored on `val` and `test`, adds `--validation-only` mode, and tunes `(tau_conf, tau_margin)` strictly on `val`. |
| **M5** | Medium | 200-tree single-sample `predict_proba` took ~20–43 ms under desktop load. | **FIXED** — Default `n_estimators=100` (configurable via `--n-estimators`) plus guarded `predict_window_proba` achieving `3.32 ms` p50 / `5.57 ms` p95 with automatic fallback to `estimator.predict_proba` on any mismatch, verified bit-identical (`np.testing.assert_array_equal`). |
| **M6** | Medium | Non-atomic `joblib.dump` and raw unpickling exceptions on corrupt bundles. | **FIXED** — Atomic staging (`.pending-*` + `rename`), OS lock (`.registry.lock`), `registry.backup.json`, and local HMAC-SHA256 verification (`ml/.local-signing-key`, gitignored) before `joblib.load`, raising `CorruptBundleError` with rollback instructions. |
| **L1** | Low | Dead branch in `simulator.py`; partial UART timeout frame drops. | **FIXED** — Removed dead branch; `iter_serial_lines` uses bounded `read_until(b"\n", size=2049)` reassembly. |

---

## 2. Final Verified Performance & Evidence (Simulated Data Only)

- **Automated Test Suite (`python -m pytest ml/tests -v`):** **`81 passed, 0 failed`** (`62.24 s`).
- **RF Estimator Benchmark (`ml/evidence/rf-benchmark.json`, 10-word simulated set):**
  - `100` trees (default): fit `0.94 s`, size `550.8 KB`, public `predict_proba` `22.16 / 29.09 / 32.97 ms` (p50/p95/p99), guarded `predict_window_proba` **`2.78 / 3.69 / 4.90 ms`** (p50/p95/p99).
- **3 → 5 → 10 Workflow, Rollback, Notebook & Studio (`ml/evidence/workflow.json`):**
  - Phases `A` (`sim_v1_3words`), `B` (`sim_v2_5words`), `C` (`sim_v3_10words`) all promoted; rollback load **`66.4 ms`**; 2 consecutive isolated runs of `ml/notebooks/random_forest.ipynb` passed (`11.06 s`, `9.40 s`); Tkinter Studio screenshots verified in `ml/evidence/studio-simulated.png` and `ml/evidence/studio-genuine-pending.png`.
- **Final 10-Minute (`600.00 s`) Real-Time 50 Hz Soak (`ml/evidence/soak.json`):**
  - `30,000` packets (`49.99998 Hz` scheduled, `60` corrupt UART lines survived, `4` frames late by one period).
  - **`100 / 100`** expected gesture holds emitted; **`0`** duplicates; strictly monotonic `event_id`s.
  - Fault recovery times: **`1.88 s`** (reset to `0`), **`1.88 s`** (reset to `1800 ms`), **`1.86 s`** (USB reconnect on continuing clock).
  - Compute latency (`2,972` hops): **`3.32 ms` p50 · `5.57 ms` p95 · `7.99 ms` p99** (inside `200 ms` hop budget).
  - Memory: Start `170.54 MB` RSS → End `168.89 MB` RSS (`-1.64 MB` delta, `max_buffer = 81`).
