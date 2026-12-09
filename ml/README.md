# SignBridge AI — Member 03 (AI & Machine Learning) Module

Wearable, sensor-only Indian Sign Language (ISL) gesture recognition, calibrated data collection, and real-time streaming inference engine.

- **Branch:** `feature/ml`
- **Owned Folders:** `ml/`, `data/`, `models/`
- **Primary Target:** Incremental one-glove ISL word recognition (`3 -> 5 -> 10` verified words + `IDLE` + `OTHER`, conditional stretch `15 -> 20`) outputting English text and speech (`en-IN`).

---

## 1. Verified Environment & Setup

Tested on Windows 11 with **Python 3.14.6**:
- `numpy 2.5.2`, `scipy 1.18.1`, `scikit-learn 1.9.0`, `joblib 1.5.3`, `pandas 3.0.5`, `pytest 9.1.1`, stdlib `tkinter`
- `pyserial >= 3.5` (required for physical ESP32 USB streaming on 9 December)

```powershell
pip install -r ml/requirements.txt
python -m pytest ml/tests -v
```

---

## 2. Module Overview & Required Deliverables

| File | Responsibility |
|---|---|
| `ml/dataset_research.md` | Verified audit of ISL & wearable-glove repositories, DOIs, licenses, and sensor compatibility. |
| `ml/labels.json` | Configurable 20-word one-handed ISL candidate pool (Phases A–E) + `IDLE` and `OTHER`. |
| `ml/PROTOCOL_DRAFT.md` | Shared ESP32 JSONL input & Member 4 `PredictionEvent` contract (`docs/protocol.md` proposal). |
| `ml/firmware_adapter.py` | Canonical firmware protocol v1.0 raw-first adapter (`firmware_v1_raw`, `firmware_0_1`, `raw_adc`), strict validation, and exact SI unit conversion. |
| `ml/protocol.py` | Safe JSONL parser delegating to `firmware_adapter`, explicit `data_source` provenance validation, restart-safe monotonic `event_id`. |
| `ml/preprocess.py` | Single-pass polarity-aware open/fist calibration, sequence/timestamp/wraparound recovery, `0.5 / 1.0 / 1.5 / 2.0s` resampler. |
| `ml/simulator.py` | Virtual ESP32 stream (`SIM_` namespace, `firmware_v1_raw` & canonical modes), wire/sequence fault injection, atomic `.raw.jsonl`+CSV writer, Member 4 mock events. |
| `ml/diagnostics.py` | P0 hardware liveness, effective Hz, `115200`-baud typical/worst-case benchmark, sequence health, guided sensor check. |
| `ml/features.py` | 66-feature P0 baseline + 87-feature P1 comparator across configurable windows & channel subsets. |
| `ml/dataset.py` | Provenance-checked trial loader (`data/raw` vs `data/simulated` strict isolation) and dataset integrity audit. |
| `ml/separability.py` | Pilot 5-trial vocabulary separability & sensor sufficiency analyzer. |
| `ml/collect_data.py` | Shared `CollectorEngine` + offline `tkinter` Studio (`--gui`) and headless CLI. |
| `ml/train.py` & `ml/evaluate.py` | Local Random Forest trainer, session-isolated evaluation, P1 window/feature/SVM sweeps, Go/No-Go gate, `eval_report.json`. |
| `ml/registry.py` | Immutable `v1..v5` HMAC-SHA256 signed model versioning and 1-second rollback (`models/genuine` vs `models/simulated`). |
| `ml/predict.py` | Real-time streaming `SignBridgePredictor` with confidence/margin/stability gates, sequence/reset recovery, and latency telemetry. |
| `ml/notebooks/random_forest.ipynb` | Local & private Kaggle Random Forest training notebook. |
| `ml/handover/` | Teammate integration packages (`MEMBER_1_HARDWARE.md`, `MEMBER_2_FIRMWARE.md`, `MEMBER_4_BACKEND_MOBILE.md`, `PROPOSED_SHARED_PROTOCOL.md`, `GIT_INTEGRATION_PLAN.md`). |
| `ml/HACKATHON_RUNBOOK.md` | Step-by-step 9 December execution & failure recovery runbook. |

---

## 3. Quick Commands

```powershell
# 1. Run full offline test suite
python -m pytest ml/tests -v

# 2. Benchmark 115200-baud JSONL protocol & run raw-first simulated stream diagnostics
python -m ml.diagnostics --source sim --protocol firmware_v1_raw --guided-movement

# 3. Emit sample simulated prediction events for Member 4 backend/TTS integration
python -m ml.simulator --emit-mock-events 5

# 4. Launch offline Tkinter Data Collection & Live Check Studio
python -m ml.collect_data --gui

# 5. Train & evaluate on raw-first simulated sessions (software verification ONLY — never real ISL claims)
python -m ml.simulator --protocol firmware_v1_raw --generate-dataset data/simulated/demo
python -m ml.train --data data/simulated/demo --validation-only --n-estimators 100 --compare-windows --compare-features --compare-svm

# 6. Run live/simulated streaming inference (pure JSONL on stdout, logs on stderr)
python -m ml.predict --track simulated --source sim --protocol firmware_v1_raw --duration-s 5 --debug
```

---

## 4. Scientific Integrity & Provenance Statement

- **Simulated vs. Genuine Separation:** All pre-hackathon tests use `SIM_`-prefixed synthetic streams stamped `"data_source": "simulated"` in `data/simulated/` and `models/simulated/`. Simulated metrics verify software mechanics only and **must never be reported as ISL recognition accuracy**.
- **Evaluation Scope Honesty:** When genuine recordings on 9 December come from a single primary signer across separate glove-wear sessions, metrics are explicitly stamped `"evaluation_scope": "within_signer_multi_session"` (personalized wearable recognition, not cross-signer generalization).

## Stabilization evidence

[Independent stabilization report](STABILIZATION_REPORT.md) · [Operating runbook](HACKATHON_RUNBOOK.md) · [Model recovery](../models/README.md)

For local verification, run the following from the repository root. The GUI verifier needs a Windows desktop and the installed Pillow package. The wall-clock verifier uses the installed psutil package for memory measurements.

```powershell
python -m pytest ml/tests -q
python -m ml.benchmark_rf
python -m ml.verify_workflow --output "$env:TEMP/signbridge-verification"
python -m ml.verify_stream
```
