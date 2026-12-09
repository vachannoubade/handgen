# SignBridge AI — Member 4 (Backend, Mobile App & Speech) Handover Requirements

**From:** Member 03 (AI & Machine Learning — `feature/ml`)
**To:** Member 04 (Backend & Mobile App — `feature/application`, `backend/`, `mobile-app/`)
**Hardware Integration Date:** 9 December 2026

---

## 1. Inspected Repository Findings (`feature/application`)

Inspected commit `84d47ade8af75792e5231276aef73fbd08a6705d` on `feature/application`:

### Backend (`backend/server.py`) Issues Found
1. **Hardcoded single mock event only:** `/ws` sends one static dictionary (`event_id: 101, gesture: "WATER", is_mock: True`) on connect and loops `await websocket.receive_text()`.
2. **No ML stream consumption:** Does not import `SignBridgePredictor` or consume `python -m ml.predict` stdout JSONL events.
3. **No multi-client WebSocket fan-out:** Connected mobile clients do not receive live predictions broadcast from a shared event hub.
4. **Schema mismatch vs ML contract:** Uses `is_mock: True` instead of `data_source` (`"simulated"` vs `"genuine_isl_glove"`), and omits `session_id`, `timestamp_ms`, `model_version`, `latency_ms`.

### Mobile App (`mobile-app/App.tsx`, `mobile-app/src/websocket.ts`) Issues Found
1. **Hardcoded server IP:** `App.tsx` line 15 hardcodes `'10.255.191.170'` with no UI input or persisted setting to enter the laptop's local Wi-Fi Hotspot IP.
2. **Native TTS not invoked:** `expo-speech` (`~58.0.4`) is listed in `package.json`, but `App.tsx` never imports or calls `Speech.speak(...)`.
3. **No `event_id` deduplication:** Reconnects or duplicate broadcasts can re-display or re-speak the same event.
4. **No automatic WebSocket reconnect:** `websocket.ts` logs `Disconnected` on close without exponential/fixed backoff retry.
5. **No simulation watermark:** Does not check `data_source !== "genuine_isl_glove"` to display a clear `[SIMULATION MODE]` banner.
6. **Minor UI defect:** `App.tsx` displays `? {status}` literal question mark prefix.
7. **Offline speech unverified:** Physical Android/iOS offline `en-IN` TTS execution has not yet been tested.

---

## 2. Exact ML `PredictionEvent` Contract

Every accepted prediction emitted by `ml/predict.py` matches this exact JSON schema (one JSON object per line on stdout when run via subprocess):

```json
{
  "session_id": "sess_20261205T121641Z_e65557",
  "event_id": 1796473003050,
  "gesture": "SIM_WORD_01",
  "confidence": 1.0,
  "text": "[SIM] SIM_WORD_01",
  "language": "en-IN",
  "timestamp_ms": 13910,
  "data_source": "simulated",
  "model_version": "sim_v1_3words",
  "latency_ms": {
    "feature_ms": 0.109,
    "model_ms": 0.421,
    "recognition_lag_ms": 418.53
  }
}
```

### Key Guarantees from Member 03
- **Strict stdout/stderr separation:** `stdout` emits **only** valid single-line JSON `PredictionEvent` objects (`IDLE` and `OTHER` never appear on `stdout`). All status/debug logs go strictly to `stderr`.
- **Restart-safe monotonic `event_id`:** Strictly increasing Unix-ms integer persisted in `models/.last_event_id.json` across restarts.
- **No duplicate hold spam:** ML already applies confidence, margin, stability (`k` hops), cooldown, and return-to-`IDLE` re-arming. **Do NOT add secondary confidence/stability re-filtering in FastAPI** that could silently drop valid ML events (such as intentional repeated signs after `IDLE`).
- **Explicit provenance:** `data_source` is always `"simulated"` or `"genuine_isl_glove"`.

---

## 3. Recommended Backend Integration Options

### Option B (Recommended for Hackathon Reliability) — Subprocess JSONL Consumption
Running `ml.predict` as a managed subprocess isolates scikit-learn/CPU work and serial port ownership from FastAPI's asyncio event loop:

```powershell
# First use on a clean installation: train the local, signed raw-first demo.
python -m ml.simulator --protocol firmware_v1_raw --generate-dataset data/simulated/member4_demo
python -m ml.train --data data/simulated/member4_demo --phase A --validation-only --no-promote --model-version member4_raw_demo

# Simulated test stream (run after setup; select the exact version):
python -m ml.predict --track simulated --model-version member4_raw_demo --source sim --protocol firmware_v1_raw

# Genuine hardware stream on 9 December:
python -m ml.predict --track genuine --source serial --protocol firmware_v1_raw --port COM5 --participant P01 --session LIVE --glove G01 --calibration data/calibration/genuine_isl_glove/P01_LIVE.json
```

Minimal asyncio subprocess reader pattern for `backend/server.py`:
```python
source_args = (["--model-version", "member4_raw_demo"] if track == "simulated" else
               ["--port", port, "--participant", participant, "--session", session,
                "--glove", glove, "--calibration", calibration_path])
proc = await asyncio.create_subprocess_exec(
    sys.executable, "-m", "ml.predict",
    "--track", track, "--source", source, "--protocol", "firmware_v1_raw", *source_args,
    stdout=asyncio.subprocess.PIPE,
    stderr=None,  # inherit backend stderr so a full log pipe cannot block inference
)
while True:
    line = await proc.stdout.readline()
    if not line:
        break
    event = json.loads(line.decode("utf-8"))
    # Validate required keys and broadcast to all connected WebSocket clients
```

### Option A — Direct Python Import (`SignBridgePredictor`)
If Member 4 prefers single-process Python import:
```python
from ml.preprocess import CalibrationProfile
from ml.predict import SignBridgePredictor
from ml.registry import ModelRegistry

reg = ModelRegistry(track="simulated")  # or "genuine"
cal = CalibrationProfile.load(Path("data/calibration/genuine_isl_glove/P01_LIVE.json"))  # required for genuine
predictor = SignBridgePredictor.from_registry(reg, calibration=cal, protocol_mode="firmware_v1_raw")
ev = predictor.push_line(raw_serial_line)
if ev is not None:
    payload = ev.to_dict()
```

---

## 4. Required Member 4 Changes (`backend/` and `mobile-app/`)

### Backend (`backend/server.py`)
1. Maintain a set of active WebSocket connections and broadcast each parsed `PredictionEvent` JSON to all connected clients.
2. Validate incoming/outgoing events: reject `IDLE`/`OTHER` if ever injected externally, preserve `event_id`, `data_source`, `model_version`, `language`, `text`.
3. Optionally cache the last emitted `event_id` / recent events for diagnostics and expose `/health` including ML stream status (`connected`, `data_source`, `model_version`).
4. Add unit/integration tests using `python -m ml.simulator --emit-mock-events 5` AND `python -m ml.predict --track simulated --source sim --duration-s 4`.

### Mobile App (`mobile-app/`)
1. **Configurable Server IP:** Add a `TextInput` (persisted in state/AsyncStorage) so the operator can type the laptop's hotspot IP (e.g., `192.168.43.xxx` or `172.20.10.x`) without rebuilding the app.
2. **Automatic Reconnect:** Reconnect WebSocket on `onclose`/`onerror` every `1.5–2.0 s` with clean teardown on unmount/IP change.
3. **Event Deduplication:** Track `lastSpokenEventIdRef.current`; ignore any event where `event.event_id <= lastSpokenEventIdRef.current`.
4. **Native Offline Speech (`expo-speech`):**
   ```ts
   import * as Speech from 'expo-speech';
   // Inside event handler after deduplication and IDLE/OTHER guard:
   if (event.gesture !== 'IDLE' && event.gesture !== 'OTHER' && event.text) {
     Speech.stop();
     Speech.speak(event.text, { language: event.language || 'en-IN', rate: 0.95 });
   }
   ```
5. **Explicit Simulation Mode Banner:** Display a prominent `[SIMULATION MODE — NOT GENUINE ISL]` badge whenever `event.data_source !== 'genuine_isl_glove'`.
6. **Local Hotspot & Offline TTS Test:** Test on a physical Android phone connected to the phone's own hotspot with mobile data/Wi-Fi internet disabled to verify offline `en-IN` voice pack availability.

---

## 5. Sample Simulated Events for Member 4 Testing

Generate live test events immediately without hardware:
```powershell
python -m ml.simulator --emit-mock-events 5
```
Or stream real classifier events from raw-first simulated firmware:
```powershell
python -m ml.predict --track simulated --model-version member4_raw_demo --source sim --protocol firmware_v1_raw --duration-s 6
```
