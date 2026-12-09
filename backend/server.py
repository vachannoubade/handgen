
import asyncio
from dataclasses import dataclass
import json
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Mapping

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from .inference import get_prediction
from .sensor_schema import SensorWindow


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODEL_VERSION = "member4_raw_demo"
DEFAULT_PROTOCOL = "firmware_v1_raw"
DEFAULT_BAUD = 115200
VALID_TRACKS = ("simulated", "genuine")
VALID_SOURCES = ("sim", "serial", "file")
VALID_PROTOCOLS = ("firmware_v1_raw", "firmware_0_1", "raw_adc")

connected_clients: set[WebSocket] = set()


@dataclass(frozen=True)
class MLStreamConfig:
    """Validated ML subprocess configuration derived from environment variables."""

    track: str = "simulated"
    source: str = "sim"
    model_version: str = DEFAULT_MODEL_VERSION
    protocol: str = DEFAULT_PROTOCOL
    serial_port: str | None = None
    baud: int = DEFAULT_BAUD
    calibration: str | None = None
    participant: str | None = None
    session: str | None = None
    glove: str | None = None
    adc_attenuation: str = "unverified"
    input_file: str | None = None

    @property
    def configured_data_source(self) -> str:
        return "genuine_isl_glove" if self.track == "genuine" else "simulated"


def _opt_env(env: Mapping[str, str], key: str) -> str | None:
    raw = env.get(key)
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped if stripped else None


def load_ml_config_from_env(
    env: Mapping[str, str] | None = None,
    *,
    check_files: bool = True,
) -> MLStreamConfig:
    """Load and validate ML predictor configuration without falling back from genuine mode."""
    source_env = os.environ if env is None else env

    track = _opt_env(source_env, "SIGNBRIDGE_TRACK") or "simulated"
    if track not in VALID_TRACKS:
        raise ValueError(f"Unsupported SIGNBRIDGE_TRACK={track!r}; expected one of {VALID_TRACKS}.")

    source = _opt_env(source_env, "SIGNBRIDGE_SOURCE")
    if source is None:
        source = "sim" if track == "simulated" else "serial"
    if source not in VALID_SOURCES:
        raise ValueError(f"Unsupported SIGNBRIDGE_SOURCE={source!r}; expected one of {VALID_SOURCES}.")

    if track == "genuine" and source == "sim":
        raise ValueError(
            "Invalid configuration: SIGNBRIDGE_TRACK=genuine cannot use SIGNBRIDGE_SOURCE=sim; "
            "use 'serial' or 'file'."
        )
    if source == "serial" and track != "genuine":
        raise ValueError(
            "Invalid configuration: SIGNBRIDGE_SOURCE=serial requires SIGNBRIDGE_TRACK=genuine."
        )

    protocol = _opt_env(source_env, "SIGNBRIDGE_PROTOCOL") or DEFAULT_PROTOCOL
    if protocol not in VALID_PROTOCOLS:
        raise ValueError(
            f"Unsupported SIGNBRIDGE_PROTOCOL={protocol!r}; expected one of {VALID_PROTOCOLS}."
        )

    model_version = _opt_env(source_env, "SIGNBRIDGE_MODEL_VERSION")
    if model_version is None:
        model_version = DEFAULT_MODEL_VERSION if track == "simulated" else "latest"

    serial_port = _opt_env(source_env, "SIGNBRIDGE_SERIAL_PORT")
    baud_raw = _opt_env(source_env, "SIGNBRIDGE_BAUD")
    if baud_raw is None:
        baud = DEFAULT_BAUD
    else:
        try:
            baud = int(baud_raw)
        except ValueError as exc:
            raise ValueError(f"Invalid SIGNBRIDGE_BAUD={baud_raw!r}; expected positive integer.") from exc
        if baud <= 0:
            raise ValueError(f"Invalid SIGNBRIDGE_BAUD={baud_raw!r}; expected positive integer.")

    calibration = _opt_env(source_env, "SIGNBRIDGE_CALIBRATION")
    participant = _opt_env(source_env, "SIGNBRIDGE_PARTICIPANT")
    session = _opt_env(source_env, "SIGNBRIDGE_SESSION")
    glove = _opt_env(source_env, "SIGNBRIDGE_GLOVE")
    adc_attenuation = _opt_env(source_env, "SIGNBRIDGE_ADC_ATTENUATION") or "unverified"
    input_file = _opt_env(source_env, "SIGNBRIDGE_FILE")

    if source == "serial" and not serial_port:
        raise ValueError("SIGNBRIDGE_SERIAL_PORT is required when SIGNBRIDGE_SOURCE=serial.")

    if source == "file":
        if not input_file:
            raise ValueError("SIGNBRIDGE_FILE is required when SIGNBRIDGE_SOURCE=file.")
        if check_files and not Path(input_file).is_file():
            raise ValueError(f"SIGNBRIDGE_FILE does not exist: {input_file}")

    if track == "genuine":
        if not calibration:
            raise ValueError("SIGNBRIDGE_CALIBRATION is required when SIGNBRIDGE_TRACK=genuine.")
        if check_files and not Path(calibration).is_file():
            raise ValueError(f"SIGNBRIDGE_CALIBRATION does not exist: {calibration}")
        missing_meta = [
            name
            for name, value in (
                ("SIGNBRIDGE_PARTICIPANT", participant),
                ("SIGNBRIDGE_SESSION", session),
                ("SIGNBRIDGE_GLOVE", glove),
            )
            if not value
        ]
        if missing_meta:
            raise ValueError(
                "Missing required genuine calibration metadata env var(s): "
                + ", ".join(missing_meta)
            )

    return MLStreamConfig(
        track=track,
        source=source,
        model_version=model_version,
        protocol=protocol,
        serial_port=serial_port,
        baud=baud,
        calibration=calibration,
        participant=participant,
        session=session,
        glove=glove,
        adc_attenuation=adc_attenuation,
        input_file=input_file,
    )


def build_predictor_command(
    config: MLStreamConfig,
    *,
    python_executable: str = sys.executable,
) -> list[str]:
    """Construct the `python -m ml.predict` argument list matching ml/predict.py CLI."""
    command = [
        python_executable,
        "-m",
        "ml.predict",
        "--track",
        config.track,
        "--model-version",
        config.model_version,
        "--source",
        config.source,
        "--protocol",
        config.protocol,
    ]
    if config.source == "serial":
        if not config.serial_port:
            raise ValueError("serial_port is required when source='serial'.")
        command.extend(["--port", config.serial_port, "--baud", str(config.baud)])
    elif config.source == "file":
        if not config.input_file:
            raise ValueError("input_file is required when source='file'.")
        command.extend(["--file", config.input_file])

    if config.track == "genuine":
        if not (config.calibration and config.participant and config.session and config.glove):
            raise ValueError("Genuine mode requires calibration, participant, session, and glove.")
        command.extend(
            [
                "--calibration",
                config.calibration,
                "--participant",
                config.participant,
                "--session",
                config.session,
                "--glove",
                config.glove,
                "--adc-attenuation",
                config.adc_attenuation,
            ]
        )
    return command


def create_initial_ml_status(config: MLStreamConfig | None = None) -> dict:
    cfg = config or MLStreamConfig()
    return {
        "connected": False,
        "track": cfg.track,
        "source": cfg.source,
        "data_source": cfg.configured_data_source,
        "configured_data_source": cfg.configured_data_source,
        "last_event_data_source": None,
        "model_version": cfg.model_version,
        "serial_state": "connecting" if cfg.source == "serial" else "not_applicable",
        "serial_port": cfg.serial_port if cfg.source == "serial" else None,
        "last_event_id": None,
        "last_error": None,
    }


ml_status = create_initial_ml_status()

predictor_process = None


def parse_serial_status_line(line: str) -> tuple[str, str | None] | None:
    """Parse `[serial] connected:...` / `[serial] disconnected:...` stderr lines from ml.predict."""
    stripped = line.strip()
    if not stripped.startswith("[serial] "):
        return None
    payload = stripped[len("[serial] "):].strip()
    if payload.startswith("connected:"):
        return ("connected", None)
    if payload.startswith("disconnected:"):
        return ("disconnected", payload)
    return None


def apply_stderr_line(line: str) -> None:
    """Update ml_status serial fields from one ml.predict stderr line."""
    parsed = parse_serial_status_line(line)
    if parsed is None:
        return
    state, error_detail = parsed
    if state == "connected":
        ml_status["serial_state"] = "connected"
        ml_status["last_error"] = None
    elif state == "disconnected":
        ml_status["serial_state"] = "disconnected"
        ml_status["last_error"] = error_detail


def valid_event(event: dict) -> bool:
    required = (
        "session_id",
        "event_id",
        "gesture",
        "confidence",
        "text",
        "language",
        "timestamp_ms",
        "data_source",
        "model_version",
        "latency_ms",
    )

    if not all(key in event for key in required):
        return False

    if event["gesture"] in ("IDLE", "OTHER"):
        return False

    return True


async def broadcast_event(event: dict):
    disconnected = set()

    for client in connected_clients.copy():
        try:
            await client.send_json(event)
        except Exception:
            disconnected.add(client)

    connected_clients.difference_update(disconnected)


async def read_predictor_output(process):
    while True:
        line = await process.stdout.readline()

        if not line:
            break

        try:
            event = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            print("Ignored invalid ML output line")
            continue

        if not isinstance(event, dict) or not valid_event(event):
            continue

        ml_status["last_event_id"] = event["event_id"]
        ml_status["data_source"] = event["data_source"]
        ml_status["last_event_data_source"] = event["data_source"]
        ml_status["model_version"] = event["model_version"]

        await broadcast_event(event)

    return_code = await process.wait()

    ml_status["connected"] = False
    if ml_status.get("serial_state") in ("connecting", "connected"):
        ml_status["serial_state"] = "disconnected"

    if return_code != 0:
        ml_status["last_error"] = (
            f"ML predictor exited with code {return_code}"
        )


async def read_predictor_stderr(process):
    if process.stderr is None:
        return
    while True:
        line = await process.stderr.readline()
        if not line:
            break
        text = line.decode("utf-8", errors="replace").rstrip("\r\n")
        if text:
            sys.stderr.write(text + "\n")
            sys.stderr.flush()
            apply_stderr_line(text)


def _status_from_failed_env(exc: Exception) -> dict:
    raw_track = _opt_env(os.environ, "SIGNBRIDGE_TRACK") or "simulated"
    track = raw_track if raw_track in VALID_TRACKS else "simulated"
    raw_source = _opt_env(os.environ, "SIGNBRIDGE_SOURCE")
    if raw_source in VALID_SOURCES:
        source = raw_source
    else:
        source = "sim" if track == "simulated" else "serial"
    configured_source = "genuine_isl_glove" if track == "genuine" else "simulated"
    model_version = _opt_env(os.environ, "SIGNBRIDGE_MODEL_VERSION") or (
        DEFAULT_MODEL_VERSION if track == "simulated" else "latest"
    )
    serial_port = _opt_env(os.environ, "SIGNBRIDGE_SERIAL_PORT")
    return {
        "connected": False,
        "track": raw_track,
        "source": source,
        "data_source": configured_source,
        "configured_data_source": configured_source,
        "last_event_data_source": None,
        "model_version": model_version,
        "serial_state": "disconnected" if source == "serial" else "not_applicable",
        "serial_port": serial_port if source == "serial" else None,
        "last_event_id": None,
        "last_error": str(exc),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor_process

    reader_task = None
    stderr_task = None

    try:
        config = load_ml_config_from_env()
        ml_status.clear()
        ml_status.update(create_initial_ml_status(config))
        command = build_predictor_command(config)
    except Exception as exc:
        ml_status.clear()
        ml_status.update(_status_from_failed_env(exc))
        predictor_process = None
        yield
        return

    try:
        subprocess_env = dict(os.environ)
        subprocess_env["PYTHONUNBUFFERED"] = "1"
        predictor_process = await asyncio.create_subprocess_exec(
            *command,
            cwd=str(PROJECT_ROOT),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=subprocess_env,
        )

        ml_status["connected"] = True
        ml_status["last_error"] = None

        reader_task = asyncio.create_task(
            read_predictor_output(predictor_process)
        )
        stderr_task = asyncio.create_task(
            read_predictor_stderr(predictor_process)
        )

    except Exception as exc:
        ml_status["connected"] = False
        if ml_status.get("serial_state") == "connecting":
            ml_status["serial_state"] = "disconnected"
        ml_status["last_error"] = str(exc)

    yield

    if predictor_process and predictor_process.returncode is None:
        predictor_process.terminate()

        try:
            await asyncio.wait_for(predictor_process.wait(), timeout=5)
        except asyncio.TimeoutError:
            predictor_process.kill()
            await predictor_process.wait()

    for task in (reader_task, stderr_task):
        if task:
            await task


app = FastAPI(
    title="SignBridge AI Backend",
    description="Backend for the ISL gesture-to-text-and-speech prototype",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/")
def home():
    return {
        "project": "SignBridge AI",
        "status": "running",
        "module": "Backend",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "ml_stream": ml_status,
        "connected_mobile_clients": len(connected_clients),
    }


@app.post("/sensor")
def receive_sensor_data(sensor_window: SensorWindow):
    # Documented placeholder for optional HTTP sensor-window ingestion;
    # primary streaming path uses ml.predict subprocess -> stdout -> /ws.
    data = sensor_window.model_dump()
    prediction = get_prediction(data)

    return {
        "status": "received",
        "packets_received": len(data["packets"]),
        "prediction": prediction,
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    connected_clients.add(websocket)

    try:
        while True:
            await websocket.receive_text()

    except WebSocketDisconnect:
        print("Mobile app disconnected")

    finally:
        connected_clients.discard(websocket)
