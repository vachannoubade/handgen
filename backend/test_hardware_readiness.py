import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import server


class BackendHardwareReadinessTests(unittest.TestCase):
    def setUp(self):
        self._saved_status = dict(server.ml_status)
        self._saved_proc = server.predictor_process

    def tearDown(self):
        server.ml_status.clear()
        server.ml_status.update(self._saved_status)
        server.predictor_process = self._saved_proc

    def test_default_simulated_config_and_command(self):
        cfg = server.load_ml_config_from_env({})
        self.assertEqual(cfg.track, "simulated")
        self.assertEqual(cfg.source, "sim")
        self.assertEqual(cfg.model_version, "member4_raw_demo")
        self.assertEqual(cfg.protocol, "firmware_v1_raw")
        self.assertEqual(cfg.configured_data_source, "simulated")

        cmd = server.build_predictor_command(cfg, python_executable="python")
        self.assertEqual(
            cmd,
            [
                "python",
                "-m",
                "ml.predict",
                "--track",
                "simulated",
                "--model-version",
                "member4_raw_demo",
                "--source",
                "sim",
                "--protocol",
                "firmware_v1_raw",
            ],
        )

    def test_genuine_serial_config_and_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            cal_path = Path(tmp) / "cal.json"
            cal_path.write_text("{}", encoding="utf-8")

            env = {
                "SIGNBRIDGE_TRACK": "genuine",
                "SIGNBRIDGE_SOURCE": "serial",
                "SIGNBRIDGE_MODEL_VERSION": "v1",
                "SIGNBRIDGE_PROTOCOL": "firmware_v1_raw",
                "SIGNBRIDGE_SERIAL_PORT": "COM5",
                "SIGNBRIDGE_BAUD": "115200",
                "SIGNBRIDGE_CALIBRATION": str(cal_path),
                "SIGNBRIDGE_PARTICIPANT": "P01",
                "SIGNBRIDGE_SESSION": "S1",
                "SIGNBRIDGE_GLOVE": "G1",
                "SIGNBRIDGE_ADC_ATTENUATION": "11db",
            }
            cfg = server.load_ml_config_from_env(env)
            self.assertEqual(cfg.track, "genuine")
            self.assertEqual(cfg.source, "serial")
            self.assertEqual(cfg.configured_data_source, "genuine_isl_glove")
            self.assertEqual(cfg.serial_port, "COM5")
            self.assertEqual(cfg.baud, 115200)

            cmd = server.build_predictor_command(cfg, python_executable="python")
            self.assertEqual(
                cmd,
                [
                    "python",
                    "-m",
                    "ml.predict",
                    "--track",
                    "genuine",
                    "--model-version",
                    "v1",
                    "--source",
                    "serial",
                    "--protocol",
                    "firmware_v1_raw",
                    "--port",
                    "COM5",
                    "--baud",
                    "115200",
                    "--calibration",
                    str(cal_path),
                    "--participant",
                    "P01",
                    "--session",
                    "S1",
                    "--glove",
                    "G1",
                    "--adc-attenuation",
                    "11db",
                ],
            )

            status = server.create_initial_ml_status(cfg)
            self.assertEqual(status["serial_state"], "connecting")
            self.assertEqual(status["serial_port"], "COM5")
            self.assertEqual(status["configured_data_source"], "genuine_isl_glove")
            self.assertIsNone(status["last_event_data_source"])

    def test_invalid_genuine_configurations_fail_without_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            cal_path = Path(tmp) / "cal.json"
            cal_path.write_text("{}", encoding="utf-8")

            invalid_cases = [
                {"SIGNBRIDGE_TRACK": "genuine", "SIGNBRIDGE_SOURCE": "sim"},
                {"SIGNBRIDGE_TRACK": "simulated", "SIGNBRIDGE_SOURCE": "serial", "SIGNBRIDGE_SERIAL_PORT": "COM5"},
                {"SIGNBRIDGE_TRACK": "genuine", "SIGNBRIDGE_SOURCE": "serial"},
                {
                    "SIGNBRIDGE_TRACK": "genuine",
                    "SIGNBRIDGE_SOURCE": "serial",
                    "SIGNBRIDGE_SERIAL_PORT": "COM5",
                },
                {
                    "SIGNBRIDGE_TRACK": "genuine",
                    "SIGNBRIDGE_SOURCE": "serial",
                    "SIGNBRIDGE_SERIAL_PORT": "COM5",
                    "SIGNBRIDGE_CALIBRATION": str(cal_path),
                },
                {
                    "SIGNBRIDGE_TRACK": "genuine",
                    "SIGNBRIDGE_SOURCE": "serial",
                    "SIGNBRIDGE_SERIAL_PORT": "COM5",
                    "SIGNBRIDGE_CALIBRATION": str(Path(tmp) / "missing.json"),
                    "SIGNBRIDGE_PARTICIPANT": "P01",
                    "SIGNBRIDGE_SESSION": "S1",
                    "SIGNBRIDGE_GLOVE": "G1",
                },
                {
                    "SIGNBRIDGE_TRACK": "genuine",
                    "SIGNBRIDGE_SOURCE": "serial",
                    "SIGNBRIDGE_SERIAL_PORT": "COM5",
                    "SIGNBRIDGE_BAUD": "not_an_int",
                    "SIGNBRIDGE_CALIBRATION": str(cal_path),
                    "SIGNBRIDGE_PARTICIPANT": "P01",
                    "SIGNBRIDGE_SESSION": "S1",
                    "SIGNBRIDGE_GLOVE": "G1",
                },
                {"SIGNBRIDGE_PROTOCOL": "unknown_proto"},
            ]

            for env in invalid_cases:
                with self.subTest(env=env):
                    with self.assertRaises(ValueError):
                        server.load_ml_config_from_env(env)

    def test_serial_stderr_parser_and_health_transitions(self):
        cfg = server.MLStreamConfig(
            track="genuine",
            source="serial",
            model_version="v1",
            protocol="firmware_v1_raw",
            serial_port="COM5",
            baud=115200,
            calibration="cal.json",
            participant="P01",
            session="S1",
            glove="G1",
        )
        server.ml_status.clear()
        server.ml_status.update(server.create_initial_ml_status(cfg))
        server.ml_status["connected"] = True

        # Unrelated log line leaves state untouched
        server.apply_stderr_line("[SignBridgePredictor] model=v1 | data_source=genuine_isl_glove")
        self.assertEqual(server.ml_status["serial_state"], "connecting")
        self.assertIsNone(server.ml_status["last_event_data_source"])

        # Serial connected updates serial_state but does NOT claim an event was received
        server.apply_stderr_line("[serial] connected:COM5@115200")
        self.assertEqual(server.ml_status["serial_state"], "connected")
        self.assertIsNone(server.ml_status["last_error"])
        self.assertIsNone(server.ml_status["last_event_data_source"])

        # Serial disconnected surfaces error without killing subprocess state
        server.apply_stderr_line("[serial] disconnected:COM5:SerialException('device unplugged')")
        self.assertEqual(server.ml_status["serial_state"], "disconnected")
        self.assertEqual(
            server.ml_status["last_error"],
            "disconnected:COM5:SerialException('device unplugged')",
        )

        # Reconnected clears error
        server.apply_stderr_line("[serial] connected:COM5@115200")
        self.assertEqual(server.ml_status["serial_state"], "connected")
        self.assertIsNone(server.ml_status["last_error"])

    def test_health_with_invalid_genuine_env_does_not_fallback_to_simulated(self):
        async def run():
            async with server.lifespan(server.app):
                body = server.health()
                ml = body["ml_stream"]
                self.assertFalse(ml["connected"])
                self.assertEqual(ml["track"], "genuine")
                self.assertEqual(ml["source"], "sim")
                self.assertEqual(ml["configured_data_source"], "genuine_isl_glove")
                self.assertIsNone(ml["last_event_data_source"])
                self.assertIn("cannot use SIGNBRIDGE_SOURCE=sim", ml["last_error"])

        with patch.dict(
            os.environ,
            {"SIGNBRIDGE_TRACK": "genuine", "SIGNBRIDGE_SOURCE": "sim"},
            clear=False,
        ):
            asyncio.run(run())

    def test_mocked_genuine_serial_connected_without_events_keeps_last_event_null(self):
        with tempfile.TemporaryDirectory() as tmp:
            cal_path = Path(tmp) / "cal.json"
            cal_path.write_text("{}", encoding="utf-8")

            class FakeStream:
                def __init__(self, lines):
                    self._lines = list(lines)

                async def readline(self):
                    await asyncio.sleep(0.005)
                    if self._lines:
                        return self._lines.pop(0)
                    return b""

            class FakeProcess:
                def __init__(self):
                    self.returncode = None
                    self.stdout = FakeStream([])
                    self.stderr = FakeStream([b"[serial] connected:COM5@115200\n"])

                async def wait(self):
                    self.returncode = 0
                    return 0

                def terminate(self):
                    self.returncode = 0

                def kill(self):
                    self.returncode = -9

            async def fake_exec(*args, **kwargs):
                return FakeProcess()

            env = {
                "SIGNBRIDGE_TRACK": "genuine",
                "SIGNBRIDGE_SOURCE": "serial",
                "SIGNBRIDGE_MODEL_VERSION": "v1",
                "SIGNBRIDGE_PROTOCOL": "firmware_v1_raw",
                "SIGNBRIDGE_SERIAL_PORT": "COM5",
                "SIGNBRIDGE_BAUD": "115200",
                "SIGNBRIDGE_CALIBRATION": str(cal_path),
                "SIGNBRIDGE_PARTICIPANT": "P01",
                "SIGNBRIDGE_SESSION": "S1",
                "SIGNBRIDGE_GLOVE": "G1",
            }

            async def run():
                async with server.lifespan(server.app):
                    await asyncio.sleep(0.03)
                    ml = server.health()["ml_stream"]
                    self.assertEqual(ml["track"], "genuine")
                    self.assertEqual(ml["source"], "serial")
                    self.assertEqual(ml["serial_state"], "connected")
                    self.assertEqual(ml["serial_port"], "COM5")
                    self.assertEqual(ml["configured_data_source"], "genuine_isl_glove")
                    self.assertIsNone(ml["last_event_data_source"])

            with patch.dict(os.environ, env, clear=False), patch(
                "backend.server.asyncio.create_subprocess_exec", side_effect=fake_exec
            ):
                asyncio.run(run())

    def test_mocked_genuine_serial_subprocess_health_and_stdout_nonblocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            cal_path = Path(tmp) / "cal.json"
            cal_path.write_text("{}", encoding="utf-8")

            sample_event = {
                "session_id": "sess_test",
                "event_id": 999001,
                "gesture": "WATER",
                "confidence": 0.95,
                "text": "Water",
                "language": "en-IN",
                "timestamp_ms": 1500,
                "data_source": "genuine_isl_glove",
                "model_version": "v1",
                "latency_ms": {"feature_ms": 0.2, "model_ms": 0.5, "recognition_lag_ms": 120.0},
            }

            class BlockingStderrStream:
                def __init__(self):
                    self.released = False
                    self._lines = [b"[serial] connected:COM5@115200\n"]
                    self._release_ev = asyncio.Event()

                async def readline(self):
                    if self._lines:
                        return self._lines.pop(0)
                    await self._release_ev.wait()
                    return b""

                def release(self):
                    self.released = True
                    self._release_ev.set()

            class FakeStdoutStream:
                def __init__(self, lines):
                    self._lines = list(lines)

                async def readline(self):
                    await asyncio.sleep(0.005)
                    if self._lines:
                        return self._lines.pop(0)
                    return b""

            proc_holder = {}

            class FakeProcess:
                def __init__(self):
                    self.returncode = None
                    self.stdout = FakeStdoutStream([(json.dumps(sample_event) + "\n").encode("utf-8")])
                    self.stderr = BlockingStderrStream()
                    proc_holder["proc"] = self

                async def wait(self):
                    while self.returncode is None:
                        await asyncio.sleep(0.005)
                    return self.returncode

                def terminate(self):
                    self.returncode = 0
                    self.stderr.release()

                def kill(self):
                    self.returncode = -9
                    self.stderr.release()

            async def fake_exec(*args, **kwargs):
                self.assertEqual(args[0], server.sys.executable)
                self.assertIn("--track", args)
                self.assertIn("genuine", args)
                self.assertIn("--port", args)
                self.assertIn("COM5", args)
                return FakeProcess()

            env = {
                "SIGNBRIDGE_TRACK": "genuine",
                "SIGNBRIDGE_SOURCE": "serial",
                "SIGNBRIDGE_MODEL_VERSION": "v1",
                "SIGNBRIDGE_PROTOCOL": "firmware_v1_raw",
                "SIGNBRIDGE_SERIAL_PORT": "COM5",
                "SIGNBRIDGE_BAUD": "115200",
                "SIGNBRIDGE_CALIBRATION": str(cal_path),
                "SIGNBRIDGE_PARTICIPANT": "P01",
                "SIGNBRIDGE_SESSION": "S1",
                "SIGNBRIDGE_GLOVE": "G1",
            }

            async def run():
                async with server.lifespan(server.app):
                    await asyncio.sleep(0.05)
                    ml = server.health()["ml_stream"]
                    self.assertTrue(ml["connected"])
                    self.assertEqual(ml["track"], "genuine")
                    self.assertEqual(ml["source"], "serial")
                    self.assertEqual(ml["serial_state"], "connected")
                    self.assertEqual(ml["serial_port"], "COM5")
                    self.assertEqual(ml["configured_data_source"], "genuine_isl_glove")
                    self.assertEqual(ml["last_event_data_source"], "genuine_isl_glove")
                    self.assertEqual(ml["last_event_id"], 999001)
                    proc_holder["proc"].terminate()

            with patch.dict(os.environ, env, clear=False), patch(
                "backend.server.asyncio.create_subprocess_exec", side_effect=fake_exec
            ):
                asyncio.run(run())


if __name__ == "__main__":
    unittest.main()
