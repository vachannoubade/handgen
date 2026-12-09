"""Drive actual Tk widgets and the serial reader with a controllable transport."""
import time
import _tkinter
import tkinter as tk
from tkinter import messagebox, ttk

import pytest
import serial

from ml.collect_data import run_tkinter_dashboard
from ml.serial_io import iter_serial_lines


def pump_tk(root):
    """Bound event dispatch even when a visible Windows desktop has a paint backlog."""
    for _ in range(64):
        if not root.tk.dooneevent(_tkinter.DONT_WAIT):
            break


def test_fragment_timeout_corruption_disconnect_and_release(monkeypatch):
    opened = []
    class Port:
        def __init__(self, port=None, **kwargs):
            self.port = port
            self.dtr = self.rts = True
            self.closed = False
            self.chunks = iter([b'{"n":', b'', b'1}\n', b'x'*5000, b'junk\n',
                                b'\xff\n', b'partial'] if not opened else [b'good\n'])
            if port:
                opened.append(self)

        def open(self):
            assert not self.dtr and not self.rts
            opened.append(self)

        def read_until(self, *args, **kwargs):
            try:
                return next(self.chunks)
            except StopIteration:
                raise serial.SerialException("unplugged")

        readline = read_until

        def close(self):
            self.closed = True

    monkeypatch.setattr(serial, "Serial", Port)
    statuses = []
    stream = iter_serial_lines("COM_TEST", reconnect_poll_s=0, on_status=statuses.append)
    try:
        assert next(stream).strip() == '{"n":1}'
        assert next(stream).strip() == 'good'
    finally:
        stream.close()
    assert len(opened) == 2 and all(p.closed for p in opened)
    assert any(s.startswith("disconnected") for s in statuses)


def widgets(parent):
    for child in parent.winfo_children():
        yield child
        yield from widgets(child)


def test_real_tk_simulated_workflow(tmp_path, monkeypatch):
    errors = []
    monkeypatch.setattr(messagebox, "askokcancel", lambda *a: True)
    monkeypatch.setattr(messagebox, "showerror", lambda title, msg: errors.append(str(msg)))
    def drive(root):
        def button(text):
            return next(w for w in widgets(root) if isinstance(w, ttk.Button) and w["text"] == text)
        def wait_for(check, seconds=14):
            end = time.monotonic() + seconds
            while not check() and time.monotonic() < end:
                pump_tk(root)
                time.sleep(.008)
            assert check(), errors
        try:
            pump_tk(root)
            next(w for w in widgets(root) if isinstance(w, ttk.Checkbutton)).invoke()
            button("Confirm Consent").invoke()
            button("Guided Calibration").invoke()
            wait_for(lambda: bool(list(tmp_path.rglob("P01_S1_train.json"))) or errors)
            assert not errors
            phase = next(w for w in widgets(root) if isinstance(w, ttk.Combobox) and "E" in w["values"])
            phase.set("C")
            phase.event_generate("<<ComboboxSelected>>")
            pump_tk(root)
            assert any(isinstance(w, ttk.Combobox) and "SIM_WORD_10" in w["values"] for w in widgets(root))
            dur = next(w for w in widgets(root) if isinstance(w, ttk.Spinbox))
            dur.set("600")
            def staged():
                return any(isinstance(w,ttk.Label) and w.cget("text").startswith("Staged ") for w in widgets(root))
            button("Stop Monitoring").invoke()
            assert _find_monitor_status(root) == "Stopped"
            button("Countdown & Record").invoke()
            wait_for(staged)
            assert _find_monitor_status(root) == "Stopped"
            button("Reject & Repeat").invoke()
            wait_for(staged)
            button("Save Trial").invoke()
            assert len(list(tmp_path.rglob("*.csv"))) == 1
            assert not errors
            assert any(isinstance(w,ttk.Combobox) and "latest" in w["values"] for w in widgets(root))
        finally:
            root.destroy()
    monkeypatch.setattr(tk.Tk, "mainloop", drive)
    run_tkinter_dashboard(data_root=tmp_path, models_root=tmp_path / "models")



def test_genuine_live_check_requires_active_calibration(tmp_path, monkeypatch):
    errors, launches = [], []
    monkeypatch.setattr(messagebox, "showerror", lambda title, msg: errors.append(str(msg)))
    from types import SimpleNamespace
    import subprocess
    def record_launch(cmd, **kwargs):
        launches.append(cmd)
        return SimpleNamespace(stdout="", stderr="", returncode=0)
    monkeypatch.setattr(subprocess, "run", record_launch)
    def drive(root):
        try:
            pump_tk(root)
            mode = next(w for w in widgets(root) if isinstance(w, ttk.Combobox)
                        and "genuine_isl_glove" in w["values"])
            mode.set("genuine_isl_glove")
            mode.event_generate("<<ComboboxSelected>>")
            pump_tk(root)
            next(w for w in widgets(root) if isinstance(w,ttk.Button)
                 and w["text"] == "3s Live Predict Check").invoke()
            assert errors and not launches
        finally:
            root.destroy()
    monkeypatch.setattr(tk.Tk, "mainloop", drive)
    run_tkinter_dashboard(data_root=tmp_path, models_root=tmp_path / "models")

def test_persistent_reader_two_captures_reconnect_and_shutdown(monkeypatch):
    from ml.serial_io import SerialFeed
    opened = []
    disconnect = set()
    class Port:
        def __init__(self, **kwargs):
            self.closed = False
            self.number = len(opened)

        def open(self):
            assert self.dtr is self.rts is False
            opened.append(self)

        def read_until(self, *args, **kwargs):
            time.sleep(.005)
            if self.number in disconnect:
                raise serial.SerialException("USB unplugged")
            return b"reading\n"

        def close(self):
            self.closed = True

    monkeypatch.setattr(serial, "Serial", Port)
    with SerialFeed("COM_FIXTURE") as feed:
        assert feed.capture(.06) and feed.capture(.06)
        assert len(opened) == 1 and not opened[0].closed
        disconnect.add(0)
        with pytest.raises(RuntimeError, match="interrupted"):
            feed.capture(.1)
        assert feed.capture(.9)
        assert len(opened) == 2 and opened[0].closed
    assert all(p.closed for p in opened) and not feed.thread.is_alive()


def test_genuine_gui_passes_selected_registry_version_and_wearer_profile(tmp_path, monkeypatch):
    # In-memory wiring probe only. No genuine trial or model file is created.
    from types import SimpleNamespace
    from ml import collect_data, predict
    engines = []
    original = collect_data.CollectorEngine
    def create_engine(**kwargs):
        engine = original(**kwargs)
        engines.append(engine)
        return engine
    monkeypatch.setattr(collect_data, "CollectorEngine", create_engine)
    errors = []
    monkeypatch.setattr(messagebox, "showerror", lambda title, msg: errors.append(str(msg)))
    calls = []
    def load(registry, version, calibration):
        calls.append((registry.track, version, calibration))
        return SimpleNamespace(data_source="genuine_isl_glove", model_version=version)
    monkeypatch.setattr(predict.SignBridgePredictor, "from_registry", load)
    from ml.registry import ModelRegistry
    monkeypatch.setattr(ModelRegistry, "list_versions", lambda reg: {"v_fixture":{}} if reg.track=="genuine" else {})
    def drive(root):
        try:
            pump_tk(root)
            mode = next(w for w in widgets(root) if isinstance(w,ttk.Combobox)
                        and "genuine_isl_glove" in w["values"])
            mode.set("genuine_isl_glove")
            mode.event_generate("<<ComboboxSelected>>")
            pump_tk(root)
            profile = object()
            engines[-1].calibration = profile
            versions = next(w for w in widgets(root) if isinstance(w,ttk.Combobox)
                            and "v_fixture" in w["values"])
            versions.set("v_fixture")
            next(w for w in widgets(root) if isinstance(w,ttk.Button)
                 and w["text"] == "3s Live Predict Check").invoke()
            assert calls == [("genuine","v_fixture",profile)]
            assert errors and "Connect" in errors[0]
        finally:
            root.destroy()
    monkeypatch.setattr(tk.Tk, "mainloop", drive)
    run_tkinter_dashboard(data_root=tmp_path, models_root=tmp_path/"models")


def test_record_failure_returns_to_ready_and_phase_preserves_consent(tmp_path, monkeypatch):
    from ml import collect_data
    engines = []
    original = collect_data.CollectorEngine
    def create_engine(**kwargs):
        engine = original(**kwargs)
        engines.append(engine)
        return engine
    monkeypatch.setattr(collect_data, "CollectorEngine", create_engine)
    errors = []
    monkeypatch.setattr(messagebox, "showerror", lambda title, msg: errors.append(str(msg)))
    def drive(root):
        try:
            pump_tk(root)
            def button(text):
                return next(w for w in widgets(root) if isinstance(w,ttk.Button) and w["text"]==text)
            button("Countdown & Record").invoke()
            assert errors and any(isinstance(w,ttk.Label) and w["text"].startswith("Ready to retry")
                                  for w in widgets(root))
            next(w for w in widgets(root) if isinstance(w,ttk.Checkbutton)).invoke()
            button("Confirm Consent").invoke()
            engine = engines[-1]
            phase = next(w for w in widgets(root) if isinstance(w,ttk.Combobox) and "E" in w["values"])
            phase.set("B")
            phase.event_generate("<<ComboboxSelected>>")
            pump_tk(root)
            assert engines[-1] is engine and engine.consent_recorded and engine.participant_id == "P01"
        finally:
            root.destroy()
    monkeypatch.setattr(tk.Tk, "mainloop", drive)
    run_tkinter_dashboard(data_root=tmp_path, models_root=tmp_path/"models")


def _find_monitor_status(root) -> str:
    for w in widgets(root):
        if isinstance(w, ttk.Label) and str(w.cget("text")) in ("Running", "Paused", "Stopped", "Disconnected"):
            return str(w.cget("text"))
    raise AssertionError("Monitor status label not found")


def _channel_snapshot(root) -> list[str]:
    vals = []
    for w in widgets(root):
        if isinstance(w, ttk.Label) and str(w.cget("relief")) == "sunken" and int(w.cget("width") or 0) == 8:
            vals.append(str(w.cget("text")))
    assert len(vals) == 11, f"Expected 11 channel labels, found {len(vals)}"
    return vals


def test_studio_does_not_autostart_simulated_stream_on_launch(tmp_path, monkeypatch):
    def drive(root):
        try:
            end = time.monotonic() + 0.12
            while time.monotonic() < end:
                pump_tk(root)
                time.sleep(0.01)
            assert _find_monitor_status(root) == "Stopped"
            assert all(v == "--" for v in _channel_snapshot(root))
        finally:
            root.destroy()
    monkeypatch.setattr(tk.Tk, "mainloop", drive)
    run_tkinter_dashboard(data_root=tmp_path, models_root=tmp_path / "models")


def test_start_pause_freeze_during_recording_and_stop_monitoring(tmp_path, monkeypatch):
    errors = []
    monkeypatch.setattr(messagebox, "showerror", lambda title, msg: errors.append(str(msg)))

    def drive(root):
        def button(text):
            return next(w for w in widgets(root) if isinstance(w, ttk.Button) and w["text"] == text)

        def wait_for(check, seconds=12):
            end = time.monotonic() + seconds
            while not check() and time.monotonic() < end:
                pump_tk(root)
                time.sleep(0.008)
            assert check(), errors

        try:
            pump_tk(root)
            assert _find_monitor_status(root) == "Stopped"

            # Start Monitoring begins live updates
            button("Start Monitoring").invoke()
            assert _find_monitor_status(root) == "Running"
            wait_for(lambda: all(v != "--" for v in _channel_snapshot(root)), seconds=2)

            # Pause Monitoring freezes displayed readings
            button("Pause Monitoring").invoke()
            assert _find_monitor_status(root) == "Paused"
            frozen = _channel_snapshot(root)
            end = time.monotonic() + 0.12
            while time.monotonic() < end:
                pump_tk(root)
                time.sleep(0.01)
            assert _channel_snapshot(root) == frozen

            # Recording succeeds while display remains paused/frozen
            next(w for w in widgets(root) if isinstance(w, ttk.Checkbutton)).invoke()
            button("Confirm Consent").invoke()
            next(w for w in widgets(root) if isinstance(w, ttk.Spinbox)).set("600")
            button("Countdown & Record").invoke()
            wait_for(
                lambda: any(isinstance(w, ttk.Label) and w.cget("text").startswith("Staged ") for w in widgets(root))
            )
            assert _find_monitor_status(root) == "Paused"
            assert _channel_snapshot(root) == frozen
            button("Save Trial").invoke()
            assert len(list(tmp_path.rglob("*.csv"))) == 1

            # Resume live display, then Stop Monitoring cleanly when idle
            button("Start Monitoring").invoke()
            assert _find_monitor_status(root) == "Running"
            wait_for(lambda: _channel_snapshot(root) != frozen, seconds=2)
            button("Stop Monitoring").invoke()
            assert _find_monitor_status(root) == "Stopped"
            after_stop = _channel_snapshot(root)
            end = time.monotonic() + 0.12
            while time.monotonic() < end:
                pump_tk(root)
                time.sleep(0.01)
            assert _channel_snapshot(root) == after_stop
            assert not errors
        finally:
            root.destroy()

    monkeypatch.setattr(tk.Tk, "mainloop", drive)
    run_tkinter_dashboard(data_root=tmp_path, models_root=tmp_path / "models")


def test_stop_monitoring_requires_confirmation_during_active_capture_or_calibration(tmp_path, monkeypatch):
    errors = []
    prompts = []
    answer = {"confirm": False}
    monkeypatch.setattr(messagebox, "showerror", lambda title, msg: errors.append(str(msg)))

    def fake_confirm(title, msg):
        prompts.append((title, msg))
        return answer["confirm"]

    monkeypatch.setattr(messagebox, "askokcancel", fake_confirm)

    def drive(root):
        def button(text):
            return next(w for w in widgets(root) if isinstance(w, ttk.Button) and w["text"] == text)

        try:
            pump_tk(root)
            next(w for w in widgets(root) if isinstance(w, ttk.Checkbutton)).invoke()
            button("Confirm Consent").invoke()
            button("Countdown & Record").invoke()
            pump_tk(root)
            assert _find_monitor_status(root) == "Running"

            # Declining confirmation keeps monitoring and active recording running
            answer["confirm"] = False
            button("Stop Monitoring").invoke()
            pump_tk(root)
            assert len(prompts) == 1
            assert _find_monitor_status(root) == "Running"

            # Accepting confirmation cancels recording and stops monitoring
            answer["confirm"] = True
            button("Stop Monitoring").invoke()
            pump_tk(root)
            assert len(prompts) == 2
            assert _find_monitor_status(root) == "Stopped"
            assert not errors
        finally:
            root.destroy()

    monkeypatch.setattr(tk.Tk, "mainloop", drive)
    run_tkinter_dashboard(data_root=tmp_path, models_root=tmp_path / "models")


def test_genuine_mode_shows_disconnected_and_clean_shutdown_no_threads(tmp_path, monkeypatch):
    import threading

    def drive(root):
        try:
            pump_tk(root)
            mode = next(
                w for w in widgets(root) if isinstance(w, ttk.Combobox) and "genuine_isl_glove" in w["values"]
            )
            mode.set("genuine_isl_glove")
            mode.event_generate("<<ComboboxSelected>>")
            pump_tk(root)
            assert _find_monitor_status(root) == "Disconnected"
        finally:
            root.destroy()

    monkeypatch.setattr(tk.Tk, "mainloop", drive)
    run_tkinter_dashboard(data_root=tmp_path, models_root=tmp_path / "models")
    assert not any(t.name == "SignBridge serial" and t.is_alive() for t in threading.enumerate())


def test_async_training_completion_does_not_clobber_active_recording_status(tmp_path: Path, monkeypatch) -> None:
    from ml import collect_data
    import subprocess

    class DummyProc:
        def __init__(self):
            self.returncode = 0
            self.calls = 0

        def poll(self):
            self.calls += 1
            return 0 if self.calls >= 2 else None

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: DummyProc())

    def drive(root):
        def button(text):
            return next(w for w in widgets(root) if isinstance(w, ttk.Button) and w["text"] == text)

        try:
            pump_tk(root)
            next(w for w in widgets(root) if isinstance(w, ttk.Checkbutton)).invoke()
            button("Confirm Consent").invoke()
            button("Train Phase Model").invoke()
            button("Countdown & Record").invoke()
            end = time.monotonic() + 0.25
            while time.monotonic() < end:
                pump_tk(root)
                time.sleep(0.01)
            # Active countdown/recording status must NOT be overwritten by "Training completed."
            assert not any(
                isinstance(w, ttk.Label) and str(w.cget("text")).startswith("Training completed.")
                for w in widgets(root)
            )
            button("Stop Monitoring").invoke()
        finally:
            root.destroy()

    monkeypatch.setattr(tk.Tk, "mainloop", drive)
    monkeypatch.setattr(messagebox, "askokcancel", lambda *a: True)
    run_tkinter_dashboard(data_root=tmp_path, models_root=tmp_path / "models")
