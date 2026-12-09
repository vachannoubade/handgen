"""Persistent serial ownership, bounded newline framing and USB reconnect recovery."""
from __future__ import annotations

from queue import Empty, Full, Queue
from threading import Event, Thread
import time
from typing import Callable, Iterator

from ml.protocol import BAUD_RATE

MAX_FRAME = 2048


def iter_serial_lines(port: str, *, baud: int = BAUD_RATE, timeout_s: float = 0.1,
                      duration_s: float | None = None, reconnect: bool = True,
                      reconnect_poll_s: float = 0.5, on_status: Callable[[str], None] | None = None,
                      stop: Event | None = None) -> Iterator[str]:
    try:
        import serial
    except ImportError as exc:
        raise RuntimeError("Install pyserial from ml/requirements.txt for physical USB input.") from exc
    if not 0 < timeout_s <= 1:
        raise ValueError("Serial read timeout must be between zero and one second.")
    deadline = float("inf") if duration_s is None else time.monotonic() + duration_s
    stop = stop if stop is not None else Event()
    while not stop.is_set() and time.monotonic() < deadline:
        ser = serial.Serial(port=None, baudrate=baud, timeout=timeout_s)
        try:
            ser.dtr = False
            ser.rts = False
            ser.port = port
            ser.open()
            if on_status:
                on_status(f"connected:{port}@{baud}")
            frame = bytearray()
            discarding = False
            while not stop.is_set() and time.monotonic() < deadline:
                chunk = ser.read_until(b"\n", size=MAX_FRAME + 1)
                if not chunk:
                    continue
                complete = chunk.endswith(b"\n")
                if len(frame) + len(chunk) > MAX_FRAME:
                    discarding = True
                    frame.clear()
                if not discarding:
                    frame.extend(chunk)
                if complete:
                    if not discarding:
                        try:
                            line = frame.decode("utf-8")
                        except UnicodeDecodeError:
                            line = None
                        if line is not None:
                            yield line
                    frame.clear()
                    discarding = False
        except (OSError, serial.SerialException) as exc:
            if on_status:
                on_status(f"disconnected:{port}:{exc}")
            if not reconnect:
                raise
        finally:
            ser.close()
        stop.wait(max(0, min(reconnect_poll_s, deadline - time.monotonic())))


class SerialFeed:
    """One bounded reader thread per owner. Only the consumer accesses GUI state."""

    def __init__(self, port: str, baud: int = BAUD_RATE):
        self.port = port
        self.baud = baud
        self.stop = Event()
        self.messages: Queue[tuple[str, str]] = Queue(maxsize=512)
        self.thread = Thread(target=self._read, name="SignBridge serial")

    def _publish(self, kind, value):
        if kind == "status" and not value.startswith("connected:"):
            while True:
                try:
                    self.messages.get_nowait()
                except Empty:
                    break
        try:
            self.messages.put_nowait((kind, value))
        except Full:
            # Backpressure interrupts a trial explicitly. A stalled GUI must
            # never save an apparently continuous recording across lost packets.
            while True:
                try:
                    self.messages.get_nowait()
                except Empty:
                    break
            self.messages.put_nowait(("status", "overrun: recording interrupted"))

    def _read(self):
        try:
            for line in iter_serial_lines(self.port, baud=self.baud, stop=self.stop,
                                          on_status=lambda msg: self._publish("status", msg)):
                self._publish("line", line)
        except Exception as exc:
            self._publish("status", f"error:{exc}")

    def __enter__(self):
        self.thread.start()
        return self

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)
        if self.thread.is_alive():
            raise RuntimeError("Serial driver did not release the port within two seconds.")

    def __exit__(self, *_):
        self.close()

    def capture(self, duration_s: float) -> list[str]:
        # Exclude readings queued while the last CLI trial was being saved.
        for _ in range(self.messages.qsize()):
            try:
                self.messages.get_nowait()
            except Empty:
                break
        lines = []
        end = time.monotonic() + duration_s
        while time.monotonic() < end:
            try:
                kind, value = self.messages.get(timeout=max(0, end - time.monotonic()))
            except Empty:
                break
            if kind == "line":
                lines.append(value)
            elif not value.startswith("connected:"):
                raise RuntimeError(f"Capture interrupted. Check USB and repeat trial. {value}")
        return lines
