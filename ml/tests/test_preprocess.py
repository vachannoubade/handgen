"""Stage 1 tests for ml/preprocess.py: polarity-aware calibration, stream sanitization, and 0.5-2.0s resampling."""

from __future__ import annotations

import numpy as np
import pytest

from ml.preprocess import (
    CalibrationError,
    CalibrationProfile,
    RollingSensorBuffer,
    resample_window,
    slice_trial_windows,
    window_sample_count,
)
from ml.protocol import SensorPacket


def test_calibration_handles_both_increasing_and_decreasing_flex_polarity() -> None:
    rng = np.random.default_rng(0)
    # Channels 0..2 increase on bend (0.2 -> 0.8); channels 3..4 DECREASE on bend (0.85 -> 0.15)
    open_flex = np.tile([0.20, 0.20, 0.20, 0.85, 0.85], (40, 1)) + rng.normal(0, 0.002, (40, 5))
    fist_flex = np.tile([0.80, 0.80, 0.80, 0.15, 0.15], (40, 1)) + rng.normal(0, 0.002, (40, 5))
    rest_imu = np.tile([0.1, -0.1, 9.81, 0.05, -0.03, 0.02], (40, 1))

    open_full = np.hstack([open_flex, rest_imu])
    fist_full = np.hstack([fist_flex, rest_imu])

    prof = CalibrationProfile.from_recordings(
        open_samples=open_full,
        fist_samples=fist_full,
        rest_samples=open_full,
        input_scale_mode="firmware_0_1",
        participant_id="P01",
        session_id="S1",
    )

    cal_open = prof.apply_array(open_full)
    cal_fist = prof.apply_array(fist_full)

    # Regardless of increasing or decreasing sensor polarity, open -> ~0.0 and fist -> ~1.0
    assert np.allclose(cal_open[:, :5].mean(axis=0), 0.0, atol=0.02)
    assert np.allclose(cal_fist[:, :5].mean(axis=0), 1.0, atol=0.02)
    # Rest gyro bias removed
    assert np.allclose(cal_open[:, 8:11].mean(axis=0), 0.0, atol=1e-6)


def test_calibration_rejects_unresponsive_sensor_and_blocks_double_calibration() -> None:
    flat = np.tile([0.5, 0.2, 0.2, 0.2, 0.2, 0, 0, 9.81, 0, 0, 0], (30, 1))
    fist = np.tile([0.5, 0.8, 0.8, 0.8, 0.8, 0, 0, 9.81, 0, 0, 0], (30, 1))  # thumb stuck at 0.5!
    with pytest.raises(CalibrationError, match="flex_thumb"):
        CalibrationProfile.from_recordings(flat, fist, flat, input_scale_mode="firmware_0_1")

    good_open = np.tile([0.1, 0.1, 0.1, 0.1, 0.1, 0, 0, 9.81, 0, 0, 0], (30, 1))
    prof = CalibrationProfile.from_recordings(good_open, fist, good_open, input_scale_mode="firmware_0_1")
    with pytest.raises(CalibrationError, match="[Dd]ouble"):
        prof.apply_array(good_open, already_calibrated=True)


@pytest.mark.parametrize("duration_ms,expected_n", [(500, 25), (1000, 50), (1500, 75), (2000, 100)])
def test_configurable_window_resampling_and_batch_stream_parity(duration_ms: int, expected_n: int) -> None:
    assert window_sample_count(duration_ms) == expected_n
    # Simulate slightly jittery ~48 Hz timestamps over 2500 ms with a 2-packet (60 ms) drop
    rng = np.random.default_rng(7)
    dt = rng.integers(18, 24, size=125)
    t_ms = np.cumsum(dt)
    # Drop two consecutive samples in the middle (~60 ms gap, well within 150 ms interpolation ceiling)
    keep = np.ones(len(t_ms), dtype=bool)
    keep[40:42] = False
    t_ms = t_ms[keep]
    vals = np.column_stack([np.sin(t_ms / 300.0 + i * 0.2) for i in range(11)])

    batch_wins = slice_trial_windows(t_ms, vals, window_duration_ms=duration_ms, hop_ms=200)
    assert batch_wins.ndim == 3 and batch_wins.shape[1:] == (expected_n, 11)
    assert len(batch_wins) >= 2

    # Direct resample at exact same endpoint matches batch window byte-for-byte
    t_end = int(t_ms[0] + duration_ms)
    mask = t_ms <= t_end
    direct = resample_window(t_ms[mask], vals[mask], window_duration_ms=duration_ms, window_end_ms=t_end)
    assert direct is not None
    assert np.allclose(direct, batch_wins[0])


def test_rolling_buffer_handles_timestamp_reset_backwards_time_and_disconnects() -> None:
    buf = RollingSensorBuffer(window_duration_ms=1000, max_gap_ms=250)
    base_vals = (0.1, 0.2, 0.3, 0.4, 0.5, 0.0, 0.0, 9.81, 0.0, 0.0, 0.0)

    # Feed 40 samples (800 ms) -> incomplete 1000 ms window
    for i in range(40):
        status = buf.push(SensorPacket(1000 + i * 20, base_vals, 100))
        assert status == "ok"
    assert buf.extract_latest_window() is None

    # Backwards timestamp (jitter/reorder) -> rejected safely without wiping valid history
    assert buf.push(SensorPacket(1760, base_vals, 100)) == "backwards_timestamp"
    assert len(buf) == 40

    # Complete the 1000 ms span -> window available!
    for i in range(40, 55):
        buf.push(SensorPacket(1000 + i * 20, base_vals, 100))
    win = buf.extract_latest_window()
    assert win is not None and win.shape == (50, 11)

    # Large disconnect gap (500 ms) -> flushes stale buffer and restarts cleanly
    assert buf.push(SensorPacket(2700, base_vals, 100)) == "gap_reset"
    assert len(buf) == 1 and buf.extract_latest_window() is None

    # Advance high, then simulate ESP32 reboot (timestamp drops back near 0)
    for i in range(1, 30):
        buf.push(SensorPacket(2700 + i * 20, base_vals, 100))
    assert buf.push(SensorPacket(20, base_vals, 100)) == "timestamp_reset"
    assert len(buf) == 1
