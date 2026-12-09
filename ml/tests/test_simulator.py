"""Stage 2 tests for ml/simulator.py: SIM_ namespace, static/dynamic signals, faults, and replay."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from ml.protocol import parse_sensor_line
from ml.simulator import (
    FaultConfig,
    VirtualGloveSimulator,
    generate_simulated_sessions,
    generate_sample_mock_events,
    replay_jsonl_lines,
)


def test_simulator_enforces_sim_namespace_for_foreground_gestures() -> None:
    sim = VirtualGloveSimulator(seed=42)
    with pytest.raises(ValueError, match="SIM_"):
        list(sim.stream_trial("WATER", duration_ms=1000))  # Genuine ISL name forbidden in sim!

    lines = list(sim.stream_trial("SIM_WORD_01", duration_ms=1000))
    assert len(lines) >= 45
    pkt, err = parse_sensor_line(lines[0])
    assert err is None and pkt is not None


def test_simulator_static_vs_dynamic_archetypes_and_determinism() -> None:
    sim_a = VirtualGloveSimulator(seed=123)
    sim_b = VirtualGloveSimulator(seed=123)
    lines_a = list(sim_a.stream_trial("SIM_STATIC_01", duration_ms=1500))
    lines_b = list(sim_b.stream_trial("SIM_STATIC_01", duration_ms=1500))
    assert lines_a == lines_b

    static_vals = np.array([parse_sensor_line(l)[0].values for l in lines_a])  # type: ignore[union-attr]
    dyn_lines = list(VirtualGloveSimulator(seed=123).stream_trial("SIM_DYNAMIC_01", duration_ms=1500))
    dyn_vals = np.array([parse_sensor_line(l)[0].values for l in dyn_lines])  # type: ignore[union-attr]

    # Dynamic gesture has substantially higher gyro activity than static posture
    assert np.std(dyn_vals[:, 8:11]) > np.std(static_vals[:, 8:11]) * 3.0


def test_simulator_fault_injection_modes_and_replay(tmp_path: Path) -> None:
    faults = FaultConfig(
        drop_prob=0.10,
        corrupt_prob=0.10,
        disconnect_at_index=15,
        disconnect_gap_ms=400,
        reset_at_index=30,
        backwards_at_index=22,
        stuck_channels={0: 0.42},
        saturated_channels={1: 1.0},
    )
    sim = VirtualGloveSimulator(seed=9, sample_rate_hz=50.0, faults=faults)
    lines = list(sim.stream_trial("SIM_WORD_02", duration_ms=2000))

    parsed = []
    corrupt_count = 0
    for line in lines:
        pkt, err = parse_sensor_line(line)
        if err is not None:
            corrupt_count += 1
        elif pkt is not None:
            parsed.append(pkt)

    assert corrupt_count >= 1
    assert len(parsed) < 100  # Drops occurred
    # Stuck channel 0 == 0.42 and saturated channel 1 == 1.0 across all valid packets
    assert all(abs(p.values[0] - 0.42) < 1e-6 for p in parsed)
    assert all(abs(p.values[1] - 1.0) < 1e-6 for p in parsed)

    # Check disconnect gap (>350 ms), backwards jump, and timestamp reset near 0 all occurred
    ts = [p.timestamp_ms for p in parsed]
    diffs = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]
    assert any(d >= 400 for d in diffs)
    assert any(d < 0 for d in diffs)
    assert min(ts[10:]) < 100  # Reset back near boot zero

    # Save & replay
    log_path = tmp_path / "session.jsonl"
    log_path.write_text("".join(lines), encoding="utf-8")
    replayed = list(replay_jsonl_lines(log_path))
    assert replayed == lines


def test_generate_simulated_sessions_and_member4_mock_events(tmp_path: Path) -> None:
    manifest = generate_simulated_sessions(
        tmp_path / "sim_data",
        words=["SIM_WORD_01", "SIM_WORD_02", "SIM_WORD_03"],
        trials_per_split={"train": 3, "val": 2, "test": 2},
        seed=7,
    )
    assert manifest["data_source"] == "simulated"
    assert (tmp_path / "sim_data" / "manifest.json").is_file()

    events = generate_sample_mock_events(n_events=4, seed=7)
    assert len(events) == 4
    for raw in events:
        ev = json.loads(raw)
        assert ev["data_source"] == "simulated"
        assert ev["gesture"].startswith("SIM_")
        assert ev["language"] == "en-IN"
        assert isinstance(ev["event_id"], int)
