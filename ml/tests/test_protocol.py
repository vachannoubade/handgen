"""Stage 1 tests for ml/protocol.py: JSONL parsing, provenance guards, and monotonic event IDs."""

from __future__ import annotations

from pathlib import Path
import pytest

from ml.protocol import (
    ALL_CHANNELS,
    MonotonicEventIdGenerator,
    PredictionEvent,
    ProvenanceError,
    load_labels_config,
    parse_sensor_line,
    validate_data_source,
)


def test_parse_valid_jsonl_packet() -> None:
    line = '{"timestamp_ms":1200,"flex":[0.12,0.25,0.32,0.40,0.18],"accel":[0.2,0.1,9.81],"gyro":[0.01,-0.02,0.03]}\r\n'
    pkt, err = parse_sensor_line(line)
    assert err is None
    assert pkt is not None
    assert pkt.timestamp_ms == 1200
    assert len(pkt.values) == len(ALL_CHANNELS) == 11
    assert pkt.values[0] == pytest.approx(0.12)
    assert pkt.values[7] == pytest.approx(9.81)
    assert pkt.raw_bytes == len(line.encode("utf-8"))


@pytest.mark.parametrize(
    "bad_line,expected_err",
    [
        ("", "empty"),
        ("   \r\n", "empty"),
        ("# ESP32 boot complete\n", "comment"),
        ("{truncated_json", "invalid_json"),
        ('["not","an","object"]', "invalid_json"),
        ('{"timestamp_ms":100,"flex":[0,0,0,0,0],"accel":[0,0,9.8]}', "missing_field"),
        ('{"timestamp_ms":100,"flex":[0,0,0,0],"accel":[0,0,9.8],"gyro":[0,0,0]}', "wrong_shape"),
        ('{"timestamp_ms":-5,"flex":[0,0,0,0,0],"accel":[0,0,9.8],"gyro":[0,0,0]}', "invalid_timestamp"),
        ('{"timestamp_ms":1.5,"flex":[0,0,0,0,0],"accel":[0,0,9.8],"gyro":[0,0,0]}', "invalid_timestamp"),
        ('{"timestamp_ms":100,"flex":[NaN,0,0,0,0],"accel":[0,0,9.8],"gyro":[0,0,0]}', "non_finite"),
        ('{"timestamp_ms":100,"flex":[0,0,0,0,0],"accel":[0,0,1e6],"gyro":[0,0,0]}', "implausible_value"),
    ],
)
def test_parse_rejects_corrupted_or_invalid_lines(bad_line: str, expected_err: str) -> None:
    pkt, err = parse_sensor_line(bad_line)
    assert pkt is None
    assert err == expected_err


def test_provenance_validation_never_assumes_missing_is_genuine() -> None:
    assert validate_data_source("simulated") == "simulated"
    assert validate_data_source("genuine_isl_glove", require_genuine=True) == "genuine_isl_glove"
    with pytest.raises(ProvenanceError):
        validate_data_source(None)
    with pytest.raises(ProvenanceError):
        validate_data_source("unknown_origin")
    with pytest.raises(ProvenanceError):
        validate_data_source("simulated", require_genuine=True)


def test_event_id_strictly_monotonic_across_restarts(tmp_path: Path) -> None:
    state_file = tmp_path / "event_state.json"
    gen1 = MonotonicEventIdGenerator(state_path=state_file)
    id1 = gen1.next_id()
    id2 = gen1.next_id()
    assert isinstance(id1, int) and id2 > id1

    # Simulate service restart in the exact same millisecond
    gen2 = MonotonicEventIdGenerator(state_path=state_file)
    id3 = gen2.next_id()
    assert id3 > id2
    assert gen2.session_id != gen1.session_id


def test_prediction_event_contract_fields() -> None:
    ev = PredictionEvent(
        session_id="sess_test",
        event_id=1796811300450,
        gesture="WATER",
        confidence=0.935,
        text="Water",
        language="en-IN",
        timestamp_ms=2400,
        data_source="simulated",
        model_version="sim_v1",
        latency_ms={"feature_ms": 0.2, "model_ms": 1.1, "recognition_lag_ms": 200.0},
    )
    payload = ev.to_dict()
    assert payload["gesture"] == "WATER"
    assert payload["text"] == "Water"
    assert payload["language"] == "en-IN"
    assert payload["event_id"] == 1796811300450
    assert payload["data_source"] == "simulated"

    cfg = load_labels_config()
    assert cfg.phase_words("C")[:3] == ["HELLO", "YES", "WATER"]
    assert cfg.text_for("WATER") == "Water"
    assert cfg.is_background("IDLE") and cfg.is_background("OTHER")
