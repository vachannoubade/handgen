import json

import numpy as np
import pytest

from ml.collect_data import CollectorEngine
from ml.dataset import audit_dataset_integrity, load_dataset_trials, load_trial_pair
from ml.firmware_adapter import format_firmware_v1_jsonl
from ml.preprocess import CalibrationError
from ml.protocol import ProvenanceError, parse_sensor_line
from ml.simulator import save_trial_files


def test_raw_first_requires_explicit_protocol():
    line = format_firmware_v1_jsonl(10, 0, [500]*5, [0]*6)
    assert parse_sensor_line(line)[0] is None


def test_existing_trial_survives_repeat_write(tmp_path):
    args = dict(trial_id="trial", gesture="IDLE", timestamps_ms=np.arange(30)*20,
                values=np.zeros((30, 11)), participant_id="P01", session_id="S1",
                data_source="simulated", split="train", consent_recorded=True)
    csv, _ = save_trial_files(tmp_path, **args)
    original = csv.read_bytes()
    with pytest.raises(FileExistsError):
        save_trial_files(tmp_path, **{**args, "values": np.ones((30, 11))})
    assert csv.read_bytes() == original


def test_validation_skips_holdout_payload(tmp_path):
    for split in ("train", "test"):
        csv, _ = save_trial_files(tmp_path, trial_id=split, gesture="IDLE",
            timestamps_ms=np.arange(30)*20, values=np.zeros((30,11)), participant_id="P01",
            session_id=split, data_source="simulated", split=split, consent_recorded=True)
    csv.write_text("unreadable holdout")
    assert [t.split for t in load_dataset_trials(tmp_path, splits={"train","val"})] == ["train"]


def wire_frames(start, adc, count=50):
    return [format_firmware_v1_jsonl(i * 20, i, [adc]*5, [0, 0, 16384, 0, 0, 0])
            for i in range(start, start + count)]


@pytest.fixture
def calibrated(tmp_path):
    engine = CollectorEngine(data_root=tmp_path / "data", mode="genuine_isl_glove")
    engine.record_consent("P01", consented=True)
    engine.calibrate_from_streams(wire_frames(0, 500), wire_frames(50, 3000), wire_frames(100, 750),
                                  session_id="S1", glove_id="G01", protocol_mode="firmware_v1_raw")
    return engine


def stage(engine, lines, **overrides):
    opts = dict(session_id="S1", glove_id="G01", protocol_mode="firmware_v1_raw", gesture="WATER")
    return engine.stage_trial_from_lines(lines, **{**opts, **overrides})


@pytest.mark.parametrize("change", [{"glove_id": "G02"}, {"adc_attenuation": "11dB"},
                                    {"protocol_mode": "raw_adc"}, {"session_id": "S2"}])
def test_calibration_configuration_changes_rejected(calibrated, change):
    with pytest.raises((CalibrationError, ProvenanceError)):
        stage(calibrated, wire_frames(150, 900), **change)


@pytest.mark.parametrize("fault", ["simulated", "reboot", "sensors_not_ready", "mixed_protocol"])
def test_interrupted_trial_cannot_be_saved(calibrated, fault):
    from ml.simulator import VirtualGloveSimulator
    from ml.protocol import format_sensor_jsonl
    raw = wire_frames(150, 900)
    injections = {"reboot": wire_frames(0, 900, 2), "sensors_not_ready": ['{"status":"sensors_not_ready"}'],
                  "simulated": [next(VirtualGloveSimulator(protocol_mode="firmware_v1_raw").stream_trial("IDLE"))],
                  "mixed_protocol": [format_sensor_jsonl(1, [0.1]*11)]}
    stage(calibrated, raw)
    with pytest.raises((ValueError, ProvenanceError)):
        stage(calibrated, raw + injections[fault])
    with pytest.raises(RuntimeError, match="No staged"):
        calibrated.save_staged_trial()


@pytest.mark.parametrize("damage", ["raw_missing", "raw_values", "metadata", "pilot"])
def test_inconsistent_genuine_trial_blocked(calibrated, damage):
    stage(calibrated, wire_frames(150, 900))
    csv, sidecar = calibrated.save_staged_trial()
    raw = csv.with_suffix(".raw.jsonl")
    meta = json.loads(sidecar.read_text())
    if damage == "raw_missing":
        raw.unlink()
    elif damage == "raw_values":
        raw.write_text(raw.read_text().replace("[900,", "[1000,", 1))
    elif damage == "pilot":
        meta.update(split="test", pilot=True)
    else:
        meta["observed_packet_count"] -= 1
    sidecar.write_text(json.dumps(meta))
    with pytest.raises(ProvenanceError):
        load_trial_pair(csv, require_genuine=True)
    assert not audit_dataset_integrity(csv.parent)["clean"]


def test_frozen_phase_reuses_signed_model_and_thresholds(tmp_path, monkeypatch):
    from ml import train
    from ml.registry import ModelRegistry
    from ml.simulator import generate_simulated_sessions
    data = tmp_path / "simulated"
    models = tmp_path / "models"
    generate_simulated_sessions(data, words=["SIM_WORD_01","SIM_WORD_02","SIM_WORD_03"],
                                trials_per_split={"train": 2, "val": 2, "test": 2})
    res = train.run_training_workflow(data_dir=data, models_root=models, phase="A", validation_only=True,
                                      n_estimators=12, exclude_channels=["flex_ring"], feature_config="extended_87",
                                      window_duration_ms=1000, promote=False)
    registry = ModelRegistry(models_root=models, track="simulated")
    monkeypatch.setattr(train, "make_random_forest", lambda **kw: pytest.fail("refit during final scoring"))
    version = res["model_version"]
    final = train.evaluate_frozen_phase(data, registry, "A", version)
    assert "test_metrics" not in res and final["test_metrics"]["n_windows"] > 0
    assert final["n_estimators"] == 12 and final["window_duration_ms"] == 1000
    assert final["active_channels"] == res["active_channels"] and final["feature_config"] == "extended_87"
    for k, v in res["validation_thresholds"].items():
        assert final["validation_thresholds"][k] == v
    with pytest.raises(ValueError, match="same phase"):
        train.evaluate_frozen_phase(data, registry, "B", version)


def test_incompatible_imu_range_in_calibration_file(calibrated):
    from ml.preprocess import CalibrationProfile
    profile = calibrated.calibration.to_dict()
    profile["hardware_config"]["gyro_range_dps"] = "±500dps"
    with pytest.raises(CalibrationError, match="hardware"):
        CalibrationProfile.from_dict(profile)


def test_not_ready_clears_live_window(tmp_path):
    from ml.tests.test_predict import _make_predictor, _feed_ms
    pred = _make_predictor(tmp_path, [{"HELLO": 1.0}])
    _feed_ms(pred, 0, 1400)
    assert len(pred.buffer) > 0
    pred.push_line('{"status":"sensors_not_ready"}')
    assert len(pred.buffer) == 0
    assert not _feed_ms(pred, 1400, 800)


def test_disconnect_discards_backlog():
    from ml.serial_io import SerialFeed
    feed = SerialFeed("test")
    feed._publish("line", "old")
    feed._publish("status", "disconnected:test")
    assert feed.messages.get_nowait() == ("status", "disconnected:test")
    assert feed.messages.empty()


def test_disk_failure_after_csv_publish_preserves_other_trials(tmp_path, monkeypatch):
    import os
    kwargs = dict(gesture="IDLE", timestamps_ms=np.arange(30)*20, values=np.zeros((30,11)),
                  data_source="simulated", participant_id="P01", session_id="S1", split="train",
                  consent_recorded=True, raw_jsonl_lines=wire_frames(0, 500, 30))
    save_trial_files(tmp_path, trial_id="existing", **kwargs)
    previous = {p: p.read_bytes() for p in tmp_path.iterdir()}
    replace = os.replace
    def fail_meta(src, dst):
        if dst.name.endswith(".meta.json"):
            raise OSError("disk full")
        replace(src, dst)
    monkeypatch.setattr(os, "replace", fail_meta)
    with pytest.raises(OSError, match="disk full"):
        save_trial_files(tmp_path, trial_id="new", **kwargs)
    assert previous == {p: p.read_bytes() for p in tmp_path.iterdir()}


def test_mixed_same_scale_protocol_training_fails(tmp_path):
    from ml.train import run_training_workflow
    for protocol, split in (("firmware_v1_raw", "train"), ("raw_adc", "val")):
        save_trial_files(tmp_path, trial_id=split, gesture="IDLE", timestamps_ms=np.arange(30)*20,
                         values=np.zeros((30, 11)), participant_id="P01", session_id=split,
                         data_source="simulated", split=split, consent_recorded=True,
                         extra_meta={"protocol_mode": protocol, "input_scale_mode": "raw_adc"})
    with pytest.raises(ValueError, match="Mixed input protocols"):
        run_training_workflow(data_dir=tmp_path, validation_only=True)


def test_raw_first_reboot_during_calibration(calibrated):
    with pytest.raises((CalibrationError, ValueError), match="restarted"):
        calibrated.calibrate_from_streams(wire_frames(100, 500), wire_frames(0, 3000), wire_frames(50, 750),
                                          session_id="S1", glove_id="G01", protocol_mode="firmware_v1_raw")
    assert calibrated.calibration is None


def test_predictor_immediate_timestamp_wrap(tmp_path):
    from ml.tests.test_predict import _make_predictor
    pred = _make_predictor(tmp_path, [{"HELLO": 1.0}], protocol_mode="firmware_v1_raw")
    for seq, timestamp in enumerate((2**32 - 21, 2**32 - 1, 19)):
        pred.push_line(format_firmware_v1_jsonl(timestamp, seq, [750]*5, [0,0,16384,0,0,0]))
    assert pred.buffer.latest_timestamp_ms == 19 and len(pred.buffer) == 1
    assert pred.buffer.stats["timestamp_wraparound"] == 1
    assert pred.buffer.stats["unconfirmed_rewind"] == 0


def test_private_tree_api_failure_uses_public_predict(monkeypatch):
    from ml.train import make_random_forest
    from ml.predict import predict_window_proba
    model = make_random_forest(n_estimators=2).fit([[0], [1], [2], [3]], ["A", "A", "B", "B"])
    row = np.array([1.0])
    expected = model.predict_proba(row.reshape(1,-1))[0]
    calls = []
    def public(x):
        calls.append(x)
        return expected[None, :]
    monkeypatch.setattr(model, "predict_proba", public)
    monkeypatch.setattr(model, "estimators_", [object()])
    np.testing.assert_array_equal(predict_window_proba(model, row), expected)
    assert len(calls) == 1
