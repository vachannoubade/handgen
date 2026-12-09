"""Boundary regressions from the independent stabilization audit."""
from types import SimpleNamespace

import numpy as np
import pytest

from ml.evaluate import DataLeakageError, resolve_split_indices
from ml.predict import SignBridgePredictor, run_stream_inference
from ml.preprocess import CalibrationError, CalibrationProfile
from ml.protocol import format_sensor_jsonl
from ml.registry import ModelRegistry
from ml.tests.test_predict import _make_predictor, _feed_ms
from ml.tests.test_registry import _dummy_bundle
from ml.train import make_random_forest


@pytest.mark.parametrize("before,after", [(240000, 20), (240000, 1800), (2**32-2400, 0)])
def test_reboot_emits_once_after_fresh_window(tmp_path, before, after):
    pred = _make_predictor(tmp_path, [{"HELLO": 1.0}])
    assert len(_feed_ms(pred, before, 2400)) == 1
    assert not _feed_ms(pred, after, 900)
    events = _feed_ms(pred, after+900, 2500)
    assert len(events) == 1


def test_single_late_packet_does_not_rearm_held_word(tmp_path):
    pred = _make_predictor(tmp_path, [{"HELLO": 1.0}])
    assert len(_feed_ms(pred, 240000, 2400)) == 1
    _feed_ms(pred, 20, 20)
    assert not _feed_ms(pred, 242400, 2500)
    assert pred.buffer.stats["gap_reset"] == 0


def test_debug_forwarded_and_restored(tmp_path):
    pred = _make_predictor(tmp_path, [{"HELLO": 1.0}])
    seen = []
    pred.on_debug = callback = seen.append
    lines = (format_sensor_jsonl(i*20, [0.2]*11) for i in range(120))
    run_stream_inference(lines, pred)
    assert seen and pred.on_debug is callback


def test_genuine_predictor_requires_profile(tmp_path):
    bundle = _dummy_bundle("v1", ["HELLO", "IDLE"])
    with pytest.raises(CalibrationError, match="calibration"):
        SignBridgePredictor(bundle=bundle, event_state_path=None)


def test_degenerate_profile_rejected():
    with pytest.raises(CalibrationError):
        CalibrationProfile("firmware_0_1", (0,)*5, (0,)*5, (0,)*3, 9.81)


@pytest.mark.parametrize("sessions", [["same","same","t"], ["a","b","b"], ["a","b","a"]])
def test_session_isolation_every_pair(sessions):
    ds = SimpleNamespace(splits=np.array(["train","val","test"]), session_ids=np.array(sessions),
                         trial_ids=np.array(["x","y","z"]), participant_ids=np.array(["P"]*3))
    with pytest.raises(DataLeakageError):
        resolve_split_indices(ds)


def test_configurable_tree_count():
    assert make_random_forest(n_estimators=50).n_estimators == 50


def test_corrupt_rollback_rejected_before_deserialization(tmp_path, monkeypatch):
    import ml.registry as module
    reg = ModelRegistry(models_root=tmp_path, track="simulated")
    def bundle(v):
        return _dummy_bundle(v, ["SIM_WORD_01","IDLE"], "simulated")
    reg.register(bundle("good"), promote=True)
    path = reg.register(bundle("bad"))
    path.write_bytes(b"incomplete")
    monkeypatch.setattr(module.joblib, "load", lambda *_: pytest.fail("unchecked deserialization"))
    with pytest.raises(RuntimeError, match="restore|retrain|rollback"):
        reg.activate("bad")
    assert reg.active_version == "good"
    with pytest.raises(RuntimeError):
        reg.load("bad")


def test_failed_publish_is_retryable_and_concurrent_versions_survive(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import ml.registry as module
    reg = ModelRegistry(models_root=tmp_path, track="simulated")
    def bundle(version):
        return _dummy_bundle(version, ["SIM_WORD_01", "IDLE"], "simulated")
    reg.register(bundle("first"), promote=True)
    with monkeypatch.context() as m:
        def fail(*_):
            raise OSError("disk full")
        m.setattr(module.joblib, "dump", fail)
        with pytest.raises(OSError):
            reg.register(bundle("retry"), promote=True)
    assert not (reg.track_dir / "retry").exists()
    assert reg.active_version == "first"
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda v: reg.register(bundle(v)), ("retry", "two", "three")))
    assert set(reg.list_versions()) == {"first","retry","two","three"}


def test_test_score_uses_same_estimator_as_export(tmp_path, monkeypatch):
    from ml import train
    from ml.simulator import generate_simulated_sessions
    data = tmp_path / "simulated"
    generate_simulated_sessions(data, trials_per_split={"train": 4, "val": 2, "test": 2})
    scored = []
    original = train.evaluate_estimator
    def score(estimator, *args, **kwargs):
        scored.append(estimator)
        return original(estimator, *args, **kwargs)
    monkeypatch.setattr(train, "evaluate_estimator", score)
    register = ModelRegistry.register
    def checked_register(self, bundle, **kwargs):
        assert bundle["estimator"] is scored[-1]
        return register(self, bundle, **kwargs)
    monkeypatch.setattr(ModelRegistry, "register", checked_register)
    train.run_training_workflow(data_dir=data, models_root=tmp_path/"models")


def test_unsigned_registered_legacy_file_refused(tmp_path, monkeypatch):
    import json
    import ml.registry as module
    reg = ModelRegistry(models_root=tmp_path, track="simulated")
    reg.register(_dummy_bundle("old", ["SIM_A", "IDLE"], "simulated"), promote=True)
    idx = json.loads(reg.index_path.read_text())
    idx["versions"]["old"].pop("hmac_sha256", None)
    reg.index_path.write_text(json.dumps(idx))
    monkeypatch.setattr(module.joblib, "load", lambda *a: pytest.fail("unsigned pickle read"))
    with pytest.raises(RuntimeError, match="retrain"):
        reg.load()


def test_ambiguous_split_never_reassigns_final_test():
    ds = SimpleNamespace(splits=np.array(["train","train","test"]), session_ids=np.array(["a","b","c"]),
                         trial_ids=np.array(["x","y","z"]), participant_ids=np.array(["P"]*3),
                         X=np.zeros((3,1)), y=np.array(["A"]*3))
    with pytest.raises(DataLeakageError):
        resolve_split_indices(ds)


def test_genuine_cli_rejects_profile_omission_before_opening_port():
    from ml.predict import main
    with pytest.raises(SystemExit) as error:
        main(["--track","genuine","--source","serial"])
    assert error.value.code == 2


@pytest.mark.parametrize("bad", ["1" + "0"*400, "[", "null"])
def test_malformed_values_cannot_interrupt_following_frame(bad):
    from ml.protocol import parse_sensor_line
    line = '{"timestamp_ms":1,"flex":[' + bad + ',0,0,0,0],"accel":[0,0,9.8],"gyro":[0,0,0]}'
    assert parse_sensor_line(line)[0] is None
    assert parse_sensor_line(format_sensor_jsonl(1, [0.2]*11))[0] is not None


def test_identity_consent_or_session_change_invalidates_calibration(tmp_path):
    from ml.collect_data import CollectorEngine
    engine = CollectorEngine(data_root=tmp_path, mode="simulated")
    engine.record_consent("P01", consented=True)
    engine.calibration = CalibrationProfile.identity()
    engine.record_consent("P02", consented=True)
    assert engine.calibration is None


def test_index_failure_leaves_previous_active_and_allows_retry(tmp_path, monkeypatch):
    reg = ModelRegistry(models_root=tmp_path, track="simulated")
    good = _dummy_bundle("first", ["SIM_A","IDLE"], "simulated")
    reg.register(good, promote=True)
    next_version = dict(good, model_version="next")
    def fail(_):
        raise OSError("disk full at index publication")
    with monkeypatch.context() as m:
        m.setattr(reg, "_write_index", fail)
        with pytest.raises(OSError):
            reg.register(next_version, promote=True)
    assert reg.load()["model_version"] == "first"
    reg.register(next_version, promote=True)
    assert reg.load()["model_version"] == "next"


def test_invalid_index_reports_backup_instructions(tmp_path):
    reg = ModelRegistry(models_root=tmp_path, track="simulated")
    reg.register(_dummy_bundle("one", ["SIM_A","IDLE"], "simulated"), promote=True)
    reg.register(_dummy_bundle("two", ["SIM_A","IDLE"], "simulated"), promote=True)
    reg.index_path.write_text("{truncated")
    with pytest.raises(RuntimeError, match="restore"):
        reg.load()
    backup = reg.track_dir / "registry.backup.json"
    reg.index_path.write_bytes(backup.read_bytes())
    assert reg.load()["model_version"] == "one"


@pytest.mark.parametrize("width,classes", [(66, 5), (79, 12)])
def test_live_forest_probabilities_match_exported_estimator(width, classes):
    from ml.predict import predict_window_proba
    rng = np.random.default_rng(103)
    X = rng.normal(size=(310,width))
    y = np.arange(310) % classes
    model = make_random_forest(n_estimators=50).fit(X[:200], y[:200])
    expected = model.predict_proba(X[200:])
    actual = np.stack([predict_window_proba(model, row) for row in X[200:]])
    np.testing.assert_array_equal(actual, expected)


def test_short_reordered_burst_does_not_restart_held_gesture(tmp_path):
    pred = _make_predictor(tmp_path, [{"HELLO":1.0}])
    assert len(_feed_ms(pred, 10000, 2400)) == 1
    assert not _feed_ms(pred, 12260, 80)
    assert not _feed_ms(pred, 12400, 2500)
    assert pred.buffer.stats["timestamp_reset"] == 0


def test_genuine_firmware_0_1_tolerates_slight_overshoot_and_rejects_raw_adc():
    prof = CalibrationProfile(
        input_scale_mode="firmware_0_1",
        flex_open=(0.1,) * 5,
        flex_fist=(0.9,) * 5,
        gyro_bias=(0.0, 0.0, 0.0),
        accel_rest_norm=9.81,
        participant_id="P01",
        session_id="S1",
        created_utc="2026-12-09T00:00:00+00:00",
        data_source="genuine_isl_glove",
    )
    # Slight analog overshoot (-0.02, 1.04) is accepted and clipped cleanly
    out = prof.apply_values((-0.02, 1.04, 0.5, 0.5, 0.5, 0.0, 0.0, 9.81, 0.0, 0.0, 0.0))
    assert out[0] <= 0.0 and out[1] >= 1.0
    # Raw ADC values (e.g. 512.0) in firmware_0_1 mode are still rejected
    with pytest.raises(CalibrationError, match="firmware_0_1"):
        prof.apply_values((512.0, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 9.81, 0.0, 0.0, 0.0))
