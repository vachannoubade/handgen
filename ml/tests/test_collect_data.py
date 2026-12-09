"""Stage 5 tests for ml/dataset.py and ml/collect_data.py: provenance, consent, calibration, save/reject."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from ml.collect_data import CollectorEngine, validate_anonymous_participant_id
from ml.dataset import load_dataset_trials
from ml.protocol import ProvenanceError, format_sensor_jsonl


def test_anonymous_participant_id_blocks_identifiable_strings() -> None:
    assert validate_anonymous_participant_id("P01") == "P01"
    assert validate_anonymous_participant_id("SIGNER_02") == "SIGNER_02"
    for bad in ("", "Rahul Sharma", "user@gmail.com", "98765432101234", "P01/secret"):
        with pytest.raises(ValueError):
            validate_anonymous_participant_id(bad)


def test_collector_engine_consent_calibration_save_reject_and_isolation(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    # Genuine mode MUST refuse recording until explicit consent is recorded
    eng_real = CollectorEngine(data_root=data_root, mode="genuine_isl_glove")
    with pytest.raises(ProvenanceError, match="consent"):
        eng_real.record_consent("P01", consented=False)

    eng_real.record_consent("P01", consented=True)
    open_lines = [
        format_sensor_jsonl(1000 + i * 20, [0.10, 0.12, 0.11, 0.13, 0.14, 0.0, 0.0, 9.81, 0.01, -0.01, 0.0])
        for i in range(30)
    ]
    fist_lines = [
        format_sensor_jsonl(2000 + i * 20, [0.85, 0.88, 0.86, 0.84, 0.82, 0.0, 0.0, 9.81, 0.01, -0.01, 0.0])
        for i in range(30)
    ]
    cal_path = eng_real.calibrate_from_streams(
        open_lines, fist_lines, open_lines, session_id="S1_train"
    )
    assert cal_path.is_file()

    # Capture a genuine trial from stream, reject first attempt, accept second attempt
    trial_lines = [
        format_sensor_jsonl(5000 + i * 20, [0.10, 0.88, 0.86, 0.84, 0.14, 0.2, 0.1, 9.80, 0.2, 0.0, 0.0])
        for i in range(125)
    ]
    staged = eng_real.stage_trial_from_lines(
        trial_lines, gesture="WATER", session_id="S1_train", split="train"
    )
    assert staged["quality"]["valid"] is True
    eng_real.discard_staged_trial()
    assert eng_real.progress_summary()["WATER"]["train"] == 0

    eng_real.stage_trial_from_lines(
        trial_lines, gesture="WATER", session_id="S1_train", split="train"
    )
    csv_path, meta_path = eng_real.save_staged_trial()
    assert csv_path.is_file() and meta_path.is_file()
    # Genuine data saved strictly under data/raw, never data/simulated
    assert "raw" in csv_path.parts and "simulated" not in csv_path.parts
    assert eng_real.progress_summary()["WATER"]["train"] == 1

    # Simulated mode saves strictly under data/simulated and enforces SIM_ prefix
    eng_sim = CollectorEngine(data_root=data_root, mode="simulated")
    eng_sim.record_consent("P_SIM01", consented=True)
    eng_sim.stage_simulated_trial("SIM_WORD_01", session_id="sim_S1", split="train")
    sim_csv, _ = eng_sim.save_staged_trial()
    assert "simulated" in sim_csv.parts

    # Dataset loader rejects missing provenance or mixing simulated + genuine files
    genuine_trials = load_dataset_trials(data_root / "raw", require_genuine=True)
    assert len(genuine_trials) == 1 and genuine_trials[0].gesture == "WATER"

    # Tamper metadata to drop data_source -> ProvenanceError!
    bad_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    del bad_meta["data_source"]
    meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ProvenanceError):
        load_dataset_trials(data_root / "raw", require_genuine=True)


def test_raw_adc_record_save_train_and_quality_breakdown(tmp_path: Path) -> None:
    from ml.train import run_training_workflow

    data_root = tmp_path / "data"
    models_root = tmp_path / "models"
    eng = CollectorEngine(data_root=data_root, mode="genuine_isl_glove")
    eng.record_consent("P01", consented=True)

    open_lines = [
        format_sensor_jsonl(1000 + i * 20, [400.0, 420.0, 410.0, 430.0, 440.0, 0.0, 0.0, 9.81, 0.0, 0.0, 0.0])
        for i in range(30)
    ]
    fist_lines = [
        format_sensor_jsonl(2000 + i * 20, [2900.0, 2950.0, 2920.0, 2880.0, 2860.0, 0.0, 0.0, 9.81, 0.0, 0.0, 0.0])
        for i in range(30)
    ]

    for split_sess, split_name in (("S1_train", "train"), ("S2_val", "val"), ("S3_test", "test")):
        cal_p = eng.calibrate_from_streams(
            open_lines, fist_lines, open_lines, session_id=split_sess, input_scale_mode="raw_adc"
        )
        assert cal_p.is_file()
        for gesture, flex_vals in (
            ("HELLO", [450.0, 460.0, 450.0, 460.0, 470.0]),
            ("IDLE", [900.0, 920.0, 910.0, 930.0, 940.0]),
            ("OTHER", [2200.0, 2100.0, 1900.0, 1800.0, 1700.0]),
        ):
            for _ in range(2):
                trial_lines = [
                    format_sensor_jsonl(5000 + i * 20, [*flex_vals, 0.0, 0.0, 9.81, 0.0, 0.0, 0.0])
                    for i in range(100)
                ]
                staged = eng.stage_trial_from_lines(trial_lines, gesture=gesture, session_id=split_sess, split=split_name)
                assert staged["quality"]["overall_status"] == "PASS"
                assert staged["quality"]["input_scale_mode"] == "raw_adc"
                eng.save_staged_trial()

    # Saturated raw_adc trial MUST be flagged FAIL and blocked from saving
    sat_lines = [
        format_sensor_jsonl(9000 + i * 20, [4095.0, 450.0, 450.0, 450.0, 450.0, 0.0, 0.0, 9.81, 0.0, 0.0, 0.0])
        for i in range(100)
    ]
    sat_staged = eng.stage_trial_from_lines(sat_lines, gesture="HELLO", session_id="S3_test", split="test")
    assert sat_staged["quality"]["overall_status"] == "FAIL"
    assert sat_staged["quality"]["valid"] is False
    with pytest.raises(ValueError, match="failed trial"):
        eng.save_staged_trial()

    # Check breakdown counts PASS vs WARN vs FAIL vs missing_metadata
    extra_meta = data_root / "raw" / "S1_train" / "P01" / "HELLO" / "S1_train_P01_HELLO_001.meta.json"
    meta_obj = json.loads(extra_meta.read_text(encoding="utf-8"))
    meta_obj["quality"]["overall_status"] = "WARN"
    extra_meta.write_text(json.dumps(meta_obj), encoding="utf-8")

    qsum = eng.dataset_quality_summary(phase="A")
    assert qsum["quality_breakdown"] == {"PASS": 17, "WARN": 1, "FAIL": 0, "missing_metadata": 0}

    # Verify recorded raw_adc data trains end-to-end cleanly
    res = run_training_workflow(data_dir=data_root / "raw", models_root=models_root, window_duration_ms=1500)
    assert res["data_source"] == "genuine_isl_glove"
    assert res["promoted"] is True

    # Failed genuine trials on disk MUST NOT silently enter training
    meta_obj["quality"]["overall_status"] = "FAIL"
    meta_obj["quality"]["valid"] = False
    extra_meta.write_text(json.dumps(meta_obj), encoding="utf-8")
    with pytest.raises(ProvenanceError, match="failed quality"):
        load_dataset_trials(data_root / "raw", require_genuine=True)
