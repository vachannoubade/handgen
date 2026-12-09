"""Stage 6 tests for ml/registry.py: model versioning (v1..v5), provenance separation, and 1s rollback."""

from __future__ import annotations

from pathlib import Path
import pytest
from sklearn.dummy import DummyClassifier
import numpy as np

from ml.protocol import ALL_CHANNELS, ProvenanceError
from ml.registry import ModelRegistry, build_model_bundle


def _dummy_bundle(version: str, words: list[str], data_source: str = "genuine_isl_glove", macro_f1: float = 0.90) -> dict:
    clf = DummyClassifier(strategy="prior")
    X = np.zeros((len(words) * 2, 66))
    y = np.array(words * 2)
    clf.fit(X, y)
    return build_model_bundle(
        estimator=clf,
        model_version=version,
        supported_vocabulary=words,
        text_map={w: w.title() for w in words},
        dataset_provenance={"data_source": data_source, "consent_recorded": True, "n_trials": 20},
        active_channels=ALL_CHANNELS,
        feature_config="baseline_66",
        window_duration_ms=1500,
        thresholds={"tau_conf": 0.60, "tau_margin": 0.18, "stability_k": 3, "cooldown_ms": 1200},
        calibration_requirements={"input_scale_mode": "firmware_0_1", "requires_wearer_calibration": True},
        evaluation_scope="within_signer_multi_session",
        validation_metrics={"macro_f1": macro_f1, "worst_class_recall": 0.85, "other_false_positive_rate": 0.02},
    )


def test_registry_blocks_simulated_in_genuine_and_supports_rollback(tmp_path: Path) -> None:
    reg_genuine = ModelRegistry(models_root=tmp_path / "models", track="genuine")
    sim_bundle = _dummy_bundle("sim_v1", ["SIM_WORD_01", "IDLE"], data_source="simulated")

    # Simulated bundle MUST NOT enter genuine registry
    with pytest.raises(ProvenanceError):
        reg_genuine.register(sim_bundle, promote=True)

    # Register v1 (3 words) and promote
    b_v1 = _dummy_bundle("v1_3words", ["HELLO", "YES", "WATER", "IDLE", "OTHER"], macro_f1=0.92)
    reg_genuine.register(b_v1, promote=True)
    assert reg_genuine.active_version == "v1_3words"

    # Register v2 (5 words) and promote -> v1 remains intact on disk
    b_v2 = _dummy_bundle("v2_5words", ["HELLO", "YES", "WATER", "NO", "STOP", "IDLE", "OTHER"], macro_f1=0.90)
    reg_genuine.register(b_v2, promote=True)
    assert reg_genuine.active_version == "v2_5words"

    # Register experimental worse model v3_exp with promote=False -> active stays v2_5words!
    b_bad = _dummy_bundle("v3_exp_bad", ["HELLO", "YES", "WATER", "NO", "STOP", "IDLE", "OTHER"], macro_f1=0.60)
    reg_genuine.register(b_bad, promote=False)
    assert reg_genuine.active_version == "v2_5words"

    # Duplicate version overwrite is blocked
    with pytest.raises(FileExistsError):
        reg_genuine.register(b_v1, promote=False)

    # Instant 1-second rollback to v1_3words without retraining
    reg_genuine.activate("v1_3words")
    loaded = reg_genuine.load()
    assert loaded["model_version"] == "v1_3words"
    assert len(loaded["supported_vocabulary"]) == 5
    # Verify all 12 required metadata fields exist
    for required_key in (
        "model_version",
        "supported_vocabulary",
        "dataset_provenance",
        "active_channels",
        "feature_config",
        "window_duration_ms",
        "thresholds",
        "calibration_requirements",
        "evaluation_scope",
        "validation_metrics",
        "dependency_versions",
        "created_utc",
    ):
        assert required_key in loaded


def test_registry_inspect_versions_flags_unsigned_legacy_without_deleting(tmp_path: Path) -> None:
    import json

    reg = ModelRegistry(models_root=tmp_path / "models", track="simulated")
    reg.register(_dummy_bundle("sim_legacy", ["SIM_A", "IDLE"], data_source="simulated"), promote=False)
    reg.register(_dummy_bundle("sim_signed", ["SIM_A", "IDLE"], data_source="simulated"), promote=True)

    # Simulate an unsigned pre-stabilization entry in registry.json
    idx = json.loads(reg.index_path.read_text(encoding="utf-8"))
    idx["versions"]["sim_legacy"].pop("hmac_sha256", None)
    reg.index_path.write_text(json.dumps(idx, indent=2), encoding="utf-8")

    inspected = reg.inspect_versions()
    assert inspected["sim_legacy"]["usable"] is False
    assert inspected["sim_legacy"]["status"] == "unsigned_legacy"
    assert inspected["sim_signed"]["usable"] is True
    assert inspected["sim_signed"]["status"] == "valid"
    # Existing files remain untouched on disk
    assert (reg.track_dir / "sim_legacy" / "bundle.joblib").is_file()
