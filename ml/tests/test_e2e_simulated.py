"""End-to-end simulated pipeline integration test (Simulator -> Train -> Registry -> Predict)."""

from __future__ import annotations

from pathlib import Path

from ml.predict import SignBridgePredictor, run_stream_inference
from ml.registry import ModelRegistry
from ml.simulator import VirtualGloveSimulator, generate_simulated_sessions
from ml.train import run_training_workflow


def test_full_end_to_end_simulated_pipeline(tmp_path: Path) -> None:
    sim_data = tmp_path / "data" / "simulated"
    models_root = tmp_path / "models"
    words = ["SIM_WORD_01", "SIM_WORD_02", "SIM_WORD_03"]

    generate_simulated_sessions(
        sim_data,
        words=words,
        trials_per_split={"train": 8, "val": 4, "test": 4},
        duration_ms=2500,
        seed=101,
    )

    train_summary = run_training_workflow(
        data_dir=sim_data,
        models_root=models_root,
        model_version="sim_v1_e2e",
        window_duration_ms=1500,
        feature_config="baseline_66",
        promote=True,
    )
    assert train_summary["promoted"] is True

    reg = ModelRegistry(models_root=models_root, track="simulated")
    predictor = SignBridgePredictor.from_registry(
        reg, event_state_path=tmp_path / "ev_state.json"
    )

    # Stream IDLE -> SIM_WORD_02 -> IDLE -> SIM_WORD_01 with realistic noise
    stream_sim = VirtualGloveSimulator(seed=202)
    lines = (
        list(stream_sim.stream_trial("IDLE", duration_ms=1800))
        + list(stream_sim.stream_trial("SIM_WORD_02", duration_ms=2600))
        + list(stream_sim.stream_trial("IDLE", duration_ms=1200))
        + list(stream_sim.stream_trial("SIM_WORD_01", duration_ms=2600))
    )

    result = run_stream_inference(lines, predictor)
    emitted_gestures = [ev["gesture"] for ev in result["events"]]
    assert "SIM_WORD_02" in emitted_gestures
    assert "SIM_WORD_01" in emitted_gestures
    assert all(ev["data_source"] == "simulated" for ev in result["events"])
    assert result["stats"]["p95_compute_ms"] < 25.0
