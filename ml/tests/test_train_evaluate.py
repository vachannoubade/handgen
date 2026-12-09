"""Stage 6 tests for ml/train.py, ml/evaluate.py, and random_forest.ipynb."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from ml.protocol import ALL_CHANNELS
from ml.simulator import generate_simulated_sessions
from ml.train import run_training_workflow


def test_session_isolated_training_window_feature_svm_comparison_and_reduced_channels(
    tmp_path: Path,
) -> None:
    sim_dir = tmp_path / "data" / "simulated"
    generate_simulated_sessions(
        sim_dir,
        words=["SIM_WORD_01", "SIM_WORD_02", "SIM_WORD_03"],
        trials_per_split={"train": 6, "val": 3, "test": 3},
        duration_ms=2500,
        seed=21,
    )

    models_root = tmp_path / "models"
    result = run_training_workflow(
        data_dir=sim_dir,
        models_root=models_root,
        model_version="sim_v1_3words",
        window_duration_ms=1500,
        compare_windows_ms=[1000, 1500, 2000],
        compare_features=True,
        compare_svm=True,
        promote=True,
    )

    assert result["data_source"] == "simulated"
    assert result["evaluation_scope"] == "within_signer_multi_session"
    assert result["leakage_check_passed"] is True
    assert "window_comparison_val" in result and len(result["window_comparison_val"]) == 3
    assert "feature_comparison_val" in result
    assert "svm_comparison_val" in result
    assert result["test_metrics"]["macro_f1"] > 0.65

    # Controlled reduced-channel fallback (exclude flex_ring -> 10 active channels)
    res_10ch = run_training_workflow(
        data_dir=sim_dir,
        models_root=models_root,
        model_version="sim_v1_10ch",
        window_duration_ms=1500,
        exclude_channels=["flex_ring"],
        promote=False,
    )
    assert len(res_10ch["active_channels"]) == 10
    assert "flex_ring" not in res_10ch["active_channels"]
    assert len(res_10ch["active_channels"]) == len(ALL_CHANNELS) - 1


def test_kaggle_random_forest_notebook_structure_is_valid() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "random_forest.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "RandomForestClassifier" in code_src
    assert "data_source" in code_src
    assert "within_signer" in code_src or "evaluation_scope" in code_src
