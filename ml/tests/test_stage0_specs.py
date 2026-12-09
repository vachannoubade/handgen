"""Stage 0 acceptance tests: repository layout, dataset research, and labels.json schema."""

from __future__ import annotations

import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_DIR = REPO_ROOT / "ml"


def test_owned_directories_exist() -> None:
    assert (REPO_ROOT / "ml").is_dir()
    assert (REPO_ROOT / "data" / "README.md").is_file()
    assert (REPO_ROOT / "models" / "README.md").is_file()
    assert (ML_DIR / "dataset_research.md").is_file()
    assert (ML_DIR / "requirements.txt").is_file()


def test_dataset_research_documents_verified_sources_and_conclusion() -> None:
    text = (ML_DIR / "dataset_research.md").read_text(encoding="utf-8")
    assert "10.17632/kcmpdxky7p.1" in text  # ISL-CSLTR Mendeley DOI
    assert "10.6084/m9.figshare.20031017" in text  # DU-ASL-DATA-GLOVE-DB DOI
    assert "10.24432/C5VG6R" in text  # UCI Auslan DOI
    assert "islrtc.nic.in" in text


def test_labels_json_incremental_phases_and_schema() -> None:
    cfg = json.loads((ML_DIR / "labels.json").read_text(encoding="utf-8"))
    assert cfg["sign_language"] == "ISL"
    assert cfg["output_language"] == "en-IN"
    assert set(cfg["background_classes"]) == {"IDLE", "OTHER"}
    assert cfg["background_classes"]["IDLE"]["speak"] is False
    assert cfg["background_classes"]["OTHER"]["speak"] is False

    phases = cfg["phases"]
    expected_counts = {"A": 3, "B": 5, "C": 10, "D": 15, "E": 20}
    prev: set[str] = set()
    for phase, count in expected_counts.items():
        words = phases[phase]
        assert len(words) == count == len(set(words))
        assert prev.issubset(set(words)), f"Phase {phase} must strictly extend prior phase"
        prev = set(words)

    signs = cfg["signs"]
    assert len(signs) == 20
    texts = [meta["text"] for meta in signs.values()]
    assert len(texts) == len(set(texts)), "English output glosses must be unique"
    for label, meta in signs.items():
        assert not label.startswith("SIM_"), "Genuine ISL pool must not use SIM_ prefix"
        assert meta["one_handed_isl"] is True
        assert meta["text"].strip() != ""
        assert meta["islrtc_lookup_term"].strip() != ""
        assert meta["signer_verified"] is False  # Honest default prior to human video check
