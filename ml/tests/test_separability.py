"""Stage 5 tests for ml/separability.py: pilot vocabulary separability and sensor sufficiency audit."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from ml.separability import evaluate_pilot_separability
from ml.simulator import VirtualGloveSimulator, save_trial_files


def test_separability_flags_aliased_sign_pair_and_passes_distinct_signs(tmp_path: Path) -> None:
    sim = VirtualGloveSimulator(seed=10)
    pilot_dir = tmp_path / "pilot"

    # Record 5 trials each of two genuinely distinct synthetic signs
    for label in ("SIM_WORD_01", "SIM_WORD_02"):
        for idx in range(1, 6):
            ts, vals = sim.synthesize_trial_arrays(label, duration_ms=2500)
            save_trial_files(
                pilot_dir / label,
                trial_id=f"p_{label}_{idx:02d}",
                gesture=label,
                timestamps_ms=ts,
                values=vals,
                data_source="simulated",
                participant_id="P_SIM01",
                session_id="pilot_S1",
                split="train",
                consent_recorded=True,
            )

    # Create SIM_ALIAS_OF_01 with the EXACT same sensor distribution as SIM_WORD_01!
    sim_dup = VirtualGloveSimulator(seed=99)
    for idx in range(1, 6):
        ts, vals = sim_dup.synthesize_trial_arrays("SIM_WORD_01", duration_ms=2500)
        save_trial_files(
            pilot_dir / "SIM_ALIAS_OF_01",
            trial_id=f"p_alias_{idx:02d}",
            gesture="SIM_ALIAS_OF_01",
            timestamps_ms=ts,
            values=vals,
            data_source="simulated",
            participant_id="P_SIM01",
            session_id="pilot_S1",
            split="train",
            consent_recorded=True,
        )

    report = evaluate_pilot_separability(pilot_dir, window_duration_ms=1500)
    confused_sets = [set(item["pair"]) for item in report["confused_pairs"]]
    assert {"SIM_WORD_01", "SIM_ALIAS_OF_01"} in confused_sets
    assert {"SIM_WORD_01", "SIM_WORD_02"} not in confused_sets
    assert len(report["similar_flex_pairs"]) >= 1
    assert "flex_thumb" in report["channel_discriminability"]
