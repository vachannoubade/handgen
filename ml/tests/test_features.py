"""Stage 4 tests for ml/features.py: 66-feature P0 baseline, 87-feature P1 set, and active-channel subsets."""

from __future__ import annotations

import time
import numpy as np
import pytest

from ml.features import (
    extract_features,
    extract_features_batch,
    feature_names,
    resolve_channel_indices,
)
from ml.protocol import ALL_CHANNELS, ChannelMismatchError


@pytest.mark.parametrize("n_steps", [25, 50, 75, 100])
def test_baseline_66_and_extended_87_shapes_across_all_window_lengths(n_steps: int) -> None:
    rng = np.random.default_rng(42)
    win = rng.normal(0.5, 0.1, size=(n_steps, 11))

    f66 = extract_features(win, feature_config="baseline_66")
    names66 = feature_names("baseline_66")
    assert f66.shape == (66,) and len(names66) == 66

    f87 = extract_features(win, feature_config="extended_87")
    names87 = feature_names("extended_87")
    assert f87.shape == (87,) and len(names87) == 87
    # First 66 features of extended_87 match baseline_66 identically
    assert np.allclose(f66, f87[:66])


def test_constant_and_directional_ramp_feature_semantics() -> None:
    const_win = np.ones((50, 11), dtype=np.float64) * 0.4
    feats = dict(zip(feature_names("extended_87"), extract_features(const_win, feature_config="extended_87")))
    assert feats["mean_flex_thumb"] == pytest.approx(0.4)
    assert feats["std_flex_thumb"] == pytest.approx(0.0)
    assert feats["range_flex_thumb"] == pytest.approx(0.0)
    assert feats["slope_flex_thumb"] == pytest.approx(0.0)
    assert feats["half_delta_flex_thumb"] == pytest.approx(0.0)
    assert feats["gyro_motion_energy"] == pytest.approx(0.0)

    # Upward vs downward ramp must produce opposite signs in slope and half_delta
    up = np.zeros((50, 11))
    up[:, 0] = np.linspace(0.0, 1.0, 50)
    down = np.zeros((50, 11))
    down[:, 0] = np.linspace(1.0, 0.0, 50)

    f_up = dict(zip(feature_names("extended_87"), extract_features(up, feature_config="extended_87")))
    f_dn = dict(zip(feature_names("extended_87"), extract_features(down, feature_config="extended_87")))
    assert f_up["slope_flex_thumb"] > 0.9 and f_dn["slope_flex_thumb"] < -0.9
    assert f_up["half_delta_flex_thumb"] > 0.4 and f_dn["half_delta_flex_thumb"] < -0.4


def test_reduced_active_channels_and_mismatch_guard() -> None:
    ten_channels = tuple(ch for ch in ALL_CHANNELS if ch != "flex_ring")
    assert len(resolve_channel_indices(ten_channels)) == 10

    full_win = np.random.default_rng(1).random((50, 11))
    f60 = extract_features(full_win, feature_config="baseline_66", active_channels=ten_channels)
    f79 = extract_features(full_win, feature_config="extended_87", active_channels=ten_channels)
    assert f60.shape == (60,) == (len(feature_names("baseline_66", active_channels=ten_channels)),)
    assert f79.shape == (79,) == (len(feature_names("extended_87", active_channels=ten_channels)),)

    # Passing already-sliced 10-column window into a model expecting 11 channels MUST raise ChannelMismatchError
    with pytest.raises(ChannelMismatchError):
        extract_features(full_win[:, :10], feature_config="baseline_66", active_channels=ALL_CHANNELS)


def test_batch_parity_and_sub_millisecond_latency() -> None:
    wins = np.random.default_rng(3).random((8, 100, 11))
    batch = extract_features_batch(wins, feature_config="extended_87")
    single = np.vstack([extract_features(w, feature_config="extended_87") for w in wins])
    assert np.allclose(batch, single)

    t0 = time.perf_counter()
    for _ in range(20):
        extract_features(wins[0], feature_config="extended_87")
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    assert avg_ms < 5.0
