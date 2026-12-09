"""Deterministic feature extraction: 66-feature P0 baseline and 87-feature P1 extended set."""

from __future__ import annotations

from typing import Literal, Sequence
import numpy as np

from ml.protocol import (
    ACCEL_CHANNELS,
    ALL_CHANNELS,
    ChannelMismatchError,
    FLEX_CHANNELS,
    GYRO_CHANNELS,
    N_CHANNELS,
)

FeatureConfigName = Literal["baseline_66", "extended_87"]
VALID_FEATURE_CONFIGS: tuple[str, ...] = ("baseline_66", "extended_87")
BASE_STATS: tuple[str, ...] = ("mean", "std", "min", "max", "range", "slope")


def resolve_channel_indices(active_channels: Sequence[str] = ALL_CHANNELS) -> tuple[int, ...]:
    if not active_channels:
        raise ChannelMismatchError("active_channels cannot be empty.")
    if len(set(active_channels)) != len(active_channels):
        raise ChannelMismatchError(f"Duplicate channel names in {active_channels!r}.")
    idx_map = {name: i for i, name in enumerate(ALL_CHANNELS)}
    unknown = [ch for ch in active_channels if ch not in idx_map]
    if unknown:
        raise ChannelMismatchError(f"Unknown channel(s): {unknown}")
    return tuple(idx_map[ch] for ch in active_channels)


def feature_names(
    feature_config: FeatureConfigName = "baseline_66",
    *,
    active_channels: Sequence[str] = ALL_CHANNELS,
) -> list[str]:
    if feature_config not in VALID_FEATURE_CONFIGS:
        raise ValueError(f"Unknown feature_config={feature_config!r}; valid: {VALID_FEATURE_CONFIGS}")
    resolve_channel_indices(active_channels)

    names = [f"{stat}_{ch}" for stat in BASE_STATS for ch in active_channels]
    if feature_config == "baseline_66":
        return names

    names.extend(f"half_delta_{ch}" for ch in active_channels)
    active_set = set(active_channels)
    if all(ch in active_set for ch in ACCEL_CHANNELS):
        names.extend(["accel_dyn_mag_mean", "accel_dyn_mag_std"])
    if all(ch in active_set for ch in GYRO_CHANNELS):
        names.extend(["gyro_mag_mean", "gyro_mag_std", "gyro_mag_max", "gyro_motion_energy"])

    active_flex = [ch for ch in active_channels if ch in FLEX_CHANNELS]
    for i in range(len(active_flex) - 1):
        names.append(f"contrast_{active_flex[i]}_minus_{active_flex[i + 1]}")
    return names


def _select_active_columns(
    window: np.ndarray, active_channels: Sequence[str]
) -> tuple[np.ndarray, list[str]]:
    arr = np.asarray(window, dtype=np.float64)
    if arr.ndim != 2 or len(arr) < 4:
        raise ValueError(f"Window must be 2D with >=4 time steps; got shape {arr.shape}.")
    ch_list = list(active_channels)
    if arr.shape[1] == N_CHANNELS:
        indices = resolve_channel_indices(ch_list)
        return arr[:, indices], ch_list
    if arr.shape[1] == len(ch_list) and len(ch_list) < N_CHANNELS:
        resolve_channel_indices(ch_list)
        return arr, ch_list
    raise ChannelMismatchError(
        f"Window has {arr.shape[1]} columns, which matches neither full {N_CHANNELS} channels "
        f"nor active_channels ({len(ch_list)}: {ch_list})."
    )


def extract_features(
    window: np.ndarray,
    *,
    feature_config: FeatureConfigName = "baseline_66",
    active_channels: Sequence[str] = ALL_CHANNELS,
) -> np.ndarray:
    """Extract deterministic feature vector from a single (T, 11) or (T, K) resampled window."""
    if feature_config not in VALID_FEATURE_CONFIGS:
        raise ValueError(f"Unknown feature_config={feature_config!r}")

    sub, ch_list = _select_active_columns(window, active_channels)
    n_steps = sub.shape[0]

    means = sub.mean(axis=0)
    stds = sub.std(axis=0)
    mins = sub.min(axis=0)
    maxs = sub.max(axis=0)
    ranges = maxs - mins

    # Closed-form linear least-squares slope over normalized time t in [0, 1]
    t_norm = np.linspace(0.0, 1.0, n_steps, dtype=np.float64)
    t_centered = t_norm - 0.5
    denom = float(np.dot(t_centered, t_centered))
    slopes = (t_centered @ sub) / denom if denom > 0 else np.zeros_like(means)

    parts: list[np.ndarray] = [means, stds, mins, maxs, ranges, slopes]
    if feature_config == "baseline_66":
        return np.concatenate(parts).astype(np.float64, copy=False)

    mid = n_steps // 2
    half_deltas = sub[mid:].mean(axis=0) - sub[:mid].mean(axis=0)
    parts.append(half_deltas)

    pos = {name: i for i, name in enumerate(ch_list)}
    if all(ch in pos for ch in ACCEL_CHANNELS):
        acc = sub[:, [pos[ch] for ch in ACCEL_CHANNELS]]
        acc_dyn = np.linalg.norm(acc - acc.mean(axis=0, keepdims=True), axis=1)
        parts.append(np.array([float(acc_dyn.mean()), float(acc_dyn.std())], dtype=np.float64))

    if all(ch in pos for ch in GYRO_CHANNELS):
        gyr = sub[:, [pos[ch] for ch in GYRO_CHANNELS]]
        gyr_mag = np.linalg.norm(gyr, axis=1)
        # Variance-based rotational energy is invariant to MPU6050 thermal DC bias drift
        energy = float(np.sum(np.var(gyr, axis=0)))
        parts.append(
            np.array(
                [float(gyr_mag.mean()), float(gyr_mag.std()), float(gyr_mag.max()), energy],
                dtype=np.float64,
            )
        )

    flex_indices = [pos[ch] for ch in ch_list if ch in FLEX_CHANNELS]
    if len(flex_indices) >= 2:
        contrasts = [
            float(means[flex_indices[i]] - means[flex_indices[i + 1]])
            for i in range(len(flex_indices) - 1)
        ]
        parts.append(np.asarray(contrasts, dtype=np.float64))

    return np.concatenate(parts).astype(np.float64, copy=False)


def extract_features_batch(
    windows: np.ndarray,
    *,
    feature_config: FeatureConfigName = "baseline_66",
    active_channels: Sequence[str] = ALL_CHANNELS,
) -> np.ndarray:
    arr = np.asarray(windows, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D batch array (N, T, C); got {arr.shape}")
    n_feat = len(feature_names(feature_config, active_channels=active_channels))
    if len(arr) == 0:
        return np.empty((0, n_feat), dtype=np.float64)
    return np.vstack(
        [
            extract_features(w, feature_config=feature_config, active_channels=active_channels)
            for w in arr
        ]
    )
