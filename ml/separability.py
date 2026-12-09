"""P0 Pilot Vocabulary Separability & Sensor Sufficiency Analyzer."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.dataset import build_window_dataset, load_dataset_trials
from ml.protocol import ALL_CHANNELS, FLEX_CHANNELS


def evaluate_pilot_separability(
    data_dir: Path,
    *,
    window_duration_ms: int = 1500,
    allowed_gestures: Sequence[str] | None = None,
    confusion_threshold: float = 0.15,
    subspace_dist_threshold: float = 2.0,
) -> dict[str, Any]:
    """Evaluate pairwise gesture separability, subspace aliasing, and per-channel Fisher ratios."""
    trials = load_dataset_trials(data_dir, allowed_gestures=allowed_gestures)
    ds = build_window_dataset(
        trials,
        window_duration_ms=window_duration_ms,
        hop_ms=200,
        feature_config="baseline_66",
    )

    labels = sorted(set(ds.y.tolist()))
    if len(labels) < 2:
        raise ValueError("At least 2 gesture classes are required for separability analysis.")

    # Standardize global features to compute flex vs IMU centroid distances
    scaler_all = StandardScaler()
    x_std = scaler_all.fit_transform(ds.X)

    flex_cols = [
        i for i, name in enumerate(ds.feature_names) if any(ch in name for ch in FLEX_CHANNELS)
    ]
    imu_cols = [i for i in range(len(ds.feature_names)) if i not in flex_cols]

    centroids_flex = {
        lbl: x_std[ds.y == lbl][:, flex_cols].mean(axis=0) for lbl in labels
    }
    centroids_imu = {
        lbl: x_std[ds.y == lbl][:, imu_cols].mean(axis=0) for lbl in labels
    }

    similar_flex_pairs: list[dict[str, Any]] = []
    similar_motion_pairs: list[dict[str, Any]] = []
    pair_distances: dict[tuple[str, str], tuple[float, float]] = {}

    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a, b = labels[i], labels[j]
            # RMS standardized per-dimension centroid separation
            d_flex = float(
                np.linalg.norm(centroids_flex[a] - centroids_flex[b]) / np.sqrt(max(1, len(flex_cols)))
            )
            d_imu = float(
                np.linalg.norm(centroids_imu[a] - centroids_imu[b]) / np.sqrt(max(1, len(imu_cols)))
            )
            pair_distances[(a, b)] = (d_flex, d_imu)
            if d_flex < subspace_dist_threshold / np.sqrt(5):
                similar_flex_pairs.append({"pair": [a, b], "rms_z_distance": round(d_flex, 3)})
            if d_imu < subspace_dist_threshold / np.sqrt(6):
                similar_motion_pairs.append({"pair": [a, b], "rms_z_distance": round(d_imu, 3)})

    # Leave-One-Trial-Out (zero window leakage) k-NN probe inside a leakage-free Pipeline
    logo = LeaveOneGroupOut()
    y_true_all: list[str] = []
    y_pred_all: list[str] = []
    for train_idx, test_idx in logo.split(ds.X, ds.y, groups=ds.trial_ids):
        k = min(3, max(1, len(train_idx) // len(labels)))
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=k, weights="distance")),
            ]
        )
        pipe.fit(ds.X[train_idx], ds.y[train_idx])
        preds = pipe.predict(ds.X[test_idx])
        y_true_all.extend(ds.y[test_idx].tolist())
        y_pred_all.extend(preds.tolist())

    cm = confusion_matrix(y_true_all, y_pred_all, labels=labels)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm / row_sums

    confused_pairs: list[dict[str, Any]] = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a, b = labels[i], labels[j]
            mutual_err = float(0.5 * (cm_norm[i, j] + cm_norm[j, i]))
            max_dir_err = float(max(cm_norm[i, j], cm_norm[j, i]))
            if mutual_err >= confusion_threshold or max_dir_err >= (confusion_threshold * 1.5):
                d_flex, d_imu = pair_distances[(a, b)]
                cause = (
                    "both_flex_and_imu_insufficient"
                    if (d_flex < 0.8 and d_imu < 0.8)
                    else ("similar_finger_flex" if d_flex <= d_imu else "similar_wrist_motion")
                )
                confused_pairs.append(
                    {
                        "pair": [a, b],
                        "mutual_confusion_rate": round(mutual_err, 3),
                        "max_directional_error": round(max_dir_err, 3),
                        "flex_rms_z": round(d_flex, 3),
                        "imu_rms_z": round(d_imu, 3),
                        "likely_cause": cause,
                        "recommendation": f"Replace one of ({a}, {b}) with a more biomechanically distinct ISLRTC sign.",
                    }
                )

    # Per-channel Fisher discriminant ratio & trial-to-trial repeatability audit
    # Index 0..10 in baseline_66 correspond to mean_<ch>, 11..21 correspond to std_<ch>
    channel_discriminability: dict[str, dict[str, Any]] = {}
    noisy_or_unstable_channels: list[str] = []
    for ch_idx, ch_name in enumerate(ALL_CHANNELS):
        ch_means_per_win = ds.X[:, ch_idx]
        class_means = [float(ch_means_per_win[ds.y == lbl].mean()) for lbl in labels]
        class_vars = [float(ch_means_per_win[ds.y == lbl].var()) for lbl in labels]
        between_var = float(np.var(class_means))
        within_var = float(np.mean(class_vars))
        fisher = between_var / max(within_var, 1e-8)
        unstable = within_var > (2.5 * between_var + 0.05)
        if unstable:
            noisy_or_unstable_channels.append(ch_name)
        channel_discriminability[ch_name] = {
            "fisher_ratio": round(fisher, 3),
            "between_class_var": round(between_var, 5),
            "within_class_var": round(within_var, 5),
            "mechanically_unstable": unstable,
        }

    overall_acc = float(np.trace(cm) / max(1, int(cm.sum())))
    return {
        "data_source": ds.data_source,
        "window_duration_ms": window_duration_ms,
        "n_trials": len(trials),
        "n_windows": int(len(ds.y)),
        "labels": labels,
        "loto_knn_accuracy": round(overall_acc, 4),
        "confusion_matrix": cm.tolist(),
        "confused_pairs": confused_pairs,
        "similar_flex_pairs": similar_flex_pairs,
        "similar_motion_pairs": similar_motion_pairs,
        "channel_discriminability": channel_discriminability,
        "noisy_or_unstable_channels": noisy_or_unstable_channels,
        "vocabulary_ready": len(confused_pairs) == 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SignBridge Pilot Vocabulary Separability Tool")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--window-ms", type=int, default=1500)
    args = parser.parse_args(argv)

    rep = evaluate_pilot_separability(args.data, window_duration_ms=args.window_ms)
    sys.stdout.write(json.dumps(rep, indent=2) + "\n")
    return 0 if rep["vocabulary_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
