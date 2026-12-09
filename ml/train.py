"""Local CPU Random Forest trainer with P1 window/feature/SVM comparators and reduced-channel support."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ml.dataset import build_window_dataset, load_dataset_trials
from ml.evaluate import DataLeakageError, check_promotion_gate, evaluate_estimator, resolve_split_indices
from ml.features import FeatureConfigName
from ml.protocol import (
    ALL_CHANNELS,
    BACKGROUND_LABELS,
    ChannelMismatchError,
    DEFAULT_LABELS_PATH,
    REPO_ROOT,
    load_labels_config,
)
from ml.registry import ModelRegistry, build_model_bundle


def make_random_forest(seed: int = 42, n_estimators: int = 100) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=14,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=1,
    )


def make_svm_comparator(seed: int = 42, *, folds=2) -> CalibratedClassifierCV:
    """Fit the scaler within each training fold of the calibrated comparator."""
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(C=3.0, class_weight="balanced", random_state=seed)),
    ])
    return CalibratedClassifierCV(pipeline, cv=folds)


def validation_thresholds(model, X, y):
    """Prefer the existing thresholds on ties, subject to the background FP gate."""
    probabilities = model.predict_proba(X)
    sorted_p = np.sort(probabilities, axis=1)
    confidence = sorted_p[:, -1]
    margin = confidence - sorted_p[:, -2]
    predicted = model.classes_[probabilities.argmax(axis=1)]
    background = np.isin(y, BACKGROUND_LABELS)
    foreground = [label for label in model.classes_ if label not in BACKGROUND_LABELS]
    best_score = None
    best = {}
    for conf in (.62, .7, .8, .55):
        for gap in (.18, .25, .35, .12):
            accepted = (confidence >= conf) & (margin >= gap) & ~np.isin(predicted, BACKGROUND_LABELS)
            bg_rate = accepted[background].mean()
            recalls = [np.mean((accepted & (predicted == label))[y == label]) for label in foreground]
            score = (bg_rate <= .08, min(recalls), -bg_rate, np.mean(recalls))
            if best_score is None or score > best_score:
                best_score = score
                best = {"tau_conf": conf, "tau_margin": gap}
    return best


def run_training_workflow(
    *,
    data_dir: Path,
    models_root: Path = REPO_ROOT / "models",
    model_version: str | None = None,
    phase: str | None = None,
    allowed_gestures: Sequence[str] | None = None,
    window_duration_ms: int = 1500,
    feature_config: FeatureConfigName = "baseline_66",
    exclude_channels: Sequence[str] = (),
    compare_windows_ms: Sequence[int] | None = None,
    compare_features: bool = False,
    compare_svm: bool = False,
    validation_only: bool = False,
    promote: bool = True,
    labels_path: Path = DEFAULT_LABELS_PATH,
    seed: int = 42,
    n_estimators: int = 100,
) -> dict[str, Any]:
    """Train primary Random Forest, evaluate strictly across isolated sessions, and version bundle."""
    labels_cfg = load_labels_config(labels_path)
    trials = load_dataset_trials(data_dir, splits={"train", "val"} if validation_only else None)
    data_source = trials[0].data_source
    if allowed_gestures is None and phase is not None:
        if data_source == "genuine_isl_glove":
            allowed_gestures = labels_cfg.phase_vocabulary(phase)
        else:
            count = len(labels_cfg.phase_words(phase))
            allowed_gestures = [f"SIM_WORD_{i:02}" for i in range(1, count + 1)] + list(BACKGROUND_LABELS)
    if allowed_gestures is not None:
        trials = [trial for trial in trials if trial.gesture in allowed_gestures]

    excluded_set = set(exclude_channels)
    unknown_ex = excluded_set - set(ALL_CHANNELS)
    if unknown_ex:
        raise ChannelMismatchError(f"Unknown channel(s) in exclude_channels: {sorted(unknown_ex)}")
    active_channels = tuple(ch for ch in ALL_CHANNELS if ch not in excluded_set)
    if len(active_channels) < 6:
        raise ChannelMismatchError("At least 6 active channels are required.")

    assignments = {}
    for trial in trials:
        if assignments.setdefault(trial.session_id, trial.split) != trial.split:
            raise DataLeakageError(f"Session {trial.session_id} has conflicting split assignments.")
    prep_versions = {t.preprocessing_version for t in trials}
    if len(prep_versions) > 1:
        raise ValueError(f"Mixed preprocessing versions across trials: {sorted(prep_versions)}")
    scale_modes = {t.input_scale_mode for t in trials}
    if len(scale_modes) > 1:
        raise ValueError(f"Mixed input_scale_mode across trials: {sorted(scale_modes)}")
    proto_modes = {t.protocol_mode for t in trials}
    dataset_prep_version = next(iter(prep_versions))
    dataset_scale_mode = next(iter(scale_modes))
    if len(proto_modes) != 1:
        raise ValueError(f"Mixed input protocols across trials: {sorted(proto_modes)}")
    dataset_protocol_mode = next(iter(proto_modes))
    development_trials = [trial for trial in trials if trial.split != "test"]
    ds = build_window_dataset(
        development_trials if validation_only else trials,
        window_duration_ms=window_duration_ms,
        feature_config=feature_config,
        active_channels=active_channels,
    )
    train_idx, val_idx, test_idx, eval_scope = resolve_split_indices(ds)
    vocab = sorted(set(ds.y[train_idx].tolist()))
    if set(ds.y[val_idx]) != set(vocab):
        raise ValueError("Training and validation must cover the same vocabulary.")

    if not set(BACKGROUND_LABELS).issubset(vocab) or not set(vocab).difference(BACKGROUND_LABELS):
        raise ValueError("Train and validate at least one foreground word plus IDLE and OTHER.")
    if allowed_gestures and set(vocab) != set(allowed_gestures):
        raise ValueError("Missing training or validation recordings for the selected vocabulary.")
    rf = make_random_forest(seed=seed, n_estimators=n_estimators)
    rf.fit(ds.X[train_idx], ds.y[train_idx])
    thresholds = validation_thresholds(rf, ds.X[val_idx], ds.y[val_idx])
    val_metrics = evaluate_estimator(rf, ds.X[val_idx], ds.y[val_idx], labels=vocab, **thresholds)

    summary: dict[str, Any] = {
        "data_source": data_source,
        "evaluation_scope": eval_scope,
        "leakage_check_passed": True,
        "active_channels": list(active_channels),
        "window_duration_ms": window_duration_ms,
        "feature_config": feature_config,
        "supported_vocabulary": vocab,
        "validation_metrics": val_metrics,
        "validation_thresholds": thresholds,
        "n_estimators": n_estimators,
    }

    # Optional P1 validation-only comparisons (NEVER touch test_idx)
    if compare_windows_ms:
        win_cmp: dict[str, Any] = {}
        for w_ms in compare_windows_ms:
            ds_w = build_window_dataset(
                development_trials,
                window_duration_ms=w_ms,
                feature_config=feature_config,
                active_channels=active_channels,
            )
            tr_w, va_w, _, _ = resolve_split_indices(ds_w)
            m_w = make_random_forest(seed=seed, n_estimators=n_estimators)
            m_w.fit(ds_w.X[tr_w], ds_w.y[tr_w])
            ev_w = evaluate_estimator(m_w, ds_w.X[va_w], ds_w.y[va_w], labels=vocab,
                                      **validation_thresholds(m_w, ds_w.X[va_w], ds_w.y[va_w]))
            win_cmp[str(w_ms)] = {
                "macro_f1": ev_w["macro_f1"],
                "worst_foreground_recall": ev_w["worst_foreground_recall"],
                "other_false_positive_rate": ev_w["other_false_positive_rate"],
            }
        summary["window_comparison_val"] = win_cmp

    if compare_features:
        alt_cfg: FeatureConfigName = "extended_87" if feature_config == "baseline_66" else "baseline_66"
        ds_f = build_window_dataset(
            development_trials,
            window_duration_ms=window_duration_ms,
            feature_config=alt_cfg,
            active_channels=active_channels,
        )
        tr_f, va_f, _, _ = resolve_split_indices(ds_f)
        m_f = make_random_forest(seed=seed, n_estimators=n_estimators)
        m_f.fit(ds_f.X[tr_f], ds_f.y[tr_f])
        ev_f = evaluate_estimator(m_f, ds_f.X[va_f], ds_f.y[va_f], labels=vocab,
                                  **validation_thresholds(m_f, ds_f.X[va_f], ds_f.y[va_f]))
        summary["feature_comparison_val"] = {
            feature_config: val_metrics["macro_f1"],
            alt_cfg: ev_f["macro_f1"],
        }

    if compare_svm:
        groups = ds.trial_ids[train_idx]
        folds = list(StratifiedGroupKFold(2, shuffle=True, random_state=seed).split(
            ds.X[train_idx], ds.y[train_idx], groups=groups))
        svm_pipe = make_svm_comparator(seed=seed, folds=folds)
        svm_pipe.fit(ds.X[train_idx], ds.y[train_idx])
        ev_svm = evaluate_estimator(svm_pipe, ds.X[val_idx], ds.y[val_idx], labels=vocab,
                                    **validation_thresholds(svm_pipe, ds.X[val_idx], ds.y[val_idx]))
        summary["svm_comparison_val"] = {
            "rf_macro_f1": val_metrics["macro_f1"],
            "svm_macro_f1": ev_svm["macro_f1"],
        }

    # Evaluate untouched final test session if present
    if test_idx is not None and len(test_idx) > 0:
        if set(ds.y[test_idx]) != set(vocab):
            raise ValueError("Final test sessions must cover the frozen model vocabulary.")
        summary["test_metrics"] = evaluate_estimator(
            rf, ds.X[test_idx], ds.y[test_idx], labels=vocab, **thresholds
        )

    track = "genuine" if data_source == "genuine_isl_glove" else "simulated"
    registry = ModelRegistry(models_root=models_root, track=track)

    prev_f1: float | None = None
    if registry.active_version is not None:
        prev_info = registry.list_versions().get(registry.active_version, {})
        if prev_info.get("macro_f1") is not None:
            prev_f1 = float(prev_info["macro_f1"])

    gate = check_promotion_gate(val_metrics, previous_macro_f1=prev_f1)
    summary["promotion_gate"] = gate

    fg_count = len([g for g in vocab if not labels_cfg.is_background(g)])
    if model_version is None:
        idx_num = len(registry.list_versions()) + 1
        prefix = "v" if track == "genuine" else "sim_v"
        suffix = f"_{len(active_channels)}ch" if len(active_channels) < len(ALL_CHANNELS) else ""
        model_version = f"{prefix}{idx_num}_{fg_count}words{suffix}"

    text_map = {lbl: labels_cfg.text_for(lbl) for lbl in vocab}
    provenance = {
        "data_source": data_source,
        "consent_recorded": True,
        "protocol_mode": dataset_protocol_mode,
        "input_scale_mode": dataset_scale_mode,
        "preprocessing_version": dataset_prep_version,
        "phase": phase,
        "validation_only": validation_only,
        "n_trials": len(trials),
        "n_windows_train": len(train_idx),
        "participants": sorted({t.participant_id for t in trials}),
        "sessions": sorted({t.session_id for t in trials}),
        "development_trial_ids": sorted(t.trial_id for t in development_trials),
    }
    calib_req = {
        "input_scale_mode": dataset_scale_mode,
        "protocol_mode": dataset_protocol_mode,
        "preprocessing_version": dataset_prep_version,
        "sensor_channels": list(active_channels),
        "sensor_units": {
            "flex": dataset_scale_mode,
            "accel": "m/s^2",
            "gyro": "rad/s",
        },
        "requires_wearer_calibration": True,
    }
    bundle = build_model_bundle(
        estimator=rf,
        model_version=model_version,
        supported_vocabulary=vocab,
        text_map=text_map,
        dataset_provenance=provenance,
        active_channels=active_channels,
        feature_config=feature_config,
        window_duration_ms=window_duration_ms,
        calibration_requirements=calib_req,
        evaluation_scope=eval_scope,
        validation_metrics=val_metrics,
        thresholds=thresholds,
    )

    should_promote = bool(promote and gate["passed"])
    bundle_path = registry.register(bundle, promote=should_promote, eval_report=summary)
    summary["model_version"] = model_version
    summary["promoted"] = should_promote
    summary["active_version"] = registry.active_version
    summary["bundle_path"] = str(bundle_path)
    return summary


def evaluate_frozen_phase(data_dir: Path, registry: ModelRegistry, phase: str, version: str) -> dict:
    """Score the signed validation-selected estimator without fitting or retuning."""
    if version == "latest":
        raise ValueError("Select the explicit frozen model version.")
    bundle = registry.load(version)
    provenance = bundle["dataset_provenance"]
    if provenance.get("phase") != phase or provenance.get("validation_only") is not True:
        raise ValueError("Select a validation-only model from the same phase.")
    vocab = bundle["supported_vocabulary"]
    req = bundle["calibration_requirements"]
    trials = load_dataset_trials(data_dir, splits={"test"}, allowed_gestures=vocab)
    if set(provenance["sessions"]).intersection(t.session_id for t in trials) or set(
            provenance["development_trial_ids"]).intersection(t.trial_id for t in trials):
        raise DataLeakageError("Frozen development recordings overlap the final test split.")
    for t in trials:
        if (t.data_source, t.protocol_mode, t.input_scale_mode, t.preprocessing_version) != (
                provenance["data_source"], req["protocol_mode"], req["input_scale_mode"], req["preprocessing_version"]):
            raise ValueError("Final test recordings differ from the frozen preprocessing or provenance.")
    ds = build_window_dataset(trials, window_duration_ms=bundle["window_duration_ms"],
                              active_channels=bundle["active_channels"], feature_config=bundle["feature_config"])
    if set(ds.y) != set(vocab):
        raise ValueError("Final test sessions must cover the frozen model vocabulary.")
    thresholds = bundle["thresholds"]
    metrics = evaluate_estimator(bundle["estimator"], ds.X, ds.y, labels=vocab,
                                 tau_conf=thresholds["tau_conf"], tau_margin=thresholds["tau_margin"])
    return {"data_source": provenance["data_source"], "phase": phase, "model_version": version,
            "test_metrics": metrics, "validation_thresholds": thresholds,
            "feature_config": bundle["feature_config"], "active_channels": bundle["active_channels"],
            "window_duration_ms": bundle["window_duration_ms"], "n_estimators": bundle["estimator"].n_estimators}


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if "--evaluate-frozen" in arguments:
        final = argparse.ArgumentParser(description="Evaluate a frozen phase model on reserved test recordings")
        final.add_argument("--data", type=Path, required=True)
        final.add_argument("--models-root", type=Path, default=REPO_ROOT / "models")
        final.add_argument("--evaluate-frozen", required=True)
        final.add_argument("--track", choices=["simulated", "genuine"], required=True)
        final.add_argument("--phase", choices=list("ABCDE"), required=True)
        args = final.parse_args(arguments)
        registry = ModelRegistry(models_root=args.models_root, track=args.track)
        print(json.dumps(evaluate_frozen_phase(args.data, registry, args.phase, args.evaluate_frozen), indent=2))
        return 0
    parser = argparse.ArgumentParser(description="SignBridge Random Forest Training Pipeline")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models-root", type=Path, default=REPO_ROOT / "models")
    parser.add_argument("--model-version", default=None)
    parser.add_argument("--phase", choices=["A", "B", "C", "D", "E"], default=None)
    parser.add_argument("--window-ms", type=int, default=1500)
    parser.add_argument("--feature-config", choices=["baseline_66", "extended_87"], default="baseline_66")
    parser.add_argument("--exclude-channels", nargs="*", default=[])
    parser.add_argument("--compare-windows", action="store_true")
    parser.add_argument("--compare-features", action="store_true")
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--validation-only", action="store_true", help="Omit final-test windows and metrics during development.")
    parser.add_argument("--compare-svm", action="store_true")
    parser.add_argument("--no-promote", action="store_true")
    args = parser.parse_args(argv)

    res = run_training_workflow(
        data_dir=args.data,
        models_root=args.models_root,
        model_version=args.model_version,
        phase=args.phase,
        window_duration_ms=args.window_ms,
        feature_config=args.feature_config,  # type: ignore[arg-type]
        exclude_channels=args.exclude_channels,
        compare_windows_ms=[500, 1000, 1500, 2000] if args.compare_windows else None,
        compare_features=args.compare_features,
        compare_svm=args.compare_svm,
        validation_only=args.validation_only,
        n_estimators=args.n_estimators,
        promote=not args.no_promote,
    )
    banner = (
        "=== GENUINE ISL EVALUATION ==="
        if res["data_source"] == "genuine_isl_glove"
        else "=== SIMULATED PIPELINE CHECK (NOT REAL ISL ACCURACY) ==="
    )
    sys.stdout.write(banner + "\n" + json.dumps(res, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
