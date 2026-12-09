"""Session-aware, leakage-guarded model evaluation and Go/No-Go phase promotion checks."""

from __future__ import annotations

import os
from typing import Any, Sequence

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from ml.dataset import WindowDataset
from ml.protocol import BACKGROUND_LABELS


class DataLeakageError(RuntimeError):
    """Raised if overlapping windows from the same trial or session cross split boundaries."""


def verify_zero_leakage(
    ds: WindowDataset,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    *,
    require_disjoint_sessions: bool = False,
) -> None:
    shared_trials = set(ds.trial_ids[train_idx]) & set(ds.trial_ids[eval_idx])
    if shared_trials:
        raise DataLeakageError(
            f"Window leakage detected: trials shared across train and eval splits: {sorted(shared_trials)[:5]}"
        )
    if require_disjoint_sessions:
        shared_sessions = set(ds.session_ids[train_idx]) & set(ds.session_ids[eval_idx])
        if shared_sessions:
            raise DataLeakageError(
                f"Session leakage detected across splits: {sorted(shared_sessions)}"
            )


def determine_evaluation_scope(
    ds: WindowDataset, train_idx: np.ndarray, eval_idx: np.ndarray
) -> str:
    train_pids = set(ds.participant_ids[train_idx].tolist())
    eval_pids = set(ds.participant_ids[eval_idx].tolist())
    if eval_pids and train_pids.isdisjoint(eval_pids):
        return "cross_signer_held_out"

    train_sids = set(ds.session_ids[train_idx].tolist())
    eval_sids = set(ds.session_ids[eval_idx].tolist())
    if eval_sids and train_sids.isdisjoint(eval_sids):
        return "within_signer_multi_session"
    return "within_session_trial_split"


def resolve_split_indices(
    ds: WindowDataset,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, str]:
    """Require independent sessions for each partition."""
    train_idx = np.flatnonzero(ds.splits == "train")
    val_idx = np.flatnonzero(ds.splits == "val")
    test_idx = np.flatnonzero(ds.splits == "test")

    if set(ds.splits) - {"train", "val", "test"}:
        raise DataLeakageError("Unknown session split. Assign train, val or test explicitly.")
    if not len(train_idx) or not len(val_idx):
        raise DataLeakageError("Separate train and validation sessions are required. Reserve test for final evaluation.")
    for left, right in ((train_idx, val_idx), (train_idx, test_idx), (val_idx, test_idx)):
        verify_zero_leakage(ds, left, right, require_disjoint_sessions=True)
    scope = determine_evaluation_scope(ds, train_idx, test_idx if len(test_idx) else val_idx)
    return train_idx, val_idx, test_idx if len(test_idx) else None, scope


def evaluate_estimator(
    estimator: Any,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    labels: Sequence[str] | None = None,
    tau_conf: float = 0.62,
    tau_margin: float = 0.18,
) -> dict[str, Any]:
    """Compute honest classification metrics + background false-speech rate."""
    ordered_labels = list(labels) if labels is not None else sorted(set(y_eval.tolist()))
    y_pred = estimator.predict(X_eval)
    proba = estimator.predict_proba(X_eval)
    classes = list(estimator.classes_)

    acc = float(accuracy_score(y_eval, y_pred))
    bal_acc = float(balanced_accuracy_score(y_eval, y_pred))
    macro_f1 = float(f1_score(y_eval, y_pred, labels=ordered_labels, average="macro", zero_division=0))
    rep_dict = classification_report(
        y_eval, y_pred, labels=ordered_labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_eval, y_pred, labels=ordered_labels)

    fg_recalls = [
        float(rep_dict[lbl]["recall"])
        for lbl in ordered_labels
        if lbl not in BACKGROUND_LABELS and lbl in rep_dict and rep_dict[lbl]["support"] > 0
    ]
    worst_fg_recall = min(fg_recalls) if fg_recalls else 0.0

    # Background false-speech rate: fraction of IDLE/OTHER windows passing confidence+margin as a spoken word
    bg_mask = np.isin(y_eval, BACKGROUND_LABELS)
    other_fpr = 0.0
    if np.any(bg_mask):
        bg_proba = proba[bg_mask]
        sorted_p = np.sort(bg_proba, axis=1)
        top1 = sorted_p[:, -1]
        top2 = sorted_p[:, -2] if bg_proba.shape[1] >= 2 else np.zeros_like(top1)
        top_cls = [classes[int(i)] for i in np.argmax(bg_proba, axis=1)]
        false_triggers = [
            (cls not in BACKGROUND_LABELS) and (p1 >= tau_conf) and ((p1 - p2) >= tau_margin)
            for cls, p1, p2 in zip(top_cls, top1, top2)
        ]
        other_fpr = float(np.mean(false_triggers))

    per_class = {
        lbl: {
            "precision": round(float(rep_dict[lbl]["precision"]), 4),
            "recall": round(float(rep_dict[lbl]["recall"]), 4),
            "f1": round(float(rep_dict[lbl]["f1-score"]), 4),
            "support": int(rep_dict[lbl]["support"]),
        }
        for lbl in ordered_labels
        if lbl in rep_dict
    }

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "worst_foreground_recall": round(worst_fg_recall, 4),
        "other_false_positive_rate": round(other_fpr, 4),
        "labels": ordered_labels,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "n_windows": int(len(y_eval)),
    }


def check_promotion_gate(
    val_metrics: dict[str, Any],
    *,
    previous_macro_f1: float | None = None,
    min_worst_recall: float = 0.75,
    max_other_fpr: float = 0.08,
    max_f1_drop: float = 0.05,
) -> dict[str, Any]:
    """Quantitative Go/No-Go check for incremental vocabulary expansion."""
    reasons: list[str] = []
    worst_rec = float(val_metrics["worst_foreground_recall"])
    other_fpr = float(val_metrics["other_false_positive_rate"])
    macro_f1 = float(val_metrics["macro_f1"])

    if worst_rec < min_worst_recall:
        reasons.append(f"worst_foreground_recall {worst_rec:.3f} < {min_worst_recall:.3f}")
    if other_fpr > max_other_fpr:
        reasons.append(f"other_false_positive_rate {other_fpr:.3f} > {max_other_fpr:.3f}")
    if previous_macro_f1 is not None and (previous_macro_f1 - macro_f1) > max_f1_drop:
        reasons.append(
            f"macro_f1 dropped by {previous_macro_f1 - macro_f1:.3f} (> {max_f1_drop:.3f}) vs prior validated model"
        )

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
    }
