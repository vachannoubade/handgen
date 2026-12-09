"""Provenance-enforced dataset loading and zero-leakage window extraction."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from ml.features import FeatureConfigName, extract_features_batch, feature_names
from ml.preprocess import slice_trial_windows
from ml.protocol import ALL_CHANNELS, N_CHANNELS, ProvenanceError, validate_data_source


@dataclass(frozen=True)
class TrialRecord:
    trial_id: str
    gesture: str
    data_source: str
    participant_id: str
    session_id: str
    split: str
    consent_recorded: bool
    calibrated: bool
    timestamps_ms: np.ndarray
    values: np.ndarray
    csv_path: Path
    protocol_mode: str = "firmware_0_1"
    input_scale_mode: str = "firmware_0_1"
    preprocessing_version: str = "v1.0"
    raw_jsonl_path: Path | None = None


@dataclass(frozen=True)
class WindowDataset:
    X: np.ndarray
    y: np.ndarray
    trial_ids: np.ndarray
    session_ids: np.ndarray
    splits: np.ndarray
    participant_ids: np.ndarray
    data_source: str
    window_duration_ms: int
    feature_config: FeatureConfigName
    active_channels: tuple[str, ...]
    feature_names: tuple[str, ...]


def load_trial_pair(csv_path: Path, *, require_genuine: bool = False) -> TrialRecord:
    meta_path = csv_path.with_suffix(".meta.json")
    if not meta_path.is_file():
        raise ProvenanceError(f"Missing provenance metadata file for {csv_path.name}: {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    source = validate_data_source(meta.get("data_source"), require_genuine=require_genuine)
    # Enforce the repository's reserved provenance directories even when a
    # caller selects an individual session below one of those roots.
    parents = [(parent.parent.name, parent.name) for parent in csv_path.parents]
    if ("data", "raw") in parents and source != "genuine_isl_glove":
        raise ProvenanceError(f"Simulated trial found under data/raw: {csv_path}")
    if ("data", "simulated") in parents and source != "simulated":
        raise ProvenanceError(f"Genuine trial found under data/simulated: {csv_path}")
    if meta.get("consent_recorded") is not True:
        raise ProvenanceError(f"Trial {csv_path.name} lacks explicit consent_recorded=true.")

    gesture = str(meta.get("gesture", "")).strip()
    trial_id = str(meta.get("trial_id", csv_path.stem)).strip()
    participant_id = str(meta.get("participant_id", "")).strip()
    session_id = str(meta.get("session_id", "")).strip()
    split = str(meta.get("split", "train")).strip()
    if not (gesture and trial_id and participant_id and session_id):
        raise ProvenanceError(f"Incomplete provenance fields in {meta_path}")
    if source == "genuine_isl_glove" and ("data", "raw") in parents:
        root = next(p for p in csv_path.parents if p.name == "raw" and p.parent.name == "data")
        if csv_path.relative_to(root).parts[:-1] != (session_id, participant_id, gesture):
            raise ProvenanceError(f"Trial metadata disagrees with session/participant/gesture path: {csv_path}")
    if source == "genuine_isl_glove" and gesture.startswith("SIM_"):
        raise ProvenanceError(f"Genuine ISL trial cannot carry SIM_ gesture label: {gesture!r}")

    if source == "genuine_isl_glove" and meta.get("calibrated") is not True:
        raise ProvenanceError(f"Genuine training trial {csv_path.name} requires calibrated=true.")
    quality = meta.get("quality")
    if source == "genuine_isl_glove" and isinstance(quality, dict):
        if quality.get("overall_status") == "FAIL" or quality.get("valid") is False:
            raise ProvenanceError(
                f"Genuine trial {csv_path.name} failed quality checks and cannot enter training."
            )
    if split == "test" and ("pilot" in session_id.lower() or meta.get("pilot") is True):
        raise ProvenanceError("Pilot sessions cannot enter the final test split.")
    if split not in {"train", "val", "test"}:
        raise ProvenanceError(f"Unknown split {split!r} for {csv_path.name}.")
    timestamps: list[int] = []
    rows: list[list[float]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        expected_header = ["timestamp_ms", *ALL_CHANNELS]
        if header != expected_header:
            raise ValueError(f"Invalid CSV header in {csv_path}: {header!r} != {expected_header!r}")
        for line_idx, row in enumerate(reader, start=2):
            if len(row) != 1 + N_CHANNELS:
                raise ValueError(f"Malformed row at {csv_path}:{line_idx}")
            timestamps.append(int(row[0]))
            rows.append([float(v) for v in row[1:]])

    if len(timestamps) < 5:
        raise ValueError(f"Trial {csv_path} has too few samples ({len(timestamps)}).")

    raw_name = meta.get("raw_jsonl_file")
    if raw_name and raw_name != csv_path.with_suffix(".raw.jsonl").name:
        raise ProvenanceError(f"Unexpected raw telemetry filename for {csv_path}")
    raw_jsonl_path = csv_path.with_name(str(raw_name)) if raw_name else csv_path.with_suffix(".raw.jsonl")
    if not raw_jsonl_path.is_file():
        raw_jsonl_path = None
    proto_mode = str(meta.get("protocol_mode") or meta.get("quality", {}).get("protocol_mode") or "firmware_0_1")
    scale_mode = str(
        meta.get("input_scale_mode")
        or meta.get("quality", {}).get("input_scale_mode")
        or ("raw_adc" if proto_mode == "firmware_v1_raw" else proto_mode)
    )
    prep_ver = str(meta.get("preprocessing_version") or "v1.0")

    if source == "genuine_isl_glove":
        from ml.firmware_adapter import FirmwareConfig, parse_firmware_line
        from ml.preprocess import CalibrationProfile

        if raw_jsonl_path is None or not raw_name:
            raise ProvenanceError(f"Missing or mismatched raw telemetry for {csv_path}")
        if not isinstance(quality, dict) or quality.get("valid") is not True or quality.get("overall_status") not in {"PASS", "WARN"}:
            raise ProvenanceError(f"Missing passing quality metadata for {csv_path}")
        if (not meta.get("split") or quality.get("n_samples") != len(rows)
                or quality.get("input_scale_mode") != scale_mode or quality.get("protocol_mode") != proto_mode
                or trial_id != csv_path.stem or meta.get("recording_id") != trial_id
                or meta.get("gesture_label") != gesture or meta.get("channels") != list(ALL_CHANNELS)
                or meta.get("n_samples") != len(rows) or meta.get("observed_packet_count") != len(rows)
                or meta.get("duration_ms") != timestamps[-1] - timestamps[0] or np.any(np.diff(timestamps) <= 0)):
            raise ProvenanceError(f"Inconsistent trial metadata for {csv_path}")
        cfg = FirmwareConfig(protocol_mode=proto_mode, adc_attenuation=meta.get("adc_attenuation", "unverified"))
        if any(meta.get(k) != v for k, v in cfg.to_metadata().items()):
            raise ProvenanceError(f"Incompatible hardware metadata for {csv_path}")
        try:
            cal = CalibrationProfile.from_dict(meta.get("calibration_params") or {})
        except (KeyError, TypeError, ValueError) as exc:
            raise ProvenanceError(f"Invalid embedded calibration for {csv_path}") from exc
        if (cal.participant_id, cal.session_id, cal.glove_id, cal.protocol_mode, cal.input_scale_mode,
                cal.data_source, cal.adc_attenuation) != (participant_id, session_id, meta.get("glove_id"),
                proto_mode, scale_mode, source, cfg.adc_attenuation):
            raise ProvenanceError(f"Calibration identity mismatch for {csv_path}")
        previous_seq = None
        raw_values = []
        with raw_jsonl_path.open(encoding="utf-8") as stream:
            for i, line in enumerate(stream):
                pkt = parse_firmware_line(line, config=cfg).packet
                if pkt is None or pkt.simulated or i >= len(rows) or pkt.timestamp_ms != timestamps[i]:
                    raise ProvenanceError(f"Raw sample mismatch for {csv_path}")
                if previous_seq is not None and not 0 < ((pkt.sequence - previous_seq) & 0xffffffff) < 2**31:
                    raise ProvenanceError(f"Duplicate or reordered raw telemetry for {csv_path}")
                previous_seq = pkt.sequence
                raw_values.append(pkt.values)
        if len(raw_values) != len(rows) or not np.allclose(cal.apply_array(np.asarray(raw_values)), rows, atol=0.0000051, rtol=0):
            raise ProvenanceError(f"Calibrated samples disagree with raw telemetry for {csv_path}")

    return TrialRecord(
        trial_id=trial_id,
        gesture=gesture,
        data_source=source,
        participant_id=participant_id,
        session_id=session_id,
        split=split,
        consent_recorded=True,
        calibrated=bool(meta.get("calibrated", True)),
        timestamps_ms=np.asarray(timestamps, dtype=np.int64),
        values=np.asarray(rows, dtype=np.float64),
        csv_path=csv_path,
        protocol_mode=proto_mode,
        input_scale_mode=scale_mode,
        preprocessing_version=prep_ver,
        raw_jsonl_path=raw_jsonl_path,
    )


def audit_dataset_integrity(data_dir: Path) -> dict[str, Any]:
    """Detect incomplete writes (.tmp), orphan sidecars, orphan raw JSONL files, and missing metadata."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")
    temp_files = sorted(str(p) for p in data_dir.rglob("*.tmp"))
    csv_files = set(data_dir.rglob("*.csv"))
    meta_files = set(data_dir.rglob("*.meta.json"))
    raw_files = set(data_dir.rglob("*.raw.jsonl"))
    expected_meta = {p.with_suffix(".meta.json") for p in csv_files}
    expected_raw = {p.with_suffix(".raw.jsonl") for p in csv_files}
    missing_meta = sorted(str(p.with_suffix("").with_suffix(".csv")) for p in expected_meta - meta_files)
    orphan_meta = sorted(str(p) for p in meta_files - expected_meta)
    orphan_raw = sorted(str(p) for p in raw_files - expected_raw)
    invalid = []
    for csv_path in sorted(csv_files):
        if csv_path.with_suffix(".meta.json") in meta_files:
            try:
                record = load_trial_pair(csv_path)
                if record.protocol_mode == "firmware_v1_raw" and record.raw_jsonl_path is None:
                    raise ProvenanceError("Missing raw-first telemetry")
            except (KeyError, IndexError, TypeError, ValueError, OSError) as exc:
                invalid.append(f"{csv_path}: {exc}")
    return {
        "clean": not (temp_files or missing_meta or orphan_meta or orphan_raw or invalid),
        "invalid_trials": invalid,
        "temp_files": temp_files,
        "missing_meta": missing_meta,
        "orphan_meta": orphan_meta,
        "orphan_raw_jsonl": orphan_raw,
    }


def load_dataset_trials(
    data_dir: Path,
    *,
    require_genuine: bool = False,
    allowed_gestures: Sequence[str] | None = None,
    splits: set[str] | None = None,
) -> list[TrialRecord]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    csv_files = sorted(data_dir.rglob("*.csv"))
    if not csv_files:
        raise ValueError(f"No trial CSV files found under {data_dir}")

    allowed = set(allowed_gestures) if allowed_gestures is not None else None
    trials: list[TrialRecord] = []
    sources_seen: set[str] = set()
    trial_ids_seen: set[str] = set()

    assignments = {}
    for csv_path in csv_files:
        if splits is not None:
            sidecar = csv_path.with_suffix(".meta.json")
            if not sidecar.is_file():
                raise ProvenanceError(f"Missing provenance metadata file for {csv_path}")
            meta = json.loads(sidecar.read_text(encoding="utf-8"))
            split = meta.get("split")
            session = meta.get("session_id")
            if split not in {"train", "val", "test"} or not session:
                raise ProvenanceError(f"Invalid split/session in {sidecar}")
            if assignments.setdefault(session, split) != split:
                from ml.evaluate import DataLeakageError
                raise DataLeakageError(f"Session {session} has conflicting split assignments.")
            if split not in splits:
                continue
        rec = load_trial_pair(csv_path, require_genuine=require_genuine)
        sources_seen.add(rec.data_source)
        if len(sources_seen) > 1:
            raise ProvenanceError(
                f"Mixed data_source values {sorted(sources_seen)} in {data_dir}; refusing to mix simulated and genuine data."
            )
        if rec.trial_id in trial_ids_seen:
            raise ValueError(f"Duplicate trial_id {rec.trial_id!r} detected at {csv_path}")
        trial_ids_seen.add(rec.trial_id)
        if allowed is None or rec.gesture in allowed:
            trials.append(rec)

    if not trials:
        raise ValueError(f"No matching trials loaded from {data_dir} for gestures={allowed_gestures}")
    return trials


def build_window_dataset(
    trials: Sequence[TrialRecord],
    *,
    window_duration_ms: int = 2000,
    hop_ms: int = 200,
    feature_config: FeatureConfigName = "baseline_66",
    active_channels: Sequence[str] = ALL_CHANNELS,
) -> WindowDataset:
    if not trials:
        raise ValueError("Cannot build WindowDataset from empty trial list.")
    sources = {t.data_source for t in trials}
    if len(sources) != 1:
        raise ProvenanceError(f"Mixed data_source values in trials: {sorted(sources)}")
    data_source = next(iter(sources))

    x_blocks: list[np.ndarray] = []
    y_list: list[str] = []
    tid_list: list[str] = []
    sid_list: list[str] = []
    split_list: list[str] = []
    pid_list: list[str] = []

    ch_tuple = tuple(active_channels)
    f_names = tuple(feature_names(feature_config, active_channels=ch_tuple))

    for tr in trials:
        wins = slice_trial_windows(
            tr.timestamps_ms,
            tr.values,
            window_duration_ms=window_duration_ms,
            hop_ms=hop_ms,
        )
        if len(wins) == 0:
            continue
        feats = extract_features_batch(
            wins, feature_config=feature_config, active_channels=ch_tuple
        )
        n_w = len(feats)
        x_blocks.append(feats)
        y_list.extend([tr.gesture] * n_w)
        tid_list.extend([tr.trial_id] * n_w)
        sid_list.extend([tr.session_id] * n_w)
        split_list.extend([tr.split] * n_w)
        pid_list.extend([tr.participant_id] * n_w)

    if not x_blocks:
        raise ValueError(
            f"Zero valid {window_duration_ms}ms windows could be sliced from {len(trials)} trials."
        )

    return WindowDataset(
        X=np.vstack(x_blocks),
        y=np.asarray(y_list, dtype=str),
        trial_ids=np.asarray(tid_list, dtype=str),
        session_ids=np.asarray(sid_list, dtype=str),
        splits=np.asarray(split_list, dtype=str),
        participant_ids=np.asarray(pid_list, dtype=str),
        data_source=data_source,
        window_duration_ms=window_duration_ms,
        feature_config=feature_config,
        active_channels=ch_tuple,
        feature_names=f_names,
    )
