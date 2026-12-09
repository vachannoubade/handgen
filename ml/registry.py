"""Local model versioning, provenance isolation, and instant rollback registry."""

from __future__ import annotations

from datetime import datetime, timezone
from contextlib import contextmanager
import argparse
import hashlib
import hmac
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any, Literal, Sequence
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import joblib
import numpy as np
import scipy
import sklearn

from ml.features import FeatureConfigName, feature_names
from ml.protocol import (
    ALL_CHANNELS,
    ProvenanceError,
    REPO_ROOT,
    SUPPORTED_WINDOW_MS,
    validate_data_source,
)

REQUIRED_BUNDLE_KEYS: tuple[str, ...] = (
    "estimator",
    "model_version",
    "supported_vocabulary",
    "dataset_provenance",
    "active_channels",
    "feature_config",
    "window_duration_ms",
    "thresholds",
    "calibration_requirements",
    "evaluation_scope",
    "validation_metrics",
    "dependency_versions",
    "created_utc",
)


def current_dependency_versions() -> dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }


def build_model_bundle(
    *,
    estimator: Any,
    model_version: str,
    supported_vocabulary: Sequence[str],
    text_map: dict[str, str],
    dataset_provenance: dict[str, Any],
    active_channels: Sequence[str] = ALL_CHANNELS,
    feature_config: FeatureConfigName = "baseline_66",
    window_duration_ms: int = 1500,
    thresholds: dict[str, Any] | None = None,
    calibration_requirements: dict[str, Any] | None = None,
    evaluation_scope: str = "within_signer_multi_session",
    validation_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if window_duration_ms not in SUPPORTED_WINDOW_MS:
        raise ValueError(f"Unsupported window_duration_ms={window_duration_ms}")
    source = validate_data_source(dataset_provenance.get("data_source"))
    if not model_version.strip():
        raise ValueError("model_version must be non-empty.")

    ch_tuple = tuple(active_channels)
    f_names = feature_names(feature_config, active_channels=ch_tuple)

    default_thresholds = {
        "tau_conf": 0.62,
        "tau_margin": 0.18,
        "stability_k": 3,
        "cooldown_ms": 1400,
    }
    if thresholds:
        default_thresholds.update(thresholds)

    default_calib = {
        "input_scale_mode": "firmware_0_1",
        "protocol_mode": "firmware_0_1",
        "preprocessing_version": "v1.0",
        "requires_wearer_calibration": True,
    }
    if calibration_requirements:
        default_calib.update(calibration_requirements)

    prov = dict(dataset_provenance)
    prov["data_source"] = source

    return {
        "estimator": estimator,
        "model_version": model_version.strip(),
        "supported_vocabulary": list(supported_vocabulary),
        "text_map": dict(text_map),
        "dataset_provenance": prov,
        "active_channels": list(ch_tuple),
        "feature_config": feature_config,
        "feature_names": f_names,
        "window_duration_ms": int(window_duration_ms),
        "thresholds": default_thresholds,
        "calibration_requirements": default_calib,
        "evaluation_scope": evaluation_scope,
        "validation_metrics": dict(validation_metrics or {}),
        "dependency_versions": current_dependency_versions(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }


def validate_bundle_schema(bundle: dict[str, Any], *, require_genuine: bool = False) -> None:
    missing = [k for k in REQUIRED_BUNDLE_KEYS if k not in bundle]
    if missing:
        raise ValueError(f"Model bundle missing required metadata keys: {missing}")
    prov = bundle["dataset_provenance"]
    validate_data_source(prov.get("data_source"), require_genuine=require_genuine)
    if require_genuine and any(label.startswith("SIM_") for label in bundle["supported_vocabulary"]):
        raise ProvenanceError("Genuine models cannot include simulated gesture labels.")
    if require_genuine and prov.get("consent_recorded") is not True:
        raise ProvenanceError("Genuine model bundle requires consent_recorded=true in provenance.")
    if int(bundle["window_duration_ms"]) not in SUPPORTED_WINDOW_MS:
        raise ValueError(f"Unsupported bundle window_duration_ms={bundle['window_duration_ms']!r}")
    expected_fnames = feature_names(bundle["feature_config"], active_channels=bundle["active_channels"])
    if "feature_names" in bundle and list(bundle["feature_names"]) != expected_fnames:
        raise ValueError("Model bundle feature_names do not match feature_config and active_channels.")
    est = bundle.get("estimator")
    n_in = getattr(est, "n_features_in_", None)
    if n_in is not None and int(n_in) != len(expected_fnames):
        raise ValueError(
            f"Model estimator expects {n_in} features, but config requires {len(expected_fnames)}."
        )
    prep_ver = bundle["calibration_requirements"].get("preprocessing_version", "v1.0")
    if prep_ver != "v1.0":
        raise ValueError(f"Incompatible bundle preprocessing_version={prep_ver!r}; expected 'v1.0'.")


class CorruptBundleError(RuntimeError):
    """No trusted, complete local artifact is available."""


# This local secret is deliberately independent of user-selectable import roots.
# Protect the workspace with the user's OS permissions. Never ship this file.
TRUST_KEY = REPO_ROOT / "ml" / ".local-signing-key"


def _local_key(*, create: bool = False) -> bytes:
    if create and not TRUST_KEY.exists():
        TRUST_KEY.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=TRUST_KEY.parent, delete=False) as f:
            temp = Path(f.name)
            f.write(os.urandom(32))
        try:
            os.link(temp, TRUST_KEY)  # atomic publication without replacing another writer
        except FileExistsError:
            pass
        except PermissionError:
            try:
                with TRUST_KEY.open("xb") as dst:
                    dst.write(temp.read_bytes())
            except FileExistsError:
                pass
        finally:
            temp.unlink()
    key = TRUST_KEY.read_bytes()
    if len(key) != 32:
        raise CorruptBundleError("Local signing key invalid. Restore the protected key or retrain.")
    return key


@contextmanager
def _writer_lock(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".registry.lock").open("a+b") as fh:
        fh.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_EX)
        yield  # closing the handle releases the OS lock, including on process exit


def _check_version(version: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", version) or version == "latest":
        raise ValueError(f"Invalid immutable model version {version!r}")


def _tag(key: bytes, track: str, version: str, payload: bytes) -> str:
    signed = hmac.new(key, f"{track}/{version}\\0".encode(), hashlib.sha256)
    signed.update(payload)
    return signed.hexdigest()


class ModelRegistry:
    """Manages immutable model versions (v1..v5) and instant rollback without retraining."""

    def __init__(
        self,
        *,
        models_root: Path = REPO_ROOT / "models",
        track: Literal["genuine", "simulated"] = "genuine",
    ) -> None:
        if track not in ("genuine", "simulated"):
            raise ValueError(f"Unknown registry track {track!r}")
        self.models_root = models_root
        self.track = track
        self.track_dir = models_root / track
        self.index_path = self.track_dir / "registry.json"

    def _read_index(self) -> dict[str, Any]:
        if not self.index_path.is_file():
            return {"track": self.track, "active_version": None, "versions": {}}
        try:
            index = json.loads(self.index_path.read_text(encoding="utf-8"))
            versions = index["versions"]
            if (index["track"] != self.track or not isinstance(versions, dict)
                    or index["active_version"] is not None and index["active_version"] not in versions):
                raise ValueError("invalid track, versions or active pointer")
            for version, entry in versions.items():
                _check_version(version)
                if not isinstance(entry, dict) or entry.get("model_version") != version:
                    raise ValueError(f"invalid registered metadata for {version}")
            return index
        except (AttributeError, KeyError, TypeError, ValueError, OSError) as exc:
            raise CorruptBundleError(f"Invalid registry {self.index_path}. Stop writers and restore registry.backup.json from a known-good update.") from exc

    def _write_index(self, index: dict[str, Any]) -> None:
        self.track_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(index, indent=2), encoding="utf-8")
        if self.index_path.exists():
            backup = self.track_dir / "registry.backup.tmp"
            shutil.copyfile(self.index_path, backup)
            backup.replace(self.track_dir / "registry.backup.json")
        tmp.replace(self.index_path)

    @property
    def active_version(self) -> str | None:
        return self._read_index().get("active_version")

    def list_versions(self) -> dict[str, Any]:
        return dict(self._read_index().get("versions", {}))

    def inspect_versions(self) -> dict[str, dict[str, Any]]:
        """Inspect registered versions without deserializing bundles, reporting compatibility clearly."""
        versions = self.list_versions()
        statuses: dict[str, dict[str, Any]] = {}
        try:
            key = _local_key(create=False)
            key_error: str | None = None
        except (OSError, CorruptBundleError) as exc:
            key = b""
            key_error = str(exc)

        for version, entry in versions.items():
            bundle_path = self.track_dir / version / "bundle.joblib"
            expected = str(entry.get("hmac_sha256", "") or "")
            if not bundle_path.is_file():
                status, usable, reason = "missing_file", False, "bundle.joblib missing"
            elif not expected:
                status, usable, reason = (
                    "unsigned_legacy",
                    False,
                    "Missing local HMAC-SHA256 signature; retrain locally or choose a signed model.",
                )
            elif key_error is not None:
                status, usable, reason = "missing_signing_key", False, key_error
            else:
                payload = bundle_path.read_bytes()
                if not hmac.compare_digest(expected, _tag(key, self.track, version, payload)):
                    status, usable, reason = (
                        "invalid_signature",
                        False,
                        "HMAC-SHA256 mismatch (foreign or corrupted artifact); retrain locally.",
                    )
                else:
                    status, usable, reason = "valid", True, "Signed and verified"
            statuses[version] = {
                **dict(entry),
                "usable": usable,
                "status": status,
                "reason": reason,
            }
        return statuses

    def register(
        self,
        bundle: dict[str, Any],
        *,
        promote: bool = False,
        eval_report: dict[str, Any] | None = None,
    ) -> Path:
        require_genuine = self.track == "genuine"
        validate_bundle_schema(bundle, require_genuine=require_genuine)
        source = bundle["dataset_provenance"]["data_source"]
        if self.track == "simulated" and source != "simulated":
            raise ProvenanceError("Simulated registry track accepts only data_source='simulated'.")

        version = str(bundle["model_version"])
        _check_version(version)
        with _writer_lock(self.track_dir):
            idx = self._read_index()
            destination = self.track_dir / version
            if version in idx["versions"] or destination.exists():
                raise FileExistsError(f"Immutable model version {version!r} already exists.")
            stage = Path(tempfile.mkdtemp(dir=self.track_dir, prefix=".pending-"))
            published = False
            try:
                path = stage / "bundle.joblib"
                joblib.dump(bundle, path)
                signature = _tag(_local_key(create=True), self.track, version, path.read_bytes())
                meta = {k: v for k, v in bundle.items() if k != "estimator"}
                (stage / "bundle.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                if eval_report is not None:
                    (stage / "eval_report.json").write_text(
                        json.dumps(eval_report, indent=2), encoding="utf-8"
                    )
                self._add_entry(idx, bundle, signature, promote)
                stage.rename(destination)
                published = True
                self._write_index(idx)
            except Exception:
                if published and version not in self._read_index()["versions"]:
                    shutil.rmtree(destination)
                raise
            finally:
                if stage.exists():
                    shutil.rmtree(stage)
            return destination / "bundle.joblib"

    def _add_entry(self, idx, bundle, signature, promote):
        version = bundle["model_version"]
        calib_req = bundle.get("calibration_requirements", {})
        idx["versions"][version] = {
            "model_version": version,
            "hmac_sha256": signature,
            "vocab_size": len(bundle["supported_vocabulary"]),
            "supported_vocabulary": bundle["supported_vocabulary"],
            "window_duration_ms": bundle["window_duration_ms"],
            "feature_config": bundle["feature_config"],
            "active_channels": bundle["active_channels"],
            "protocol_mode": calib_req.get("protocol_mode", calib_req.get("input_scale_mode", "firmware_0_1")),
            "input_scale_mode": calib_req.get("input_scale_mode", "firmware_0_1"),
            "preprocessing_version": calib_req.get("preprocessing_version", "v1.0"),
            "evaluation_scope": bundle["evaluation_scope"],
            "macro_f1": bundle["validation_metrics"].get("macro_f1"),
            "created_utc": bundle["created_utc"],
        }
        if promote:
            idx["active_version"] = version

    def activate(self, version: str) -> None:
        _check_version(version)
        with _writer_lock(self.track_dir):
            self.load(version)
            idx = self._read_index()
            idx["active_version"] = version
            self._write_index(idx)

    def load(self, version: str | None = None) -> dict[str, Any]:
        idx = self._read_index()
        target = version if version and version != "latest" else idx["active_version"]
        if not target:
            raise FileNotFoundError(f"No active model registered in {self.track_dir}. Train or select a registered version.")
        _check_version(target)
        if target not in idx["versions"]:
            raise KeyError(f"Unknown {self.track} version {target!r}. Select a registered version.")
        try:
            payload = (self.track_dir / target / "bundle.joblib").read_bytes()
            expected = idx["versions"][target].get("hmac_sha256", "")
            if not hmac.compare_digest(expected, _tag(_local_key(), self.track, target, payload)):
                raise ValueError("missing or invalid local signature")
            # Verify and deserialize the same bytes, even if a file is replaced concurrently.
            bundle = joblib.load(io.BytesIO(payload))
            validate_bundle_schema(bundle, require_genuine=self.track == "genuine")
            source = "simulated" if self.track == "simulated" else "genuine_isl_glove"
            if bundle["model_version"] != target or bundle["dataset_provenance"]["data_source"] != source:
                raise ValueError("version or track mismatch")
        except Exception as exc:
            raise CorruptBundleError(f"Cannot load trusted {self.track}/{target}: {exc}. Select a known-good version for rollback or retrain locally.") from exc
        saved_skl = bundle["dependency_versions"].get("scikit-learn")
        if saved_skl and saved_skl != sklearn.__version__:
            warnings.warn(
                f"Bundle {target} was trained with scikit-learn {saved_skl}, "
                f"but runtime has {sklearn.__version__}. Re-run local ml.train if predictions fail.",
                UserWarning,
                stacklevel=2,
            )
        return bundle

def main():
    parser = argparse.ArgumentParser(description="List local model versions or activate a verified rollback.")
    parser.add_argument("--models-root", type=Path, default=REPO_ROOT / "models")
    parser.add_argument("--track", choices=["genuine", "simulated"], required=True)
    parser.add_argument("--activate")
    args = parser.parse_args()
    registry = ModelRegistry(models_root=args.models_root, track=args.track)
    if args.activate:
        registry.activate(args.activate)
    inspected = registry.inspect_versions()
    print(
        json.dumps(
            {
                "active": registry.active_version,
                "versions": [v for v, info in inspected.items() if info["usable"]],
                "unavailable_versions": {
                    v: {"status": info["status"], "reason": info["reason"]}
                    for v, info in inspected.items()
                    if not info["usable"]
                },
            }
        )
    )


if __name__ == "__main__":
    main()
