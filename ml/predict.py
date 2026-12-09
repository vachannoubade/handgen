"""Real-time streaming ISL gesture inference engine with smoothing, IDLE/OTHER rejection, and latency telemetry."""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Iterable, Sequence

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from ml.features import extract_features, feature_names
from ml.firmware_adapter import (
    FirmwareConfig,
    ProtocolMode,
    VALID_PROTOCOL_MODES,
    parse_firmware_line,
    protocol_mode_to_scale,
)
from ml.preprocess import CalibrationError, CalibrationProfile, RollingSensorBuffer
from ml.protocol import (
    ALL_CHANNELS,
    BACKGROUND_LABELS,
    BAUD_RATE,
    ChannelMismatchError,
    DEFAULT_EVENT_STATE_PATH,
    MonotonicEventIdGenerator,
    PredictionEvent,
    REPO_ROOT,
    SensorPacket,
)
from ml.registry import ModelRegistry, validate_bundle_schema
from ml.serial_io import iter_serial_lines
from ml.simulator import VirtualGloveSimulator, replay_jsonl_lines


def compute_gesture_to_speech_latency_ms(
    event_payload: dict[str, Any], *, speech_started_unix_ms: int
) -> float:
    """Compute full gesture-to-speech latency once Member 4 reports TTS playback timestamp."""
    emitted_ms = int(event_payload["event_id"])
    downstream_ms = max(0.0, float(speech_started_unix_ms - emitted_ms))
    recog_lag = float(event_payload.get("latency_ms", {}).get("recognition_lag_ms", 0.0))
    return round(recog_lag + downstream_ms, 2)


def predict_window_proba(estimator, features: np.ndarray) -> np.ndarray:
    """Score one window with the exported forest's exact single-output leaf probabilities."""
    row = features.reshape(1, -1)
    if type(estimator) is not RandomForestClassifier or getattr(estimator, "n_outputs_", None) != 1:
        return estimator.predict_proba(row)[0]
    # sklearn checks the batch and schedules a job for each fitted tree. A
    # single dense window needs one shape/dtype check and the same ordered mean,
    # falling back safely to the public predict_proba API on any mismatch.
    row32 = np.ascontiguousarray(row, dtype=np.float32)
    if row32.shape[1] != getattr(estimator, "n_features_in_", -1) or not np.isfinite(row32).all():
        return estimator.predict_proba(row)[0]
    try:
        scores = np.zeros(estimator.n_classes_, dtype=np.float64)
        for tree in estimator.estimators_:
            scores += tree.tree_.predict(row32)[0, :estimator.n_classes_]
        probs = scores / len(estimator.estimators_)
        if not np.isclose(float(probs.sum()), 1.0, atol=1e-5):
            return estimator.predict_proba(row)[0]
        return probs
    except (AttributeError, TypeError, ValueError, IndexError):
        return estimator.predict_proba(row)[0]


class SignBridgePredictor:
    """Configurable streaming inference state machine for Member 03 -> Member 04 integration."""

    def __init__(
        self,
        *,
        bundle: dict[str, Any],
        calibration: CalibrationProfile | None = None,
        available_input_channels: Sequence[str] = ALL_CHANNELS,
        hop_ms: int = 200,
        rearm_idle_hops: int = 2,
        min_switch_ms: int = 400,
        language: str = "en-IN",
        event_state_path: Path | None = DEFAULT_EVENT_STATE_PATH,
        on_debug: Callable[[dict[str, Any]], None] | None = None,
        protocol_mode: ProtocolMode | None = None,
    ) -> None:
        self._available_channels = tuple(available_input_channels)
        self.calibration = calibration
        self.hop_ms = int(hop_ms)
        self.rearm_idle_hops = int(rearm_idle_hops)
        self.min_switch_ms = int(min_switch_ms)
        self.language = language
        self.on_debug = on_debug
        self._requested_protocol: ProtocolMode | None = protocol_mode
        self._id_gen = MonotonicEventIdGenerator(state_path=event_state_path)
        self.last_debug: dict[str, Any] | None = None

        self._configure_from_bundle(bundle)

    def _configure_from_bundle(self, bundle: dict[str, Any]) -> None:
        validate_bundle_schema(bundle)
        req_channels = tuple(bundle["active_channels"])
        missing = [ch for ch in req_channels if ch not in self._available_channels]
        if missing:
            raise ChannelMismatchError(
                f"Model {bundle['model_version']!r} requires active channels {list(req_channels)}, "
                f"but available hardware channels {list(self._available_channels)} lack {missing}."
            )
        calib_req = bundle["calibration_requirements"]
        req_scale = calib_req.get("input_scale_mode", "firmware_0_1")
        req_prep = calib_req.get("preprocessing_version", "v1.0")
        if req_prep != "v1.0":
            raise CalibrationError(f"Unsupported bundle preprocessing_version={req_prep!r}.")
        if bundle["dataset_provenance"]["data_source"] == "genuine_isl_glove":
            if self.calibration is None or self.calibration.data_source != "genuine_isl_glove":
                raise CalibrationError("Genuine inference requires a genuine wearer calibration. Run Guided Calibration and supply --calibration.")
        if self.calibration is not None:
            self.calibration.verify_compatible(
                input_scale_mode=req_scale,
                data_source=bundle["dataset_provenance"]["data_source"],
                preprocessing_version=req_prep,
            )

        bundle_proto = str(calib_req.get("protocol_mode") or req_scale)
        resolved_proto = self._requested_protocol or bundle_proto
        if resolved_proto not in VALID_PROTOCOL_MODES:
            raise ValueError(f"Unsupported protocol_mode={resolved_proto!r}.")
        if calib_req.get("protocol_mode") and resolved_proto != bundle_proto:
            raise CalibrationError(f"Protocol {resolved_proto!r} incompatible with model protocol {bundle_proto!r}.")
        if self.calibration and (self.calibration.protocol_mode or self.calibration.input_scale_mode) != resolved_proto:
            raise CalibrationError("Calibration protocol differs from the selected protocol.")
        if protocol_mode_to_scale(resolved_proto) != req_scale:
            raise CalibrationError(
                f"Protocol {resolved_proto!r} uses {protocol_mode_to_scale(resolved_proto)!r}, "
                f"which is incompatible with model {bundle['model_version']!r} ({req_scale!r})."
            )

        self.bundle = bundle
        self.estimator = bundle["estimator"]
        self.model_version: str = str(bundle["model_version"])
        self.data_source: str = str(bundle["dataset_provenance"]["data_source"])
        self.active_channels: tuple[str, ...] = req_channels
        self.feature_config = bundle["feature_config"]
        self.window_duration_ms: int = int(bundle["window_duration_ms"])
        self.text_map: dict[str, str] = dict(bundle.get("text_map", {}))
        self.protocol_mode: ProtocolMode = resolved_proto  # type: ignore[assignment]
        self.firmware_config = FirmwareConfig(protocol_mode=self.protocol_mode)
        self._explicit_protocol: bool = (
            self._requested_protocol is not None or calib_req.get("protocol_mode") is not None
        )

        # Verify expected feature dimensionality matches active_channels + feature_config
        expected_n_features = len(feature_names(self.feature_config, active_channels=self.active_channels))
        est_n_in = getattr(self.estimator, "n_features_in_", None)
        if est_n_in is not None and int(est_n_in) != expected_n_features:
            raise ValueError(
                f"Model {self.model_version!r} expects {est_n_in} features, "
                f"but config produces {expected_n_features}."
            )

        thresh = bundle["thresholds"]
        self.tau_conf: float = float(thresh.get("tau_conf", 0.62))
        self.tau_margin: float = float(thresh.get("tau_margin", 0.18))
        self.stability_k: int = int(thresh.get("stability_k", 3))
        self.cooldown_ms: int = int(thresh.get("cooldown_ms", 1200))

        self.buffer = RollingSensorBuffer(
            window_duration_ms=self.window_duration_ms,
            calibration=self.calibration,
        )
        self.reset_state()

    def set_protocol_mode(self, protocol_mode: ProtocolMode) -> None:
        if protocol_mode not in VALID_PROTOCOL_MODES:
            raise ValueError(f"Unsupported protocol_mode={protocol_mode!r}.")
        req_scale = self.bundle["calibration_requirements"].get("input_scale_mode", "firmware_0_1")
        required = self.bundle["calibration_requirements"].get("protocol_mode")
        if required and required != protocol_mode:
            raise CalibrationError(f"Model requires protocol {required!r}.")
        if self.calibration and (self.calibration.protocol_mode or self.calibration.input_scale_mode) != protocol_mode:
            raise CalibrationError("Calibration protocol differs from the selected protocol.")
        if protocol_mode_to_scale(protocol_mode) != req_scale:
            raise CalibrationError(
                f"Protocol {protocol_mode!r} is incompatible with model {self.model_version!r} ({req_scale!r})."
            )
        self._requested_protocol = protocol_mode
        self.protocol_mode = protocol_mode
        self.firmware_config = FirmwareConfig(protocol_mode=protocol_mode)
        self._explicit_protocol = True

    def reset_state(self) -> None:
        self.buffer.clear()
        self._rewind_candidate: tuple[int, int | None] | None = None
        self._reset_gates()

    def _reset_gates(self) -> None:
        self.last_debug = None
        self._last_hop_ts: int | None = None
        self._streak_label: str | None = None
        self._streak_count: int = 0
        self._streak_start_ts: int = 0
        self._latched_gesture: str | None = None
        self._last_emit_label: str | None = None
        self._last_emit_ts: int = -1_000_000
        self._idle_hops: int = 0

    @classmethod
    def from_registry(
        cls,
        registry: ModelRegistry,
        version: str | None = None,
        **kwargs: Any,
    ) -> SignBridgePredictor:
        return cls(bundle=registry.load(version), **kwargs)

    def switch_from_registry(self, registry: ModelRegistry, version: str) -> None:
        """Hot-switch between validated model versions (e.g. v3 -> v2 rollback) without restart."""
        self._configure_from_bundle(registry.load(version))

    def push_line(
        self, raw_line: str, *, already_calibrated: bool = False
    ) -> PredictionEvent | None:
        parsed = parse_firmware_line(
            raw_line,
            config=self.firmware_config if self._explicit_protocol else None,
            protocol_mode=self.protocol_mode if self._explicit_protocol else None,
        )
        if parsed.kind == "status":
            self.reset_state()
        if parsed.kind != "sensor" or parsed.packet is None:
            return None
        return self.push_packet(parsed.packet, already_calibrated=already_calibrated)

    def push_packet(
        self, packet: SensorPacket, *, already_calibrated: bool = False
    ) -> PredictionEvent | None:
        if self.data_source == "genuine_isl_glove" and already_calibrated:
            raise CalibrationError("Feed raw readings with the active wearer calibration.")
        if self._explicit_protocol and packet.protocol_mode != self.protocol_mode:
            raise CalibrationError("Packet protocol differs from the model protocol.")
        if packet.simulated and self.data_source != "simulated":
            raise CalibrationError("Simulated packet in a genuine stream.")
        seq = getattr(packet, "sequence", None)
        prev_seq = self.buffer.latest_sequence
        if seq is not None and prev_seq is not None and seq == prev_seq:
            self.buffer.stats["duplicate_sequence"] += 1
            return None

        # A single delayed packet must not re-arm speech. Confirm a new clock
        # with a second advancing sample before accepting a backwards epoch.
        ts = packet.timestamp_ms
        previous = self.buffer.latest_timestamp_ms
        ts_rewound = previous is not None and ts < previous and not RollingSensorBuffer.is_uint32_wrap(previous, ts, margin=10_000)
        seq_wrap = (
            seq is not None
            and prev_seq is not None
            and RollingSensorBuffer.is_uint32_wrap(prev_seq, seq, margin=1000)
        )
        seq_rewound = (
            seq is not None
            and prev_seq is not None
            and seq < prev_seq
            and not seq_wrap
        )
        if ts_rewound or seq_rewound:
            ts_small = (not ts_rewound) or (previous - ts <= self.buffer.max_gap_ms)
            seq_small = (not seq_rewound) or (prev_seq - seq <= 50)
            boot_origin = seq == 0 and ts <= 20 and ts_rewound and seq_rewound
            if ts_small and seq_small and self._rewind_candidate is None and not boot_origin:
                if ts_rewound:
                    self.buffer.stats["backwards_timestamp"] += 1
                if seq_rewound:
                    self.buffer.stats["out_of_order_sequence"] += 1
                return None
            cand = self._rewind_candidate
            self._rewind_candidate = (ts, seq)
            ts_adv = cand is not None and 0 < ts - cand[0] <= self.buffer.max_gap_ms
            seq_adv = (
                cand is not None
                and (seq is None or cand[1] is None or 0 < seq - cand[1] <= 50)
            )
            if not (ts_adv and seq_adv):
                self.buffer.stats["unconfirmed_rewind"] += 1
                if ts_rewound:
                    self.buffer.stats["backwards_timestamp"] += 1
                if seq_rewound:
                    self.buffer.stats["out_of_order_sequence"] += 1
                return None
            self.reset_state()
            if ts_rewound:
                if previous is not None and RollingSensorBuffer.is_uint32_wrap(previous, ts, margin=10_000):
                    self.buffer.stats["timestamp_wraparound"] += 1
                self.buffer.stats["timestamp_reset"] += 1
            if seq_rewound:
                self.buffer.stats["sequence_reset"] += 1
        self._rewind_candidate = None
        status = self.buffer.push(packet, already_calibrated=already_calibrated)
        if status in ("gap_reset", "timestamp_reset", "sequence_reset"):
            self._reset_gates()
            return None
        if status != "ok":
            return None

        if self._last_hop_ts is not None and (packet.timestamp_ms - self._last_hop_ts) < self.hop_ms:
            return None

        window = self.buffer.extract_latest_window()
        if window is None:
            return None
        self._last_hop_ts = packet.timestamp_ms

        t0 = time.perf_counter()
        feats = extract_features(
            window,
            feature_config=self.feature_config,
            active_channels=self.active_channels,
        )
        t1 = time.perf_counter()
        proba = predict_window_proba(self.estimator, feats)
        t2 = time.perf_counter()

        feature_ms = (t1 - t0) * 1000.0
        model_ms = (t2 - t1) * 1000.0

        classes = list(self.estimator.classes_)
        order = np.argsort(proba)[::-1]
        top1_idx = int(order[0])
        top2_idx = int(order[1]) if len(order) >= 2 else top1_idx
        top1_label = str(classes[top1_idx])
        top2_label = str(classes[top2_idx])
        top1_prob = float(proba[top1_idx])
        top2_prob = float(proba[top2_idx]) if len(order) >= 2 else 0.0
        margin = top1_prob - top2_prob

        # Track genuine IDLE hops to re-arm repeated speech of the latched gesture
        if top1_label == "IDLE" and top1_prob >= 0.45:
            self._idle_hops += 1
            if self._idle_hops >= self.rearm_idle_hops:
                self._latched_gesture = None
        else:
            self._idle_hops = 0

        # Apply 3-layer rejection gate: non-background + confidence + top-2 margin
        passes_prob_gate = (
            top1_label not in BACKGROUND_LABELS
            and top1_prob >= self.tau_conf
            and margin >= self.tau_margin
        )

        gate_reason = "candidate"
        if not passes_prob_gate:
            self._streak_label = None
            self._streak_count = 0
            gate_reason = "background" if top1_label in BACKGROUND_LABELS else "below_threshold"
        else:
            if self._streak_label == top1_label:
                self._streak_count += 1
            else:
                self._streak_label = top1_label
                self._streak_count = 1
                self._streak_start_ts = packet.timestamp_ms

        emitted_event: PredictionEvent | None = None
        if passes_prob_gate and self._streak_count >= self.stability_k:
            same_as_latched = self._latched_gesture == top1_label
            elapsed_since_emit = packet.timestamp_ms - self._last_emit_ts
            min_wait = self.cooldown_ms if top1_label == self._last_emit_label else self.min_switch_ms

            if same_as_latched:
                gate_reason = "suppressed_duplicate_hold"
            elif elapsed_since_emit < min_wait:
                gate_reason = "cooldown"
            else:
                recog_lag_ms = float(packet.timestamp_ms - self._streak_start_ts) + feature_ms + model_ms
                text = self.text_map.get(top1_label, top1_label)
                emitted_event = PredictionEvent(
                    session_id=self._id_gen.session_id,
                    event_id=self._id_gen.next_id(),
                    gesture=top1_label,
                    confidence=top1_prob,
                    text=text,
                    language=self.language,
                    timestamp_ms=packet.timestamp_ms,
                    data_source=self.data_source,
                    model_version=self.model_version,
                    latency_ms={
                        "feature_ms": round(feature_ms, 3),
                        "model_ms": round(model_ms, 3),
                        "recognition_lag_ms": round(recog_lag_ms, 2),
                    },
                )
                self._latched_gesture = top1_label
                self._last_emit_label = top1_label
                self._last_emit_ts = packet.timestamp_ms
                self._idle_hops = 0
                gate_reason = "emitted"

        debug = {
            "timestamp_ms": packet.timestamp_ms,
            "top1_label": top1_label,
            "top1_prob": round(top1_prob, 4),
            "top2_label": top2_label,
            "top2_prob": round(top2_prob, 4),
            "margin": round(margin, 4),
            "streak_count": self._streak_count,
            "latched_gesture": self._latched_gesture,
            "gate_reason": gate_reason,
            "feature_ms": round(feature_ms, 3),
            "model_ms": round(model_ms, 3),
        }
        self.last_debug = debug
        if self.on_debug is not None:
            self.on_debug(debug)
        return emitted_event


def run_stream_inference(
    lines: Iterable[str],
    predictor: SignBridgePredictor,
    *,
    already_calibrated: bool = False,
    on_event: Callable[[PredictionEvent], None] | None = None,
    retain_history: bool = True,
) -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    n_events = 0
    compute_latencies: deque[float] = deque(maxlen=None if retain_history else 1024)
    total_lines = 0
    valid_packets = 0
    dropped_lines = 0
    status_messages = 0

    def _capture_debug(dbg: dict[str, Any]) -> None:
        if prev_cb is not None:
            prev_cb(dbg)
        compute_latencies.append(float(dbg["feature_ms"]) + float(dbg["model_ms"]))

    prev_cb = predictor.on_debug
    predictor.on_debug = _capture_debug
    try:
        cfg = predictor.firmware_config if predictor._explicit_protocol else None
        proto = predictor.protocol_mode if predictor._explicit_protocol else None
        for line in lines:
            total_lines += 1
            parsed = parse_firmware_line(line, config=cfg, protocol_mode=proto)
            if parsed.kind == "ignore":
                continue
            if parsed.kind == "status":
                status_messages += 1
                predictor.reset_state()
                continue
            if parsed.kind != "sensor" or parsed.packet is None:
                dropped_lines += 1
                continue
            valid_packets += 1
            ev = predictor.push_packet(parsed.packet, already_calibrated=already_calibrated)
            if ev is not None:
                n_events += 1
                if retain_history:
                    events.append(ev.to_dict())
                if on_event is not None:
                    on_event(ev)
    finally:
        predictor.on_debug = prev_cb

    p95 = float(np.percentile(compute_latencies, 95)) if compute_latencies else 0.0
    p50 = float(np.percentile(compute_latencies, 50)) if compute_latencies else 0.0
    return {
        "data_source": predictor.data_source,
        "model_version": predictor.model_version,
        "events": events,
        "stats": {
            "total_lines": total_lines,
            "valid_packets": valid_packets,
            "dropped_lines": dropped_lines,
            "status_messages": status_messages,
            "n_events": n_events,
            "p50_compute_ms": round(p50, 3),
            "p95_compute_ms": round(p95, 3),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SignBridge Real-Time Gesture Inference Engine")
    parser.add_argument("--track", choices=["genuine", "simulated"], default="simulated")
    parser.add_argument("--models-root", type=Path, default=REPO_ROOT / "models")
    parser.add_argument("--model-version", default="latest")
    parser.add_argument("--participant")
    parser.add_argument("--session")
    parser.add_argument("--glove")
    parser.add_argument("--adc-attenuation", default="unverified")
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--protocol", choices=list(VALID_PROTOCOL_MODES), default=None)
    parser.add_argument("--source", choices=["sim", "serial", "file"], default="sim")
    parser.add_argument("--port", default="COM5")
    parser.add_argument("--baud", type=int, default=BAUD_RATE)
    parser.add_argument("--file", type=Path, default=None)
    parser.add_argument("--duration-s", type=float, default=None)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args(argv)

    if (args.track == "genuine" and args.source == "sim") or (args.source == "serial" and args.track != "genuine"):
        parser.error("Use --track genuine for physical serial input and --track simulated for simulator input.")
    if args.track == "genuine" and args.calibration is None:
        parser.error("Supply --calibration from Guided Calibration for this wearer and session.")
    reg = ModelRegistry(models_root=args.models_root, track=args.track)  # type: ignore[arg-type]
    cal = CalibrationProfile.load(args.calibration) if args.calibration else None
    if args.track == "genuine" and cal is not None and (
            args.participant, args.session, args.glove, args.adc_attenuation) != (
            cal.participant_id, cal.session_id, cal.glove_id, cal.adc_attenuation):
        parser.error("Supply matching --participant, --session, --glove and ADC attenuation for this calibration.")
    pred = SignBridgePredictor.from_registry(
        reg,
        version=args.model_version,
        calibration=cal,
        protocol_mode=args.protocol,
    )

    if args.source == "sim" and cal is None and pred.protocol_mode in ("firmware_v1_raw", "raw_adc"):
        # Simulated raw-ADC stream needs matching synthetic calibration so raw ADC maps to [0..1]
        sim_cal = VirtualGloveSimulator(seed=42, protocol_mode=pred.protocol_mode)
        pred = SignBridgePredictor.from_registry(
            reg,
            version=args.model_version,
            calibration=CalibrationProfile(
                input_scale_mode="raw_adc",
                flex_open=(sim_cal.ADC_OPEN_BASE,) * 5,
                flex_fist=(sim_cal.ADC_OPEN_BASE + sim_cal.ADC_SPAN,) * 5,
                gyro_bias=(0.0, 0.0, 0.0),
                accel_rest_norm=9.81,
                participant_id="P_SIM01",
                session_id="sim_S1",
                created_utc="2026-12-05T00:00:00+00:00",
                data_source="simulated",
                protocol_mode=pred.protocol_mode,
            ),
            protocol_mode=pred.protocol_mode,
        )

    sys.stderr.write(
        f"[SignBridgePredictor] model={pred.model_version} | data_source={pred.data_source} "
        f"| protocol={pred.protocol_mode} | window={pred.window_duration_ms}ms "
        f"| vocab={len(pred.bundle['supported_vocabulary'])}\n"
    )

    def serial_status(msg: str) -> None:
        pred.reset_state()
        sys.stderr.write(f"[serial] {msg}\n")

    if args.source == "serial":
        lines: Iterable[str] = iter_serial_lines(
            args.port,
            baud=args.baud,
            duration_s=args.duration_s,
            reconnect=True,
            on_status=serial_status,
        )
        already_cal = cal is None
    elif args.source == "file":
        if args.file is None:
            raise SystemExit("--file is required when --source file")
        lines = replay_jsonl_lines(args.file)
        already_cal = cal is None
    else:
        if args.duration_s is not None and args.duration_s <= 0:
            parser.error("--duration-s must be positive")
        sim = VirtualGloveSimulator(seed=42, protocol_mode=pred.protocol_mode)
        fg = [g for g in pred.bundle["supported_vocabulary"] if g not in BACKGROUND_LABELS]
        target = fg[0] if fg and fg[0].startswith("SIM_") else "SIM_WORD_01"
        def live_simulation():
            remaining = None if args.duration_s is None else int(args.duration_s * 1000)
            label = target
            while remaining is None or remaining > 0:
                duration = 3000 if remaining is None else min(3000, remaining)
                yield from sim.stream_trial(label, duration_ms=duration, realtime=True)
                label = "IDLE" if label == target else target
                if remaining is not None:
                    remaining -= duration
        lines = live_simulation()
        already_cal = cal is None and pred.protocol_mode == "firmware_0_1"

    def _emit_stdout(ev: PredictionEvent) -> None:
        sys.stdout.write(ev.to_json() + "\n")
        sys.stdout.flush()

    if args.debug:
        pred.on_debug = lambda dbg: sys.stderr.write(json.dumps(dbg) + "\n")

    run_stream_inference(lines, pred, already_calibrated=already_cal, on_event=_emit_stdout, retain_history=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
