"""Stage 7 tests for ml/predict.py: smoothing, IDLE/OTHER rejection, re-arming, reconnects, model switch, and latency."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import pytest

from ml.protocol import ALL_CHANNELS, ChannelMismatchError, SensorPacket
from ml.predict import SignBridgePredictor, compute_gesture_to_speech_latency_ms
from ml.registry import ModelRegistry, build_model_bundle


class ScriptedClassifier:
    """Deterministic probability stub for testing streaming state-machine edge cases."""

    def __init__(self, classes: list[str], script: list[dict[str, float]] | None = None) -> None:
        self.classes_ = np.array(classes, dtype=str)
        self._script = list(script or [])
        self._cursor = 0

    def set_next(self, dist: dict[str, float], repeat: int = 1) -> None:
        for _ in range(repeat):
            self._script.append(dist)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros((len(X), len(self.classes_)), dtype=np.float64)
        for r in range(len(X)):
            dist = self._script[min(self._cursor, len(self._script) - 1)]
            if self._cursor < len(self._script) - 1:
                self._cursor += 1
            for i, c in enumerate(self.classes_):
                out[r, i] = dist.get(str(c), 0.0)
        return out


def _make_predictor(
    tmp_path: Path,
    script: list[dict[str, float]],
    *,
    active_channels: tuple[str, ...] = ALL_CHANNELS,
    protocol_mode: str = "firmware_0_1",
) -> SignBridgePredictor:
    classes = ["HELLO", "IDLE", "OTHER", "WATER"]
    stub = ScriptedClassifier(classes, script)
    bundle = build_model_bundle(
        estimator=stub,
        calibration_requirements={"protocol_mode": protocol_mode, "input_scale_mode": "raw_adc" if protocol_mode == "firmware_v1_raw" else protocol_mode},
        model_version="sim_test_v1",
        supported_vocabulary=classes,
        text_map={"HELLO": "Hello", "WATER": "Water", "IDLE": "", "OTHER": ""},
        dataset_provenance={"data_source": "simulated", "consent_recorded": True},
        active_channels=active_channels,
        feature_config="baseline_66",
        window_duration_ms=1000,
        thresholds={"tau_conf": 0.65, "tau_margin": 0.20, "stability_k": 3, "cooldown_ms": 1000},
    )
    return SignBridgePredictor(
        bundle=bundle,
        hop_ms=200,
        event_state_path=tmp_path / "ev_state.json",
    )


def _feed_ms(pred: SignBridgePredictor, start_ms: int, duration_ms: int, step_ms: int = 20) -> list[Any]:
    vals = (0.2, 0.3, 0.4, 0.5, 0.6, 0.0, 0.0, 9.81, 0.1, 0.0, 0.0)
    emitted = []
    for ts in range(start_ms, start_ms + duration_ms, step_ms):
        ev = pred.push_packet(SensorPacket(ts, vals, 110))
        if ev is not None:
            emitted.append(ev)
    return emitted


def test_confidence_margin_idle_other_and_duplicate_rearm_rules(tmp_path: Path) -> None:
    script = (
        # 4 hops of low-margin / ambiguous HELLO (0.66 vs 0.50 -> margin 0.16 < 0.20) -> MUST NOT EMIT
        [{"HELLO": 0.52, "WATER": 0.40, "IDLE": 0.04, "OTHER": 0.04}] * 4
        # 3 hops of OTHER @ 0.92 -> MUST NOT EMIT
        + [{"OTHER": 0.92, "IDLE": 0.04, "HELLO": 0.02, "WATER": 0.02}] * 3
        # 8 hops of confident HELLO @ 0.90 (held continuously!) -> MUST EMIT EXACTLY ONCE!
        + [{"HELLO": 0.90, "IDLE": 0.04, "OTHER": 0.03, "WATER": 0.03}] * 8
        # 2 hops of genuine IDLE -> re-arms HELLO!
        + [{"IDLE": 0.90, "OTHER": 0.05, "HELLO": 0.03, "WATER": 0.02}] * 2
        # 3 hops of confident HELLO again -> MUST EMIT SECOND TIME!
        + [{"HELLO": 0.91, "IDLE": 0.03, "OTHER": 0.03, "WATER": 0.03}] * 3
        # Direct transition into 3 hops of confident WATER -> MUST EMIT WATER!
        + [{"WATER": 0.89, "IDLE": 0.04, "OTHER": 0.04, "HELLO": 0.03}] * 4
    )
    pred = _make_predictor(tmp_path, script)
    # Feed 1000ms warmup + 24 hops * 200ms = 5800ms total
    events = _feed_ms(pred, start_ms=1000, duration_ms=6000)

    assert [e.gesture for e in events] == ["HELLO", "HELLO", "WATER"]
    assert events[0].event_id < events[1].event_id < events[2].event_id
    assert events[2].text == "Water"

    # Verify all latency fields are populated and distinct
    lat = events[0].latency_ms
    assert "feature_ms" in lat and "model_ms" in lat and "recognition_lag_ms" in lat
    assert lat["recognition_lag_ms"] >= 400.0
    total_speech_lat = compute_gesture_to_speech_latency_ms(
        events[0].to_dict(), speech_started_unix_ms=events[0].event_id + 65
    )
    assert total_speech_lat >= 465.0


def test_disconnect_recovery_channel_mismatch_and_live_model_switching(tmp_path: Path) -> None:
    script = [{"HELLO": 0.92, "IDLE": 0.03, "OTHER": 0.03, "WATER": 0.02}] * 20
    pred = _make_predictor(tmp_path, script)

    # Feed 1220 ms (2 hops into streak, NOT yet 3!), then inject a 600 ms forward USB disconnect gap
    ev_before = _feed_ms(pred, start_ms=1000, duration_ms=1220)
    assert ev_before == []
    ev_after_gap = _feed_ms(pred, start_ms=2800, duration_ms=900)
    # Window buffer flushed on gap -> cannot emit until full 1000ms + 2 more hops after reconnect
    assert ev_after_gap == []
    ev_recovered = _feed_ms(pred, start_ms=3700, duration_ms=700)
    assert len(ev_recovered) == 1 and ev_recovered[0].gesture == "HELLO"

    # Channel mismatch guard: 11-channel model MUST reject 10-channel sensor configuration
    ten_ch = tuple(c for c in ALL_CHANNELS if c != "flex_little")
    with pytest.raises(ChannelMismatchError):
        SignBridgePredictor(bundle=pred.bundle, available_input_channels=ten_ch)

    # Model registry live version switch (v1 -> v2 -> rollback v1)
    reg = ModelRegistry(models_root=tmp_path / "models", track="simulated")
    b1 = build_model_bundle(
        estimator=ScriptedClassifier(["SIM_A", "IDLE"], [{"SIM_A": 0.9, "IDLE": 0.1}]),
        model_version="sim_v1",
        supported_vocabulary=["SIM_A", "IDLE"],
        text_map={"SIM_A": "Sim A", "IDLE": ""},
        dataset_provenance={"data_source": "simulated", "consent_recorded": True},
        window_duration_ms=1000,
    )
    b2 = build_model_bundle(
        estimator=ScriptedClassifier(["SIM_A", "SIM_B", "IDLE"], [{"SIM_B": 0.9, "SIM_A": 0.05, "IDLE": 0.05}]),
        model_version="sim_v2",
        supported_vocabulary=["SIM_A", "SIM_B", "IDLE"],
        text_map={"SIM_A": "Sim A", "SIM_B": "Sim B", "IDLE": ""},
        dataset_provenance={"data_source": "simulated", "consent_recorded": True},
        window_duration_ms=500,
    )
    reg.register(b1, promote=True)
    reg.register(b2, promote=False)

    live_pred = SignBridgePredictor.from_registry(reg)
    assert live_pred.model_version == "sim_v1" and live_pred.window_duration_ms == 1000
    live_pred.switch_from_registry(reg, "sim_v2")
    assert live_pred.model_version == "sim_v2" and live_pred.window_duration_ms == 500
