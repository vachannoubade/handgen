"""Reproducible 600-second, 50 Hz wall-clock check using actual raw-first simulated ESP32 packets."""
import argparse
from pathlib import Path
import json
import tempfile
import time

import numpy as np
import psutil

from ml.firmware_adapter import format_firmware_status_jsonl, parse_firmware_line
from ml.predict import SignBridgePredictor
from ml.preprocess import CalibrationProfile
from ml.protocol import format_sensor_jsonl
from ml.registry import ModelRegistry
from ml.simulator import VirtualGloveSimulator, generate_simulated_sessions
from ml.train import run_training_workflow


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=["firmware_v1_raw", "firmware_0_1", "raw_adc"], default="firmware_v1_raw")
    parser.add_argument("--duration-s", type=float, default=600.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    proto = args.protocol
    total_packets = max(300, int(round(args.duration_s * 50.0)))

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        words = [f"SIM_WORD_{n:02}" for n in range(1, 4)]
        generate_simulated_sessions(root / "simulated", words=words, seed=101, protocol_mode=proto)
        run_training_workflow(data_dir=root / "simulated", models_root=root / "models")
        sim = VirtualGloveSimulator(seed=202, protocol_mode=proto)
        cal = None
        if proto in ("firmware_v1_raw", "raw_adc"):
            cal = CalibrationProfile(
                input_scale_mode="raw_adc",
                flex_open=(sim.ADC_OPEN_BASE,) * 5,
                flex_fist=(sim.ADC_OPEN_BASE + sim.ADC_SPAN,) * 5,
                gyro_bias=(0.0, 0.0, 0.0),
                accel_rest_norm=9.80665,
                participant_id="P_SIM01",
                session_id="sim_S1",
                created_utc="2026-12-05T00:00:00+00:00",
                data_source="simulated",
                protocol_mode=proto,
            )
        costs = []
        pred = SignBridgePredictor.from_registry(
            ModelRegistry(models_root=root / "models", track="simulated"),
            calibration=cal,
            protocol_mode=proto,
            event_state_path=root / "events.json",
            on_debug=lambda d: costs.append((d["feature_ms"], d["model_ms"])),
        )
        # Precompute bounded, alternating three-second clips. Schedule every packet
        # independently against the monotonic wall clock, including processing time.
        clips = [sim.synthesize_trial_arrays(label, duration_ms=3000)[1]
                 for label in (words[0], "IDLE", words[1], "IDLE")]
        proc = psutil.Process()
        rss = [proc.memory_info().rss]
        cpu_start = proc.cpu_times()
        max_buffer = 0
        events = []
        late = 0
        corrupt = 0
        status_injected = 0
        duplicates_injected = 0
        epoch = -240000
        seq_base = 0
        counts = {"sensor": 0, "status": 0, "error": 0}

        def receive(line):
            frame = parse_firmware_line(line, config=pred.firmware_config)
            counts[frame.kind] += 1
            if frame.kind == "status":
                pred.reset_state()
            if frame.packet is not None:
                return pred.push_packet(frame.packet)
            return None

        start = time.perf_counter()
        if proto == "firmware_v1_raw":
            assert receive(format_firmware_status_jsonl("SignBridge firmware started")) is None
            status_injected += 1
        for i in range(total_packets):
            deadline = start + i / 50
            time.sleep(max(0, deadline - time.perf_counter()))
            late += time.perf_counter() - deadline > 0.020
            if i == 6000:
                epoch = i * 20
                seq_base = i
            if i == 12000:
                epoch = i * 20 - 1800
                seq_base = i - 90
            if i == 18000:
                pred.reset_state()  # USB connected on a continuing device clock
            ts = (i * 20 - epoch) & 0xFFFFFFFF
            seq = (i - seq_base) & 0xFFFFFFFF
            if 9100 <= i < 9104:
                ts = max(0, ts - 160)  # bounded burst of late frames during a held gesture
                seq = max(0, seq - 8)
            row = clips[(i // 150) % 4][i % 150]
            if i % 499 == 498:
                line = "{bad uart"
                corrupt += 1
            elif proto == "firmware_v1_raw":
                line = sim.format_packet_line(ts, row, protocol_mode="firmware_v1_raw", sequence=seq)
            elif proto == "raw_adc":
                line = sim.format_packet_line(ts, row, protocol_mode="raw_adc")
            else:
                line = format_sensor_jsonl(ts, row)
            ev = receive(line)
            if ev:
                events.append((i, ev.gesture, ev.event_id))
            if proto == "firmware_v1_raw" and i % 1000 == 500 and i % 499 != 498:
                assert receive(line) is None
                duplicates_injected += 1
            max_buffer = max(max_buffer, len(pred.buffer))
            if i % 3000 == 0:
                rss.append(proc.memory_info().rss)
        time.sleep(max(0, start + args.duration_s - time.perf_counter()))
        elapsed = time.perf_counter() - start
        cpu_end = proc.cpu_times()
        cpu_pct = 100.0 * ((cpu_end.user - cpu_start.user) + (cpu_end.system - cpu_start.system)) / max(elapsed, 1e-6)
        rss.append(proc.memory_info().rss)
        assert len({i // 150 for i, _, _ in events}) == len(events)
        assert all(label == words[(i // 150 % 4) // 2] and i // 150 % 2 == 0 for i, label, _ in events)
        assert all(b[2] > a[2] for a, b in zip(events, events[1:]))
        expected_holds = total_packets // 300
        recovery = [
            round((next(i for i, _, _ in events if i >= fault) - fault) / 50, 3)
            for fault in (6000, 12000, 18000)
            if fault < total_packets
        ]
        feat_ms = [c[0] for c in costs]
        model_ms = [c[1] for c in costs]
        total_ms = [c[0] + c[1] for c in costs]
        parsed = counts["sensor"]
        assert sum(counts.values()) == total_packets + status_injected + duplicates_injected
        assert counts["error"] == corrupt and counts["status"] == status_injected
        stats = pred.buffer.stats
        # This injected schedule has no forward time gaps exceeding max_gap_ms.
        accepted = stats["ok"] + stats["gap_reset"]
        duplicates = stats["duplicate_sequence"]
        rejected_order = parsed - accepted - duplicates
        assert rejected_order == stats["backwards_timestamp"]
        payload = dict(
            protocol_mode=proto,
            elapsed_s=elapsed,
            scheduled_frames=total_packets,
            received_frames=sum(counts.values()),
            control_frames=counts["status"],
            parsed_sensor_frames=parsed,
            malformed_frames=counts["error"],
            duplicate_frames=duplicates,
            rejected_rewind_frames=rejected_order,
            out_of_order_frames=rejected_order - stats["unconfirmed_rewind"],
            unconfirmed_rewind_frames=stats["unconfirmed_rewind"],
            unique_accepted_samples=accepted,
            missing_sequence_numbers=stats["missing_packets"],
            status_injected=status_injected,
            duplicates_injected=duplicates_injected,
            scheduled_hz=total_packets / elapsed,
            accepted_hz=accepted / elapsed,
            late_by_one_period=late,
            events=len(events),
            expected_holds=expected_holds,
            recovery_s=recovery,
            max_buffer=max_buffer,
            hops=len(costs),
            cpu_percent=round(cpu_pct, 2),
            feature_ms=np.percentile(feat_ms, [50, 95, 99]).tolist(),
            model_ms=np.percentile(model_ms, [50, 95, 99]).tolist(),
            compute_ms=np.percentile(total_ms, [50, 95, 99]).tolist(),
            rss_bytes=rss,
            buffer_stats=pred.buffer.stats,
        )
        text = json.dumps(payload, indent=2)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
        assert elapsed >= args.duration_s and len(events) == expected_holds and (not recovery or max(recovery) < 3)


if __name__ == "__main__":
    main()
