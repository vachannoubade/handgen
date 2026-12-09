"""Measure the RF latency/reliability trade-off using simulated validation sessions."""
import io
import json
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np

from ml.dataset import build_window_dataset, load_dataset_trials
from ml.evaluate import evaluate_estimator, resolve_split_indices
from ml.predict import predict_window_proba
from ml.protocol import ALL_CHANNELS
from ml.simulator import generate_simulated_sessions
from ml.train import make_random_forest


def main():
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "simulated"
        generate_simulated_sessions(data, words=[f"SIM_WORD_{i:02}" for i in range(1, 11)],
                                    trials_per_split={"train": 8, "val": 4}, seed=101)
        ds = build_window_dataset(load_dataset_trials(data), window_duration_ms=1500,
                                  active_channels=ALL_CHANNELS)
        train, val, _, _ = resolve_split_indices(ds)
        rows = []
        for trees in (50, 100, 150, 200):
            model = make_random_forest(n_estimators=trees)
            start = time.perf_counter()
            model.fit(ds.X[train], ds.y[train])
            fit_s = time.perf_counter() - start
            buf = io.BytesIO()
            joblib.dump(model, buf)
            score = evaluate_estimator(model, ds.X[val], ds.y[val])
            times = []
            live_times = []
            for i in range(300):
                sample = ds.X[val[i % len(val)]][None, :]
                start = time.perf_counter()
                model.predict_proba(sample)
                times.append(1000 * (time.perf_counter() - start))
                start = time.perf_counter()
                predict_window_proba(model, sample[0])
                live_times.append(1000 * (time.perf_counter() - start))
            rows.append(dict(trees=trees, fit_s=fit_s, estimator_bytes=buf.tell(),
                             p50_p95_p99_ms=np.percentile(times, [50,95,99]).tolist(),
                             live_p50_p95_p99_ms=np.percentile(live_times, [50,95,99]).tolist(),
                             macro_f1=score["macro_f1"], worst_recall=score["worst_foreground_recall"],
                             background_fpr=score["other_false_positive_rate"]))
        print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
