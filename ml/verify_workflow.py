"""Exercise the simulated phase workflow, notebook cells and real Tk Studio on Windows."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import tempfile
import time
import _tkinter
import tkinter as tk
from tkinter import ttk, messagebox
from unittest.mock import patch

from ml.collect_data import run_tkinter_dashboard
from ml.protocol import REPO_ROOT
from ml.registry import ModelRegistry
from ml.simulator import generate_simulated_sessions
from ml.train import evaluate_frozen_phase, run_training_workflow


def pump_tk(root):
    """Bound event dispatch even when a visible Windows desktop has a paint backlog."""
    for _ in range(64):
        if not root.tk.dooneevent(_tkinter.DONT_WAIT):
            break


def verify_notebook(folder):
    notebook = json.loads((REPO_ROOT / "ml/notebooks/random_forest.ipynb").read_text(encoding="utf-8"))
    # The notebook contains ordinary Python cells. An isolated work directory
    # keeps the production data path and existing registry out of the run.
    folder.mkdir()
    (folder / "ml").mkdir()
    previous = Path.cwd()
    runs = []
    try:
        os.chdir(folder)
        for _ in range(2):
            namespace = {"__name__": "__main__"}
            start = time.perf_counter()
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    exec(compile("".join(cell["source"]), "random_forest.ipynb", "exec"), namespace)
            summary = namespace["summary"]
            assert summary["data_source"] == "simulated" and summary["promoted"]
            runs.append(dict(version=summary["model_version"], seconds=time.perf_counter()-start))
        assert runs[0]["version"] != runs[1]["version"]
    finally:
        os.chdir(previous)
    return runs


def verify_studio(root_dir, models, output):
    from PIL import ImageGrab
    results = {}
    def drive(root):
        def descendants(parent):
            for widget in parent.winfo_children():
                yield widget
                yield from descendants(widget)
        def find(cls, predicate):
            return next(w for w in descendants(root) if isinstance(w, cls) and predicate(w))
        def click(name):
            find(ttk.Button, lambda w: w["text"] == name).invoke()
        def status(prefix):
            return any(isinstance(w, ttk.Label) and w["text"].startswith(prefix) for w in descendants(root))
        def wait(check):
            end = time.monotonic()+15
            while not check() and time.monotonic() < end:
                pump_tk(root)
                time.sleep(.007)
            assert check(), "Timed out waiting for Tk"
        def screenshot(name):
            pump_tk(root)
            handle = ctypes.windll.user32.GetAncestor(root.winfo_id(), 2)
            img = ImageGrab.grab(window=handle)
            assert img.width >= 900 and img.convert("L").getextrema()[0] != img.convert("L").getextrema()[1]
            img.save(output / name)
        try:
            pump_tk(root)
            find(ttk.Checkbutton, lambda w: True).invoke()
            click("Confirm Consent")
            click("Guided Calibration")
            wait(lambda: status("Calibration complete"))
            phase = find(ttk.Combobox, lambda w: "E" in w["values"])
            phase.set("C")
            phase.event_generate("<<ComboboxSelected>>")
            find(ttk.Spinbox, lambda w: True).set("1500")
            click("Countdown & Record")
            wait(lambda: status("Staged "))
            click("Reject & Repeat")
            wait(lambda: status("Staged "))
            click("Save Trial")
            wait(lambda: status("Saved:"))
            version = find(ttk.Combobox, lambda w: "latest" in w["values"])
            version.set("sim_v1_3words")
            click("3s Live Predict Check")
            wait(lambda: status("Live check complete"))
            out = find(tk.Text, lambda w: True).get("1.0", "end")
            assert "SIM_WORD_01" in out and "sim_v1_3words" in out
            screenshot("studio-simulated.png")
            results.update(saved_trials=len(list(root_dir.rglob("*.csv"))), live_output=out.strip())
            mode = find(ttk.Combobox, lambda w: "genuine_isl_glove" in w["values"])
            mode.set("genuine_isl_glove")
            mode.event_generate("<<ComboboxSelected>>")
            pump_tk(root)
            assert tuple(version["values"]) == ("latest",) and status("Calibration pending")
            screenshot("studio-genuine-pending.png")
        finally:
            root.destroy()
    with patch.object(tk.Tk, "mainloop", drive), patch.object(messagebox,"askokcancel",return_value=True), patch.object(messagebox,"showerror", side_effect=AssertionError):
        run_tkinter_dashboard(data_root=root_dir, models_root=models)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", choices=["firmware_v1_raw", "firmware_0_1", "raw_adc"], default="firmware_v1_raw")
    args = parser.parse_args()
    output = args.output.resolve()
    proto = args.protocol
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data = root / "simulated"
        models = root / "models"
        generate_simulated_sessions(data, words=[f"SIM_WORD_{i:02}" for i in range(1,11)], seed=101, protocol_mode=proto)
        registry = ModelRegistry(models_root=models, track="simulated")
        phases = []
        for phase, n in zip("ABC",(3,5,10)):
            start = time.perf_counter()
            r = run_training_workflow(data_dir=data, models_root=models, phase=phase, validation_only=True)
            final = evaluate_frozen_phase(data, registry, phase, r["model_version"])
            assert len(r["supported_vocabulary"]) == n+2 and r["promoted"]
            phases.append(dict(phase=phase, version=r["model_version"], fit_workflow_s=time.perf_counter()-start,
                               val_f1=r["validation_metrics"]["macro_f1"], test_f1=final["test_metrics"]["macro_f1"],
                               thresholds=r["validation_thresholds"]))
        start = time.perf_counter()
        registry.activate(phases[0]["version"])
        assert registry.load()["model_version"] == phases[0]["version"]
        rollback_ms = 1000*(time.perf_counter()-start)
        report = dict(data_source="simulated", protocol_mode=proto, phases=phases, rollback_ms=rollback_ms,
                      studio=verify_studio(root / "studio", models, output),
                      notebook=verify_notebook(root / "notebook"))
        (output / "workflow.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
