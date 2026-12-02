"""Honor the existing local budget at a completed-width boundary.

This task-specific guard defers unstarted width 8, retains completed trials,
and runs the width-4 endpoint. A keep-all-widths marker cancels the guard.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from looped_transolver.experiment import analyze, run_suite, write_json


def main(pid):
    output = ROOT / "runs/darcy32-parameters"
    boundary = output / "w16/results.json"
    while True:
        if (output / "keep-all-widths").exists():
            print("Budget guard cancelled: keep all widths.", flush=True)
            return
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            raise RuntimeError("Original runner exited before the resource boundary")
        if boundary.exists() and len(json.loads(boundary.read_text())) == 9:
            break
        time.sleep(0.25)
    command = subprocess.run(["ps", "-p", str(pid), "-o", "args="],
                             capture_output=True, text=True).stdout
    if "-m looped_transolver.width_study run --study configs/parameter-sweep.json" not in command:
        raise RuntimeError("Target process identity changed; refusing signal")
    amendment = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "excluded_widths": [8], "original_planned_trials": 45,
        "revised_planned_trials": 36, "status_of_excluded_width": "Planned; deferred",
        "reason": "Measured fixed GPU overhead projected 35–40 minutes. Honor the user's earlier 'About 15–30 minutes on this Mac' preference by retaining widths 64/32/16/4 and deferring width 8 before test access.",
        "selection_rule_changed": False, "test_window_changed": False,
        "original_runner_pid": pid,
    }
    write_json(output / "amendment.json", amendment)
    os.kill(pid, signal.SIGTERM)
    for _ in range(100):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        raise RuntimeError("Original runner did not exit after SIGTERM")
    if not (output / "w16/summary.json").exists():
        with (output / "w16/analysis-recovery.log").open("w") as log:
            from contextlib import redirect_stdout
            with redirect_stdout(log):
                analyze(output / "w16")
    print("Resource amendment recorded; completed widths preserved; training width 4.", flush=True)
    run_suite(ROOT / "configs/parameters-w4.json")
    write_json(output / "budgeted-training-complete.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "completed_widths": [64, 32, 16, 4], "deferred_widths": [8],
        "next": "Finish validation selection and fresh held-out evaluation under the recorded amendment",
    })
    print("BUDGETED TRAINING COMPLETE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
