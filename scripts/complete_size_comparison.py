"""Add the deferred width to the descriptive comparison, preserving the selected models."""
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from looped_transolver.data import sha256
from looped_transolver.width_study import degradation, read_cases

RUN = ROOT / "runs/darcy32-parameters"
OUT = ROOT / "output/darcy32-parameters"


def read(path):
    return json.loads(path.read_text())


def main():
    original = read(RUN / "summary.json")
    selection = read(RUN / "selection.json")
    result = {
        "scope": "Five-width descriptive comparison on the same test cases 200–399; original validation selection retained",
        "seeds": original["seeds"], "test_cases": 200, "tolerance": original["tolerance"],
        "selected_widths": selection["chosen_widths"], "widths": {},
        "training_trials": 0, "timed_trial_wall_seconds": 0,
    }
    for config in read(RUN / "configurations.json"):
        width = config["width"]
        run = RUN / f"w{width}"
        test = read(run / "heldout/summary.json")
        manifest = read(run / "heldout/manifest.json")
        if read(run / "config.json") != config or manifest["test_source_indices"] != list(range(200, 400)):
            raise ValueError(f"Unexpected configuration or test sample in {run}")
        if manifest["data"] != read(RUN / "w64/heldout/manifest.json")["data"]:
            raise ValueError("Data identity differs from width 64")
        diag = read(run / "diagnostics.json")
        result["training_trials"] += diag["completed_trials"]
        result["timed_trial_wall_seconds"] += diag["total_timed_trial_wall_seconds"]
        rows = {}
        for arm in config["arms"]:
            for seed in config["seeds"]:
                record = read(run / f"heldout/{arm}-seed{seed}.json")
                if record["checkpoint_sha256"] != sha256(run / f"{arm}-seed{seed}/best.pt"):
                    raise ValueError("Checkpoint changed")
            cases = np.asarray(read_cases(run, arm, config["seeds"], "test"))
            if cases.shape != (3, 200) or not np.isfinite(cases).all():
                raise ValueError("Incomplete measurements")
            np.testing.assert_allclose(cases.mean(axis=1), test["arms"][arm]["per_seed"])
            sizes = read(run / "summary.json")["arms"][arm]
            rows[arm] = {"parameters": sizes["unique_parameters"], "mean_error": float(cases.mean()),
                         "per_seed": test["arms"][arm]["per_seed"],
                         "vs_w64": degradation(read_cases(RUN / "w64", arm, config["seeds"], "test"),
                                               cases, result["tolerance"])}
        result["widths"][width] = rows
    if result["training_trials"] != 45:
        raise ValueError("Expected all 45 trials")
    w8 = OUT / "w8"
    w8.mkdir(exist_ok=True)
    for name in ("config.json", "registration.json", "data-manifest.json", "code-identity.json",
                 "summary.json", "results.json", "diagnostics.json"):
        shutil.copy2(RUN / "w8" / name, w8 / name)
    shutil.copytree(RUN / "w8/heldout", w8 / "heldout", dirs_exist_ok=True)
    (OUT / "five-widths.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
