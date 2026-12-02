"""Train, validate-select and evaluate a prespecified parameter-reduction study."""

import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil

from .data import sha256
from .experiment import ROOT, paired_bootstrap, run_suite, validate_config, write_json
from .heldout import evaluate_heldout, require_complete


def load_json(path):
    return json.loads(Path(path).read_text())


def degradation(control, candidate, tolerance):
    comparison = paired_bootstrap(control, candidate)
    low, high = comparison["exploratory_95_interval"]
    lower, upper = -high, -low
    return {
        "relative_degradation": -comparison["relative_improvement"],
        "exploratory_95_interval": [lower, upper],
        "decision": "holds" if upper <= tolerance else "degrades" if lower > tolerance else "inconclusive",
        "tolerance": tolerance, "bootstrap_replicates": comparison["replicates"],
        "note": "Conservative upper bound from a two-sided 95% paired hierarchical bootstrap; three training seeds",
    }


def read_cases(run, arm, seeds, stage="validation"):
    if stage == "validation":
        return [load_json(run / f"{arm}-seed{seed}/validation.json")["per_case"] for seed in seeds]
    return [load_json(run / f"heldout/{arm}-seed{seed}.json")["per_case"] for seed in seeds]


def prepare_study(path):
    study = load_json(path)
    required = {"output", "configurations", "baseline_width", "tolerance", "primary_arm", "protocol"}
    if set(study) != required or not 0 < study["tolerance"] < 1:
        raise ValueError("Invalid width-study specification")
    configurations = [load_json(ROOT / name) for name in study["configurations"]]
    widths = [config["width"] for config in configurations]
    if len(set(widths)) != len(widths) or study["baseline_width"] not in widths:
        raise ValueError("Unique widths including the baseline are required")
    if study["baseline_width"] != 64 or configurations[0]["arms"] != ["U1", "S1x4", "U4"]:
        raise ValueError("This protocol requires a width-64 baseline and the U1/S1x4/U4 controls")
    fixed = None
    for config in configurations:
        validate_config(config)
        if config.get("protocol") != study["protocol"]:
            raise ValueError("Study and training runs must reference the same frozen protocol")
        if config.get("test_start", 0) < 200:
            raise ValueError("Reserve a fresh public test window beyond the previously used first 200 cases")
        fields = {k: v for k, v in config.items() if k not in {"width", "output"}}
        if fixed is not None and fields != fixed:
            raise ValueError("Width and output path must be the only configuration differences")
        fixed = fields
        if Path(config["output"]) != Path(study["output"]) / f"w{config['width']}":
            raise ValueError("Each run must be a w<width> child of the study output")
    if study["primary_arm"] not in configurations[0]["arms"]:
        raise ValueError("Primary arm is absent")
    output = ROOT / study["output"]
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite study: {output}")
    output.mkdir(parents=True)
    write_json(output / "study.json", study)
    write_json(output / "configurations.json", configurations)
    shutil.copy2(ROOT / study["protocol"], output / "protocol.md")
    write_json(output / "registration.json", {"study_sha256": sha256(path),
               "protocol_sha256": sha256(output / "protocol.md"),
               "configuration_sha256": {name: sha256(ROOT / name) for name in study["configurations"]}})
    return study, configurations


def finish_study(output):
    output = Path(output)
    study = load_json(output / "study.json")
    configurations = load_json(output / "configurations.json")
    original_configurations = configurations
    amendment = load_json(output / "amendment.json") if (output / "amendment.json").exists() else None
    if amendment:
        excluded = set(amendment["excluded_widths"])
        available = {c["width"] for c in configurations}
        if not excluded <= available or study["baseline_width"] in excluded or not amendment.get("reason"):
            raise ValueError("Invalid resource amendment")
        configurations = [c for c in configurations if c["width"] not in excluded]
    runs = {c["width"]: ROOT / c["output"] for c in configurations}
    config_by_width = {c["width"]: c for c in configurations}
    seeds, arms = configurations[0]["seeds"], configurations[0]["arms"]
    # No test data may be opened until every width/arm/seed has finished.
    manifests = []
    for width, run in runs.items():
        if load_json(run / "config.json") != config_by_width[width]:
            raise ValueError("A training configuration differs from the frozen study")
        require_complete(run, config_by_width[width])
        manifests.append(load_json(run / "data-manifest.json"))
    if any(manifest != manifests[0] for manifest in manifests[1:]):
        raise ValueError("Widths used different data or splits")
    # Reuse the independent evidence checker; suppress its full per-case console dump.
    from scripts.audit_pilot import audit
    for run in runs.values():
        with redirect_stdout(io.StringIO()):
            audit(run)
    baseline = study["baseline_width"]
    baseline_summary = load_json(runs[baseline] / "summary.json")
    selection_path = output / "selection.json"
    checkpoint_hashes = {f"w{width}/{arm}-seed{seed}": sha256(run / f"{arm}-seed{seed}/best.pt")
                         for width, run in runs.items() for arm in arms for seed in seeds}
    if selection_path.exists():
        selection = load_json(selection_path)
        if selection["checkpoint_sha256"] != checkpoint_hashes:
            raise ValueError("Selected checkpoints changed after validation selection")
    else:
        selection = {"rule": "Smallest width with validation upper 95% relative degradation <=2%, by architecture",
                     "tolerance": study["tolerance"], "chosen_widths": {}, "validation": {},
                     "primary_arm": study["primary_arm"], "checkpoint_sha256": checkpoint_hashes,
                     "test_start": configurations[0]["test_start"],
                     "test_cases": configurations[0]["test_cases"]}
        for arm in arms:
            control = read_cases(runs[baseline], arm, seeds)
            candidates = {}
            for width, run in runs.items():
                if width != baseline:
                    candidates[str(width)] = degradation(control, read_cases(run, arm, seeds), study["tolerance"])
            passing = [int(width) for width, result in candidates.items() if result["decision"] == "holds"]
            selection["chosen_widths"][arm] = min(passing) if passing else baseline
            selection["validation"][arm] = candidates
        write_json(selection_path, selection)
        print("VALIDATION SELECTION " + json.dumps(selection["chosen_widths"]), flush=True)
    # The selection is frozen before the first load of the new test window.
    for width, run in runs.items():
        if (run / "heldout/summary.json").exists():
            manifest = load_json(run / "heldout/manifest.json")
            expected = list(range(config_by_width[width]["test_start"],
                                  config_by_width[width]["test_start"] + config_by_width[width]["test_cases"]))
            if manifest["test_source_indices"] != expected:
                raise ValueError("Existing held-out evaluation used another test window")
            continue
        evaluate_heldout(run)
    summary = {"scope": "Fresh test cases 200–399; all widths/arms/seeds reported; validation-selected compression candidate",
               "baseline_width": baseline, "tolerance": study["tolerance"], "seeds": seeds,
               "primary_arm": study["primary_arm"], "selected": {}, "all_widths": {},
               "training_trials": len(runs) * len(arms) * len(seeds),
               "infrastructure_exclusions": 0, "test_start": selection["test_start"],
               "test_cases": selection["test_cases"]}
    summary["original_planned_trials"] = len(original_configurations) * len(arms) * len(seeds)
    summary["tested_widths"] = [c["width"] for c in configurations]
    summary["resource_amendment"] = amendment
    summary["analysis_source_sha256"] = sha256(__file__)
    for width, run in runs.items():
        validation = load_json(run / "summary.json")
        test = load_json(run / "heldout/summary.json")
        summary["all_widths"][str(width)] = {}
        for arm in arms:
            item = {**validation["arms"][arm], **test["arms"][arm]}
            item["vs_same_architecture_w64"] = degradation(
                read_cases(runs[baseline], arm, seeds, "test"), read_cases(run, arm, seeds, "test"), study["tolerance"])
            item["vs_shallow_w64"] = degradation(
                read_cases(runs[baseline], "U1", seeds, "test"), read_cases(run, arm, seeds, "test"), study["tolerance"])
            item["parameter_reduction"] = 1 - item["unique_parameters"] / baseline_summary["arms"][arm]["unique_parameters"]
            summary["all_widths"][str(width)][arm] = item
    for arm, width in selection["chosen_widths"].items():
        selected = dict(summary["all_widths"][str(width)][arm])
        selected["width"] = width
        selected["compression_selected"] = width < baseline
        if width == baseline:
            selected["conclusion"] = "No smaller validation candidate passed the frozen accuracy rule"
        else:
            selected["conclusion"] = selected["vs_same_architecture_w64"]["decision"]
        summary["selected"][arm] = selected
    diagnostics = [load_json(run / "diagnostics.json") for run in runs.values()]
    summary["total_training_seconds"] = sum(d["total_training_seconds"] for d in diagnostics)
    summary["total_timed_trial_wall_seconds"] = sum(d["total_timed_trial_wall_seconds"] for d in diagnostics)
    write_json(output / "summary.json", summary)
    write_report(output, summary, study, configurations)
    print("STUDY COMPLETE " + str(output / "summary.json"), flush=True)
    return summary


def write_report(output, summary, study, configurations):
    primary = summary["selected"][summary["primary_arm"]]
    compare = primary["vs_same_architecture_w64"]
    low, high = compare["exploratory_95_interval"]
    lines = ["# Parameter-reduction experiment results", "",
             f"All {summary['training_trials']} training trials completed on the local Apple M5 Mac. No paid resources were used.", "",
             "## Selected result", "",
             f"Validation selected width {primary['width']} for the primary S1×4 architecture: {primary['unique_parameters']:,} trainable parameters, "
             f"{100 * primary['parameter_reduction']:.2f}% fewer than its fresh width-64 control. "
             f"Fresh-test conclusion: **{primary['conclusion']}**. Relative error degradation "
             f"{100 * compare['relative_degradation']:+.2f}% with exploratory 95% interval [{100 * low:+.2f}%, {100 * high:+.2f}%].", "",
             "The prespecified accuracy margin is a 2% relative increase in mean per-case relative L2. "
             "The smallest candidate for each architecture was chosen using validation only, then evaluated on fresh official test cases 200–399. "
             "Previously reported test cases 0–199 were excluded. All other test comparisons below are exploratory; "
             "a favorable test result for an unselected width is not retroactively promoted to the primary result.", "",
             "## Full width sweep", "",
             "| Width | Arm | Parameters | Validation L2 | Fresh-test L2 | Relative degradation vs same-arm width 64 [95% interval] | Batch-one ms |",
             "|---:|---|---:|---:|---:|---|---:|"]
    if summary.get("resource_amendment"):
        amendment = summary["resource_amendment"]
        note = (f"**Resource amendment:** the original plan had {summary['original_planned_trials']} trials. "
                f"Widths {amendment['excluded_widths']} were deferred before fresh test access because measured GPU overhead "
                "would have exceeded the earlier approximate 30-minute preference. "
                f"The completed grid is {summary['tested_widths']} ({summary['training_trials']} trials); "
                "the width-8 trials remain Planned, not failed or completed. "
                "The validation selection rule, error margin, seeds and fresh test window did not change. "
                "The original registration is retained, with the amendment exported beside it.")
        lines[4:4] = [note, ""]
    for width in sorted(summary["all_widths"], key=int, reverse=True):
        for arm in ("U1", "S1x4", "U4"):
            item = summary["all_widths"][width][arm]
            d = item["vs_same_architecture_w64"]
            low, high = d["exploratory_95_interval"]
            lines.append(f"| {width} | {arm} | {item['unique_parameters']:,} | {item['mean_validation_relative_l2']:.6f} | "
                         f"{item['mean_test_relative_l2']:.6f} | {100 * d['relative_degradation']:+.2f}% "
                         f"[{100 * low:+.2f}%, {100 * high:+.2f}%] | {item['median_inference_ms']:.2f} |")
    lines += ["", "## Design and limits", "",
              "Each width uses U1 (one untied call), S1×4 (one block applied four times), and U4 (four untied blocks). "
              "All use four heads, 32 slices, MLP ratio two and the same input/output channels. Only width changes between width configurations. "
              "The head dimension changes with width because the number of heads is fixed. The unused upstream condition embedding is retained in all parameter counts.", "",
              "Each arm trains from scratch for 40 epochs / 1,920 updates on 384 training cases at 32×32, with 100 validation cases, batch eight, "
              "Adam maximum LR 0.001, the same OneCycle schedule, clipping and checkpointing, and three fresh seeds 20, 21, 22. "
              "Checkpoints are chosen at epoch one and every five epochs by validation relative L2 averaged over four fixed stochastic draws. "
              "Normalization uses training cases only. Every width uses the same cases and data order. "
              "Shared and untied models at the same width share canonical initialization; different widths share seed labels, not identically shaped weights.", "",
              "Errors reverse our normalization and use archive target units, as in the earlier public-data study. "
              "Intervals use 5,000 paired hierarchical bootstrap replicates over training seeds and independent whole cases. "
              "The reported upper bound comes from a two-sided 95% interval. Three seeds limit population-level inference. "
              "Only the validation-selected S1×4 candidate is primary; the remaining width/architecture comparisons are exploratory and unadjusted for multiplicity. "
              "This study tests a fixed short-budget accuracy level on one PDE dataset, not preservation of the best achievable Darcy accuracy. "
              "A smaller model passing this rule does not establish transfer across PDEs, resolutions or longer training.", "",
              f"Training totaled {summary['total_training_seconds'] / 60:.2f} minutes, with "
              f"{summary['total_timed_trial_wall_seconds'] / 60:.2f} minutes of summed timed trial wall time. "
              "This excludes initial validation, held-out evaluation, setup and bootstrap analysis. No training trial was excluded. "
              "CPU/MPS peak activation memory is not measured; parameter and checkpoint size do not imply an equal runtime reduction.", "",
              "## Evidence and reproduction", "",
              "The [frozen protocol](parameter-reduction-protocol.md), study/config/protocol snapshots, validation selection before test access, "
              "all seed results, per-case/per-draw errors, data/source/checkpoint hashes and raw training states are under `runs/darcy32-parameters/`. "
              "Compact evidence is exported to `output/darcy32-parameters/`. "
              "Data attribution: NeuralOperator Team, [Darcy Flow Dataset v2](https://zenodo.org/records/12784353), CC BY 4.0.", "",
              "```bash", "uv run --locked python -m looped_transolver.width_study run --study configs/parameter-sweep.json",
              "# For a completed training study awaiting analysis:",
              "uv run --locked python -m looped_transolver.width_study finish --run runs/darcy32-parameters", "```", ""]
    (ROOT / "docs/parameter-reduction-results.md").write_text("\n".join(lines))
    destination = ROOT / "output/darcy32-parameters"
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("study.json", "configurations.json", "registration.json", "protocol.md", "selection.json", "summary.json"):
        shutil.copy2(output / name, destination / name)
    if (output / "amendment.json").exists():
        shutil.copy2(output / "amendment.json", destination / "amendment.json")
    for config in configurations:
        run = ROOT / config["output"]
        target = destination / f"w{config['width']}"
        target.mkdir(exist_ok=True)
        for name in ("config.json", "registration.json", "data-manifest.json", "code-identity.json", "summary.json", "results.json", "diagnostics.json"):
            shutil.copy2(run / name, target / name)
        shutil.copytree(run / "heldout", target / "heldout", dirs_exist_ok=True)
        for trial in run.glob("*-seed*"):
            trial_target = target / trial.name
            trial_target.mkdir(exist_ok=True)
            for name in ("manifest.json", "history.jsonl", "validation.json", "result.json"):
                shutil.copy2(trial / name, trial_target / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("run")
    train.add_argument("--study", required=True, type=Path)
    finish = commands.add_parser("finish")
    finish.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "run":
        study, configs = prepare_study(args.study)
        for path in study["configurations"]:
            run_suite(ROOT / path)
        finish_study(ROOT / study["output"])
    else:
        finish_study(args.run)


if __name__ == "__main__":
    main()
