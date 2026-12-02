"""Export compact evidence and write the scaled-study report from completed runs."""

import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def interval(comparison):
    low, high = comparison["exploratory_95_interval"]
    return f"{100 * comparison['relative_improvement']:+.2f}% [{100 * low:+.2f}%, {100 * high:+.2f}%]"


def export_evidence(run):
    destination = ROOT / "output" / run.name
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("summary.json", "results.json", "diagnostics.json", "config.json", "data-manifest.json",
                 "code-identity.json", "protocol.md", "registration.json"):
        if (run / name).is_file():
            shutil.copy2(run / name, destination / name)
    for trial in sorted(run.glob("*-seed*")):
        out = destination / trial.name
        out.mkdir(exist_ok=True)
        for name in ("manifest.json", "history.jsonl", "validation.json", "result.json"):
            shutil.copy2(trial / name, out / name)
    if (run / "heldout").exists():
        shutil.copytree(run / "heldout", destination / "heldout", dirs_exist_ok=True)


def main():
    long_run = ROOT / "runs/local-long"
    depth_run = ROOT / "runs/darcy32-depth"
    long, depth = read(long_run / "summary.json"), read(depth_run / "summary.json")
    test = read(depth_run / "heldout/summary.json")
    long_diagnostics = read(long_run / "diagnostics.json")
    depth_diagnostics = read(depth_run / "diagnostics.json")
    primary = test["comparisons"]["S1x8_vs_U1"]
    decision = test["primary_decision"]
    conclusion = {
        "supports": "The eight-loop shared model met the prespecified 5% held-out improvement target over the shallow control.",
        "contradicts_target_magnitude": "The eight-loop shared model did not reach the prespecified 5% held-out improvement target over the shallow control; the interval excludes that magnitude.",
        "inconclusive": "The eight-loop comparison is inconclusive against the prespecified 5% held-out improvement target.",
    }[decision]
    lines = [
        "# Scaled looped Transolver++ results", "",
        "Training completed 2026-11-30; held-out evaluation completed 2026-12-01 after the session resumed. Runs used the owner's Apple M5 Mac with local MPS, float32 and four host threads. No paid resources were used.", "",
        "## Belief change", "", conclusion,
        "This tests whether additional applications earn their execution cost; compression and accuracy are reported separately.", "",
        "## Scope and fixed protocol", "",
        "The [pre-run protocol](scaled-experiment-protocol.md) specified two suites: nine longer-training trials on the original generated data, and eighteen public-data depth trials, each with three training seeds (10, 11, 12). "
        "The public-data suite used the NeuralOperator Team [Darcy Flow Dataset v2](https://zenodo.org/records/12784353), licensed CC BY 4.0, at 32×32 resolution. "
        "It used 384 training cases, 100 validation cases and the first 200 separate official test cases. "
        "Only the first 1,000 training-pool cases were eligible. Test data was opened after all eighteen trials finished; every arm/seed was evaluated.", "",
        "Public-data target calibration to original physical units was not independently verified. Those errors reverse our train-only normalization and use archive target units. "
        "They cannot be compared numerically to the generated-data errors as a shared physical scale. Width remains 64; the study increases training, data, mesh size and execution depth, rather than width.", "",
        "## Public-data depth sweep", "",
        "Forty epochs per arm, 1,920 optimizer updates, batch eight, paired initialization from a canonical eight-block model. "
        "Checkpoints were selected only on validation (epoch one, then every five epochs). Both validation and test average four fixed Gumbel draws. Lower relative L2 is better.", "",
        "| Arm | Unique parameters | Calls | Validation relative L2 | Held-out relative L2 | Median batch-one ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in ("U1", "S1x2", "S1x4", "S1x8", "U4", "U8"):
        a, t = depth["arms"][arm], test["arms"][arm]
        model = read(depth_run / f"{arm}-seed10/manifest.json")["model"]
        lines.append(f"| {arm} | {a['unique_parameters']:,} | {model['evaluations']} | {a['mean_validation_relative_l2']:.6f} | {t['mean_test_relative_l2']:.6f} | {a['median_inference_ms']:.2f} |")
    lines += ["", "Relative improvement is `1 - intervention_error / control_error`; positive favors the intervention. Intervals resample paired training seeds and independent cases hierarchically (5,000 replicates).", "",
              "| Held-out comparison | Relative improvement [exploratory 95% interval] |", "|---|---:|"]
    for name in ("S1x2_vs_U1", "S1x4_vs_U1", "S1x8_vs_U1", "S1x4_vs_U4", "S1x8_vs_U8", "S1x8_vs_S1x4"):
        lines.append(f"| {name.replace('_vs_', ' versus ')} | {interval(test['comparisons'][name])} |")
    decision_text = {"supports": "supports the target", "contradicts_target_magnitude": "target magnitude contradicted in this setting", "inconclusive": "inconclusive"}[decision]
    lines += ["", f"Primary decision: **{decision_text}**. S1×8 versus U1: {interval(primary)}. "
              "The support rule required an observed improvement of at least 5% and a lower 95% bound above zero; an upper bound below 5% contradicts the target magnitude in this setting.", "",
              f"The training-mean solution predictor's test relative L2 was {test['training_mean_baseline_relative_l2']:.6f}. "
              f"S1×8 used {depth['arms']['S1x8']['median_inference_ms'] / depth['arms']['U1']['median_inference_ms']:.2f} times U1's measured median batch-one inference time. "
              f"It reduced unique parameters by {100 * (1 - depth['arms']['S1x8']['unique_parameters'] / depth['arms']['U8']['unique_parameters']):.2f}% against U8, but U1 has the same parameter count as S1×8. "
              "This demonstrates compression against a deep untied control; the additional shared applications have no demonstrated accuracy benefit over the shallow control here.", "",
              "## Longer training on the original task", "",
              "Three arms trained from scratch for 300 epochs (2,400 updates), ten times the original epoch budget, using the same 64/16 generated train/validation cases on a 17×17 grid. Test cases stayed reserved.", "",
              "| Arm | Mean validation relative L2 | Per-seed values |", "|---|---:|---|"]
    for arm in ("U1", "S1x4", "U4"):
        a = long["arms"][arm]
        per_seed = ", ".join(f"{v:.6f}" for v in a["per_seed_validation_relative_l2"])
        lines.append(f"| {arm} | {a['mean_validation_relative_l2']:.6f} | {per_seed} |")
    lines += ["", f"S1×4 versus U1: {interval(long['comparisons']['S1x4_vs_U1'])}. "
              f"S1×4 versus U4: {interval(long['comparisons']['S1x4_vs_U4'])}.", "",
              "The earlier pilot used other seeds, CPU execution, a different validation cadence and a shorter learning-rate horizon. "
              "Cross-study differences therefore do not isolate epoch count. Architecture comparisons within each new suite hold these settings fixed.", "",
              "## Reliability, resource cost and limitations", "",
              f"All {long_diagnostics['completed_trials'] + depth_diagnostics['completed_trials']} declared training trials completed; no trial was excluded. "
              f"Long-suite training totaled {long_diagnostics['total_training_seconds'] / 60:.2f} minutes; public-depth training totaled {depth_diagnostics['total_training_seconds'] / 60:.2f} minutes. "
              f"Summed timed trial wall time was {(long_diagnostics['total_timed_trial_wall_seconds'] + depth_diagnostics['total_timed_trial_wall_seconds']) / 60:.2f} minutes, excluding initial evaluations, setup, held-out evaluation and bootstrap analysis.", "",
              "Three seeds limit uncertainty estimates. Secondary depth comparisons are exploratory and unadjusted for multiplicity. "
              "Changing data provenance, case count and resolution is a combined scale change, so their separate effects cannot be identified. "
              "Equal block-call depth is an approximate architectural compute control; exact FLOPs and peak MPS activation memory were not measured. "
              "Short latency measurements are hardware-specific and noisy. No cross-PDE or 85×85 original-benchmark generality is established.", "",
              "## Evidence and next decision", "",
              "Raw local artifacts are under `runs/local-long/` and `runs/darcy32-depth/`, including immutable protocol/config snapshots, source hashes, data checksums, split identities, all learning curves, per-draw/per-case errors and checkpoints. "
              "Compact inspectable evidence is copied to `output/local-long/` and `output/darcy32-depth/`. "
              "Run `uv run --locked python scripts/audit_pilot.py --run <run>` to audit trial completeness, data identity, source snapshots and checkpoints. "
              "The held-out evaluation records each selected checkpoint's checksum and refuses to replace previous test output.", "",
              "Keep the shallow and untied controls in any follow-up. A positive result warrants a separately budgeted larger or cross-task confirmation; "
              "a null or negative result calls for a bounded optimization/routing investigation before additional scale. No follow-up training was launched after seeing test results.", ""]
    path = ROOT / "docs/scaled-experiment-results.md"
    path.write_text("\n".join(lines))
    for run in (long_run, depth_run):
        export_evidence(run)
    print(path)


if __name__ == "__main__":
    main()
