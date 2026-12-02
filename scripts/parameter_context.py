"""Add deployment-state and full-control context to the completed width study."""

import json
from pathlib import Path
import shutil
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from looped_transolver.width_study import degradation, read_cases
from looped_transolver.experiment import write_json


def main():
    run = ROOT / "runs/darcy32-parameters"
    summary = json.loads((run / "summary.json").read_text())
    seeds = summary["seeds"]
    baseline = run / "w64"
    state = torch.load(baseline / f"U1-seed{seeds[0]}/last.pt", map_location="cpu", weights_only=False)
    normalization = state["normalization"]
    values = sum(t.numel() for t in normalization.values())
    byte_count = sum(t.numel() * t.element_size() for t in normalization.values())
    control = read_cases(baseline, "U4", seeds, "test")
    context = {"scope": "Supplemental comparisons; primary candidate and accuracy rule unchanged",
               "fixed_normalization_values": values, "fixed_normalization_bytes": byte_count,
               "selected_vs_full_w64_U4": {}, "looping_vs_shallow_by_width": {}}
    for arm, candidate in summary["selected"].items():
        cases = read_cases(run / f"w{candidate['width']}", arm, seeds, "test")
        context["selected_vs_full_w64_U4"][arm] = {
            "width": candidate["width"], "unique_parameters": candidate["unique_parameters"],
            "comparison": degradation(control, cases, summary["tolerance"]),
            "raw_float32_weights_plus_normalization_bytes": candidate["unique_parameters"] * 4 + byte_count,
        }
    for width in summary["all_widths"]:
        heldout = json.loads((run / f"w{width}/heldout/summary.json").read_text())
        context["looping_vs_shallow_by_width"][width] = heldout["comparisons"]["S1x4_vs_U1"]
    write_json(run / "reference-context.json", context)
    shutil.copy2(run / "reference-context.json", ROOT / "output/darcy32-parameters/reference-context.json")
    lines = ["", "## Full untied reference and deployment state", "",
             "The primary retention comparisons above use each architecture's own width-64 baseline. "
             "The following supplemental comparison uses the full width-64 U4 control for every selected candidate. "
             "It is exploratory; passing a same-architecture comparison does not establish retention of the full untied control's accuracy.", "",
             "| Validation-selected arm | Width | Relative error degradation vs full U4 [95% interval] |",
             "|---|---:|---:|"]
    for arm, item in context["selected_vs_full_w64_U4"].items():
        d = item["comparison"]
        low, high = d["exploratory_95_interval"]
        lines.append(f"| {arm} | {item['width']} | {100*d['relative_degradation']:+.2f}% "
                     f"[{100*low:+.2f}%, {100*high:+.2f}%] |")
    lines += ["", f"Trainable parameter counts exclude **{values:,} fixed normalization values ({byte_count:,} bytes, "
              f"{byte_count/1024:.0f} KiB)**: input/output per-point means and standard deviations. "
              "Those statistics are identical across widths and required for inference. Model checkpoints also have serialization overhead. "
              "Trainable-weight reduction therefore overstates the reduction in complete deployment-state bytes for very small models.", "",
              "## Looping within each parameter budget", "",
              "These planned secondary comparisons test S1×4 against U1 at each fixed width and identical parameter count. "
              "Positive improvement favors looping; intervals remain exploratory and unadjusted for multiplicity.", "",
              "| Width | Relative error improvement from four shared applications [95% interval] |",
              "|---:|---:|"]
    for width in sorted(context["looping_vs_shallow_by_width"], key=int, reverse=True):
        d = context["looping_vs_shallow_by_width"][width]
        low, high = d["exploratory_95_interval"]
        lines.append(f"| {width} | {100*d['relative_improvement']:+.2f}% [{100*low:+.2f}%, {100*high:+.2f}%] |")
    report = ROOT / "docs/parameter-reduction-results.md"
    original = report.read_text().split("\n## Full untied reference and deployment state", 1)[0]
    report.write_text(original.rstrip() + "\n" + "\n".join(lines) + "\n")
    print(json.dumps(context, indent=2))


if __name__ == "__main__":
    main()
