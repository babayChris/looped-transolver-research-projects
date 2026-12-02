"""Audit the 18-point plot and summarize sensitivity to timing variability."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"


def main():
    rows = json.loads((OUT/"latency-pareto.json").read_text())
    samples = {}
    for name,r in rows.items():
        timings = {(t["round"],t["seed"]): t["median_ms"] for t in r["timings"]}
        if len(timings)!=9 or len(r["errors"])!=3 or not np.isfinite(list(timings.values())).all():
            raise ValueError(name)
        np.testing.assert_allclose(np.median(list(timings.values())),r["ms"])
        samples[name]=timings
    counts = dict.fromkeys(rows, 0)
    for k in next(iter(samples.values())):
        for n,r in rows.items():
            dominated = any(samples[m][k]<=samples[n][k] and other["error"]<=r["error"]
                            and (samples[m][k]<samples[n][k] or other["error"]<r["error"])
                            for m,other in rows.items())
            counts[n] += int(not dominated)
    for name in ("Transolver","FNO","U-Net"):
        for index,seed in enumerate((20,21,22)):
            path=ROOT / f"runs/research-pareto/{name}-{seed}"
            result=json.loads((path/"result.json").read_text())
            held=json.loads((path/"heldout.json").read_text())
            assert result["optimizer_updates"]==1920 and result["unique_parameters"]==rows[name]["parameters"]
            assert len(held["per_case"])==200
            np.testing.assert_allclose(np.mean(held["per_case"]),rows[name]["errors"][index])
    lines=["# Darcy32 latency and error results","",
           "All 18 configurations were measured on the Apple M5 GPU. The frontier below uses median single-forward latency and mean relative L2 error over three training seeds and 200 common test cases. The last column recomputes membership with each of nine round/seed timing measurements while holding mean error fixed. It describes timing sensitivity.","",
           "| Empirical frontier | Median ms | Mean relative L2 | On frontier across timing measurements |",
           "|---|---:|---:|---:|"]
    for n,r in sorted(rows.items(),key=lambda pair:pair[1]["ms"]):
        if r["frontier"]:
            lines.append(f'| {n} | {r["ms"]:.3f} | {r["error"]:.5f} | {counts[n]}/9 |')
    lines += ["","Each reference used one compact configuration. The comparison covers 384 training cases, 40 epochs and one grid resolution. Latency excludes host transfer and preprocessing. Training and architecture settings are in the [benchmark protocol](latency-pareto.md).","",
              "[Interactive graph and full table](../output/latency-pareto.html) · [Static figure](../output/latency-pareto.png) · [All measurements](../output/latency-pareto.json)",""]
    (ROOT/"docs/latency-pareto-results.md").write_text("\n".join(lines))


if __name__=="__main__":
    main()
