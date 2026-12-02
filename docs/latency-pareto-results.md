# Darcy32 latency and error results

All 18 configurations were measured on the Apple M5 GPU. The frontier below uses median single-forward latency and mean relative L2 error over three training seeds and 200 common test cases. The last column recomputes membership with each of nine round/seed timing measurements while holding mean error fixed. It describes timing sensitivity.

| Empirical frontier | Median ms | Mean relative L2 | On frontier across timing measurements |
|---|---:|---:|---:|
| U-Net | 0.537 | 0.11632 | 9/9 |

Each reference used one compact configuration. The comparison covers 384 training cases, 40 epochs and one grid resolution. Latency excludes host transfer and preprocessing. Training and architecture settings are in the [benchmark protocol](latency-pareto.md).

[Interactive graph and full table](../output/latency-pareto.html) · [Static figure](../output/latency-pareto.png) · [All measurements](../output/latency-pareto.json)
