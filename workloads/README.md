# GPU jobs and dataset staging

| Folder | Contents |
|---|---|
| `stage-benchmarks/`, `stage-aircraft/` | Download, verify and audit the public datasets, and define the clean splits |
| `test-time-looping/` | LT1 to LT7, conditioning and training-recipe jobs |
| `direct-sharing/`, `selective-sharing/` | Block-sharing jobs on Elasticity, one per seed |

The job scripts need Linux, an NVIDIA GPU and two environment variables. `WORK_ROOT` is a folder with `datasets/` and `runs/` inside it. `OUTPUT_DIR` receives a copy of the results.

Build a snapshot first, with `snapshot.sh` for LT1 and LT5, and with the `pack*.py` script in the same folder for the other jobs. Then run the job script from inside the snapshot.
