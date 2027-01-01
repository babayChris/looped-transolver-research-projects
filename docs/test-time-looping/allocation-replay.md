# Replaying the local allocation study

Run these commands from the project root. The [original protocol](compute-allocation.md), [frozen file hashes](../../output/test-time-looping/allocation/design.json), [comparison plan](../../output/test-time-looping/allocation/comparison-design.json) and [results](allocation-results.md) belong together. The protocol is a dated local plan. It has no external registration.

## From saved traces

The Python 3.12 environment is separate from the original project environment. Only create it when absent. The final three analyses use CPU and need no weights or network access once the dependencies are installed. The policy and comparison scripts write their summaries under `output/test-time-looping/allocation`.

```sh
envdir=runs/compute-allocation/env
test -x "$envdir/bin/python" || uv venv "$envdir" --python 3.12
py="$envdir/bin/python"
uv pip install --python "$py" -r workloads/test-time-looping/allocation-requirements.txt
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" -m pytest -q
"$py" -m looped_transolver.language_allocation
"$py" scripts/compare_allocation_models.py
"$py" scripts/plot_allocation.py
```

Rebuild the PDE allocation results in a separate directory to check the frozen coefficients without overwriting the original. Small floating-point differences across BLAS versions can change the file hash. The original file remains the one used by the language experiments.

```sh
"$py" -m looped_transolver.allocation --output runs/compute-allocation/replay-pde
cmp runs/compute-allocation/replay-pde/frozen.json output/test-time-looping/allocation/pde/frozen.json
```

## Collecting new traces from the same checkpoints

The Mac run used Apple MPS, bfloat16 and one checkpoint at a time. The four weight sets occupy about 30 GB on disk. They stay in the ignored `runs/` tree. The two recurrent models use their pinned model definitions after integrity checks. Qwen3 uses the implementation in Transformers. No model API is involved.

Use a separate checkout for independent fresh traces. The recurrent runner resumes from per-batch files keyed by the design, script and pilot configuration. The dense runner refuses to overwrite an existing manifest. Run from the same root as above with the environment variable `py` set.

```sh
"$py" scripts/fetch_allocation_models.py
"$py" scripts/dense_allocation.py --fetch
"$py" -m looped_transolver.allocation_prompts --check
for model in ouro huginn
do
  "$py" scripts/trace_allocation.py "$model" --pilot-only
  "$py" scripts/trace_allocation.py "$model" --reuse-pilot
done
"$py" scripts/dense_allocation.py --model qwen17
"$py" scripts/dense_allocation.py --model qwen4
```

The pilot compares all five readouts with native, unpadded forwards on eight disjoint prompts per recurrent model. The selected mode must preserve all labels and have maximum absolute probability discrepancy at most 0.001. With causal attention, valid prompt tokens cannot attend to right padding. Padding positions are masked in the diagnostics. Huginn starts each prompt from one CPU-generated state with the seed derived from its ID. Sampling another state would constitute a separate experiment. No answer generation, in-context demonstrations or tool calls are included.

Rerun the three analyses above after collecting traces. The policy script keeps each question paired across depths and policies. The comparison script checks IDs, choices, trace hashes and consistency with the primary confidence intervals. Its projection counts include query, key, value and output projections, the gated MLP and Huginn's adapter. They exclude embeddings, attention products, normalization, readouts, softmax and tracing. Token counts use valid tokens under each tokenizer. Replaying all depths with extra readouts is more work than deploying any single fixed depth.

## PDE comparisons

The Darcy comparison requires the workspace's LT1 checkpoint bundle, the original normalization data and the fresh 33 × 33 tests listed in the [manifest](../../output/test-time-looping/recipe-scaling/darcy8/manifest.json). The saved per-case errors can be summarized again without re-running the neural checkpoints. The finite-difference consistency check still needs the data.

```sh
"$py" scripts/darcy_allocation_baselines.py --evaluate U4 U8 --device mps
"$py" scripts/darcy_allocation_baselines.py --evaluate DEQ IRNO FNO --device cpu
"$py" scripts/darcy_allocation_baselines.py
```

For Elasticity, put `Random_UnitCell_XY_10.npy` and `Random_UnitCell_sigma_10.npy` from the [PICore copy of the original data](https://huggingface.co/datasets/asatheesh/PICore/tree/main/original_data) in `data/allocation/elasticity/Meshes`. For Pipe, put `Pipe_X.npy`, `Pipe_Y.npy` and `Pipe_Q.npy` from [OneScience](https://www.modelscope.cn/datasets/OneScience/HO-FNO-Pipe) in `data/allocation/pipe`. The cached arrays must match the previous recipe study's hashes. The LinearNO script loads the released checkpoint with restricted weights-only deserialization. HO-FNO uses published predictions and verifies the original test inputs and targets.

```sh
"$py" - <<'PY'
import json
from pathlib import Path
from looped_transolver.recipe_data import prepare
root = Path("data/allocation")
for dataset in ("elasticity", "pipe33"):
    meta = prepare(dataset, root, root / "cache")
    ref = Path("output/test-time-looping/recipe-scaling") / dataset / "manifest.json"
    assert meta == json.loads(ref.read_text())["data"]
PY
"$py" scripts/elasticity_allocation_baseline.py --fetch
"$py" scripts/pipe_allocation_baseline.py --fetch
"$py" scripts/pipe_allocation_baseline.py
"$py" scripts/pod_allocation.py
```

## Single-question latency and report

For an optional timing check on pilot IDs only, run `"$py" scripts/time_allocation.py` after the weights have been verified. It loads one checkpoint at a time and runs ordinary forwards without hooks. The first question warms up each configuration. Two passes over all eight pilot prompts yield 16 timings per configuration. The script averages the four probabilities after option realignment in the multi-pass dense runs.

To rebuild the standalone plotted report from the Markdown text and regenerated figures, run the following from the repository root with Pandoc available.

```sh
(
  cd docs/test-time-looping
  pandoc allocation-results.md --from=gfm --to=html5 --standalone --embed-resources \
    --metadata pagetitle="When do extra loops help?" --metadata lang=en \
    --include-in-header=allocation-style.html --output=allocation-results.html
)
```
