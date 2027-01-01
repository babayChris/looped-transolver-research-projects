#!/usr/bin/env bash
# LT5 job body: one benchmark per GPU, its 6 arm-seed tasks at once, then the
# decision analysis over all five. Results live in a fixed folder under WORK_ROOT so a resubmitted
# job skips finished tasks; they are copied to the job's outputs even on failure.
set -uo pipefail
user=${WORK_ROOT:?set WORK_ROOT to the folder with datasets/ and runs/}
results=$user/runs/lt5-r1
cache=$user/datasets/transolver-lt5-cache
benchmarks=(pipe airfoil darcy85 elasticity plasticity-clean)
nvidia-smi || true
threads=$(( $(nproc) / (6 * ${#benchmarks[@]}) )); [ "$threads" -ge 1 ] || threads=1
pids=()
for i in "${!benchmarks[@]}"; do
  name=${benchmarks[$i]}
  CUDA_VISIBLE_DEVICES=$i python -m looped_transolver.lt5 --config configs/lt5.json \
    --root "$user/datasets/transolver" --cache "$cache" --output "$results" \
    --benchmarks "$name" --parallel 6 --threads "$threads" > >(sed -u "s/^/[$name] /") 2>&1 &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
python -m looped_transolver.lt5 --config configs/lt5.json --cache "$cache" --output "$results" --analysis-only \
  || status=1
mkdir -p "${OUTPUT_DIR:?}"
rsync -a --exclude checkpoints "$results"/ "$OUTPUT_DIR"/
exit $status
