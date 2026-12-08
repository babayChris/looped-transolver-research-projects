#!/usr/bin/env bash
# LT1 to LT4 job body (see lt1.yaml). Results live in a fixed folder under WORK_ROOT so a
# resubmitted job skips finished tasks; they are copied to the job's outputs even on failure.
set -uo pipefail
results=${WORK_ROOT}/runs/lt1-r3
nvidia-smi || true
python -m looped_transolver.lt1 --config configs/lt1.json \
  --data ${WORK_ROOT}/datasets/darcy-contrast-lt0 \
  --output "$results" --parallel 9 --workers 8
status=$?
mkdir -p "${OUTPUT_DIR:?}"
cp -r "$results"/. "$OUTPUT_DIR"/
exit $status
