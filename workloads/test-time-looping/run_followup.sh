#!/usr/bin/env bash
# Jobs use separate persistent folders, including partial outputs.
set -euo pipefail
user=${WORK_ROOT:?set WORK_ROOT to the folder with datasets/ and runs/}
out="$user/runs/followups-20261225/$1"
mkdir -p "$out" "${OUTPUT_DIR:?}"
trap 'cp -r "$out"/. "$OUTPUT_DIR"/' EXIT
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
case "$1" in
  lt7)
    python -m looped_transolver.lt7 --config configs/lt7.json --root "$user/datasets/transolver" \
      --output "$out" --parallel 6 --threads 2
    ;;
  conditioning)
    python -m looped_transolver.conditioning --config configs/conditioning.json \
      --data "$user/datasets/darcy-contrast-lt0" --checkpoints baseline --fresh fresh \
      --output "$out" --parallel 3
    ;;
  *) exit 2 ;;
esac
