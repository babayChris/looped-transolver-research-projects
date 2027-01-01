#!/usr/bin/env bash
set -euo pipefail
user=${WORK_ROOT:?set WORK_ROOT to the folder with datasets/ and runs/}
case "$1" in
  elasticity|pipe33) workers=5 ;;
  darcy8) workers=3 ;;
  *) exit 2 ;;
esac
out="$user/runs/recipe-scaling-20261225/$1"
mkdir -p "$out" "${OUTPUT_DIR:?}"
trap 'cp -r "$out"/. "$OUTPUT_DIR"/' EXIT
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
python -m looped_transolver.recipe_scaling "$1" --root "$user/datasets" --output "$out" --parallel "$workers"
