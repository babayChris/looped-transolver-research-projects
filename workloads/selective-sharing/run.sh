#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in 0|1|2) seed=$1 ;; *) echo 'Expected one seed (0,1,2)' >&2; exit 2 ;; esac
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
user=${WORK_ROOT:?set WORK_ROOT to the folder with datasets/ and runs/}
data="$user/datasets/transolver/elasticity/Meshes"
signature=$(python manifest.py verify)
run="$user/runs/transolver-selective/$signature/seed$seed"
out="$run/results"
mkdir -p "$out" "${OUTPUT_DIR:?}"
cp source_manifest.json "$out/"
trap 'cp -r "$out"/. "$OUTPUT_DIR"/' EXIT
python -c 'import torch, timm, einops; assert torch.cuda.device_count()==1; print(torch.__version__, torch.cuda.get_device_name(), timm.__version__, einops.__version__)'
old="$user/runs/transolver-sharing/b9f54a82e22c94a9/seed$seed/results/final"
refs=()
if [[ -f "$old/k8_s$seed.pt" ]]; then
  refs=(--references "$old")
  echo "Prior checkpoint directory available"
fi
python -u scripts/train_selective.py --device cuda --parallel 4 --seed "$seed" \
   --data "$data" --work "$run/train" --output "$out" "${refs[@]}"
python manifest.py finish "$out"
