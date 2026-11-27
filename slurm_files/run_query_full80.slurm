#!/bin/bash
#SBATCH --job-name=g5-query-full80
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --array=0-1%1
#SBATCH --time=48:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set the frozen full-training experiment directory}"
case "$SLURM_ARRAY_TASK_ID" in
  0) VARIANT=sampling ;;
  1) VARIANT=v256 ;;
  *) exit 2 ;;
esac
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
GROUP_ROOT="$EXPERIMENT_ROOT/$VARIANT"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-query-full80-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-query-full80-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
for PROBE_VARIANT in sampling v256; do
  PROBE_ROOT="$EXPERIMENT_ROOT/$PROBE_VARIANT"
  if [[ ! -f "$PROBE_ROOT/preflight.json" ]]; then
    "$PYTHON_BIN" tools/probe_query_full80.py --config "configs/$PROBE_VARIANT.yml" \
      --initialization "$PROBE_ROOT/initialization.pth" --variant "$PROBE_VARIANT" \
      --output "$PROBE_ROOT/preflight.json"
  fi
  "$PYTHON_BIN" - "$PROBE_ROOT/preflight.json" <<'PY'
import json
import sys
if json.load(open(sys.argv[1])).get('passed') is not True:
    raise SystemExit('Full-training initialization/capacity preflight did not pass')
PY
done
"$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/train_query_full80.py --config "configs/$VARIANT.yml" \
  --initialization "$GROUP_ROOT/initialization.pth" --variant "$VARIANT" \
  --output-dir "$GROUP_ROOT/results" --seed 0
MASTER_PORT=$((MASTER_PORT + 1))
if [[ "$VARIANT" == sampling ]]; then
  "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_port="$MASTER_PORT" \
    tools/evaluate_boundary_first_sampling.py --config "configs/$VARIANT.yml" \
    --checkpoint "$GROUP_ROOT/results/evaluated/last.pth" --component ema \
    --output "$GROUP_ROOT/final_ablation.json"
else
  "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_port="$MASTER_PORT" \
    tools/evaluate_query_content_ablation.py --config "configs/$VARIANT.yml" \
    --checkpoint "$GROUP_ROOT/results/evaluated/last.pth" --attention-diagnostics \
    --output "$GROUP_ROOT/final_ablation.json"
  MASTER_PORT=$((MASTER_PORT + 1))
  "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_port="$MASTER_PORT" \
    tools/diagnose_query_content_geometry.py --config "configs/$VARIANT.yml" \
    --checkpoint "$GROUP_ROOT/results/evaluated/last.pth" \
    --reference-ablation "$GROUP_ROOT/final_ablation.json" --output "$GROUP_ROOT/final_geometry.json"
fi
