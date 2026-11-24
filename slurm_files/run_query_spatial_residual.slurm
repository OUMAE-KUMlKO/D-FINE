#!/bin/bash
#SBATCH --job-name=g5-spatial-residual-3ep
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set the frozen spatial-residual experiment directory}"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-residual-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-residual-cache-${SLURM_JOB_ID}"
CONTROL_CHECKPOINT=$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$EXPERIMENT_ROOT/manifest.json")
RESIDUAL_CHECKPOINT=$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["residual_checkpoint"])' "$EXPERIMENT_ROOT/manifest.json")
"$PYTHON_BIN" tools/preflight_query_spatial_residual.py --experiment-root "$EXPERIMENT_ROOT"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
for MODE in g5_pair_capacity g5_pair; do
  if [[ "$MODE" == g5_pair_capacity ]]; then OUTPUT_GROUP=capacity; else OUTPUT_GROUP=results; fi
  for GROUP in control residual; do
    if [[ "$GROUP" == control ]]; then CHECKPOINT="$CONTROL_CHECKPOINT"; else CHECKPOINT="$RESIDUAL_CHECKPOINT"; fi
    "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 \
      --master_port="$MASTER_PORT" tools/train_query_content.py \
      --config "configs/$GROUP.yml" --checkpoint "$CHECKPOINT" \
      --output-dir "$EXPERIMENT_ROOT/$OUTPUT_GROUP/$GROUP" --seed 0 \
      --mode "$MODE" --g5-update trainable --multi-seed-repeat --amp-init-scale 256 \
      --content-supervision all
    MASTER_PORT=$((MASTER_PORT + 1))
  done
done
"$PYTHON_BIN" tools/prepare_query_spatial_residual.py compare --experiment-root "$EXPERIMENT_ROOT"
