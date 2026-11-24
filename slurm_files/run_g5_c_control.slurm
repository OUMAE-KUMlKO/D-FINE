#!/bin/bash
#SBATCH --job-name=g5-c-one-epoch-control
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:45:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set the frozen C control experiment directory}"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
CHECKPOINT=$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$EXPERIMENT_ROOT/manifest.json")
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=2
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-c-control-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-c-control-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
for MODE in g5_pair_capacity g5_pair; do
  if [[ "$MODE" == g5_pair_capacity ]]; then OUTPUT_GROUP=capacity; else OUTPUT_GROUP=results; fi
  "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 \
    --master_port="$MASTER_PORT" tools/train_query_content.py \
    --config configs/c_control.yml --checkpoint "$CHECKPOINT" \
    --output-dir "$EXPERIMENT_ROOT/$OUTPUT_GROUP/c_frontend" --seed 2 \
    --mode "$MODE" --g5-update trainable --score-only-control --amp-init-scale 512 \
    --content-supervision all
  MASTER_PORT=$((MASTER_PORT + 1))
done
"$PYTHON_BIN" tools/prepare_g5_c_control.py compare --experiment-root "$EXPERIMENT_ROOT"
