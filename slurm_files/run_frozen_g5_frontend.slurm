#!/bin/bash
#SBATCH --job-name=frozen-g5-frontend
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
: "${EXPERIMENT_ROOT:?Set the frozen experiment directory}"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
CHECKPOINT=$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$EXPERIMENT_ROOT/manifest.json")
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="${TMPDIR:-/tmp}/frozen-g5-frontend-mpl-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/frozen-g5-frontend-cache-${SLURM_JOB_ID}"
"$PYTHON_BIN" tools/preflight_frozen_g5_frontend.py \
  --config configs/c_frontend_content.yml --control-config configs/c_frontend.yml \
  --checkpoint "$CHECKPOINT" --output "$EXPERIMENT_ROOT/preflight.json"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
for GROUP in c_frontend c_frontend_content; do
  "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 \
    --master_port="$MASTER_PORT" tools/train_query_content.py \
    --config "configs/$GROUP.yml" --checkpoint "$CHECKPOINT" \
    --output-dir "$EXPERIMENT_ROOT/results/$GROUP" --seed 0 \
    --mode frontend_joint --content-supervision all
  MASTER_PORT=$((MASTER_PORT + 1))
done
"$PYTHON_BIN" tools/prepare_frozen_g5_frontend_run.py compare --experiment-root "$EXPERIMENT_ROOT"
