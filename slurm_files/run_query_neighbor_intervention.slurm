#!/bin/bash
#SBATCH --job-name=g5-neighbor-probe
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:40:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?}"
: "${PROJECT_ROOT:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="/tmp/g5-neighbor-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-neighbor-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
cd "$PROJECT_ROOT"
"$PYTHON_BIN" -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
  "$EXPERIMENT_ROOT/source/run_query_neighbor_intervention.py" \
  --frozen-source "$PROJECT_ROOT/output/g5_final_sampling_long40_20261128/source" \
  --checkpoint "$PROJECT_ROOT/output/g5_final_sampling_long40_20261128/results/best_raw.pth" \
  --output-dir "$EXPERIMENT_ROOT"
