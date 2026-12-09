#!/bin/bash
#SBATCH --job-name=g5-pooled-lr01-16ep
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?}"
: "${SOURCE_CHECKPOINT:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/g5-pooled-lr01-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-pooled-lr01-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
cd "$EXPERIMENT_ROOT/source"
/home/zzy/.conda/envs/dfine/bin/python -B -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/continue_pooled_content_low_lr.py \
  --config configs/query_research/g5_c_pooled_content_full120.yml \
  --source-checkpoint "$SOURCE_CHECKPOINT" --epochs 16 --lr-factor 0.1 \
  --output-dir "$EXPERIMENT_ROOT/results"
