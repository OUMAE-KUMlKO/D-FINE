#!/bin/bash
#SBATCH --job-name=g5-point-content-preflight
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="/tmp/g5-point-content-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-point-content-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
cd "$EXPERIMENT_ROOT/source"
/home/zzy/.conda/envs/dfine/bin/python -B -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/preflight_query_boundary_point_content.py \
  --config configs/query_research/g5_c_single_content_ap3046.yml \
  --checkpoint /cluster/home/zzy/D-FINE/output/g5_query_boundary_content_extend120_20261203/results/best_ema.pth \
  --output-dir "$EXPERIMENT_ROOT/results"
