#!/bin/bash
#SBATCH --job-name=g5-shared-archive-eval
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:20:00
#SBATCH --no-requeue
set -euo pipefail
: "${ARCHIVE_ROOT:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/g5-archive-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-archive-cache-${SLURM_JOB_ID}"
cd "$ARCHIVE_ROOT/source"
/home/zzy/.conda/envs/dfine/bin/python -B -m torch.distributed.run --nproc_per_node=8 \
  --master_port=$((20000 + 10#$SLURM_JOB_ID % 20000)) tools/evaluate_shared_g5_archive.py \
  --model-spec "$ARCHIVE_ROOT/model_spec.json" --output-dir "$ARCHIVE_ROOT/evaluation/job-${SLURM_JOB_ID}"
