#!/bin/bash
#SBATCH --job-name=ultimate-ckpt-verify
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
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="/tmp/ultimate-verify-mpl-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/ultimate-verify-cache-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
python -B tools/verify_ultimate_checkpoints.py \
 --manifest "$EXPERIMENT_ROOT/manifest.json" --output-dir "$EXPERIMENT_ROOT/results"
