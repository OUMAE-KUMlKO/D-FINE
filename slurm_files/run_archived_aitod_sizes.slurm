#!/usr/bin/env bash
#SBATCH --job-name=archive-aitod-sizes
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --exclude=gpu1,gpu10,gpu18
#SBATCH --no-requeue

set -euo pipefail
: "${RUN_ROOT:?Set RUN_ROOT to the prepared evaluation output directory}"
module load gcc/8.3.0
module load cuda/cuda12.4
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/aitod-size-mpl-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/aitod-size-cache-${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader > "$RUN_ROOT/hardware.txt"
/home/zzy/.conda/envs/dfine/bin/python "$RUN_ROOT/scripts/size_eval_batch.py" --output-root "$RUN_ROOT"
