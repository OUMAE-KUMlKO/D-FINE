#!/bin/bash
#SBATCH --job-name=g5-query-probe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --exclude=gpu1,gpu10,gpu18
#SBATCH --time=01:30:00
#SBATCH --partition=gpu
#SBATCH --no-requeue

set -euo pipefail
: "${EXPERIMENT_ROOT:?Explicit experiment directory required}"
: "${PROBE_SCRIPT:?Use a saved experiment script}"
: "${PHASE:?Specify extract or experiments}"
: "${G5_REPO:?Explicit repository directory required}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-query-mpl-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-query-cache-${SLURM_JOB_ID}"
/home/zzy/.conda/envs/dfine/bin/python "$PROBE_SCRIPT" --phase "$PHASE" --output "$EXPERIMENT_ROOT"
