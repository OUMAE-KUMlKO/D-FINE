#!/bin/bash
#SBATCH --job-name=g5-wide-band-eval
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:15:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/g5-wide-variant-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-wide-variant-cache-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
/home/zzy/.conda/envs/dfine/bin/python -B tools/evaluate_g5_wide_band.py \
 --phase evaluate --model-spec "$EXPERIMENT_ROOT/model_spec.json" \
 --step-px 2.6666666666666665 --wide-chunk-size 128 \
 --output "$EXPERIMENT_ROOT/results/evaluate_8_3.json"
