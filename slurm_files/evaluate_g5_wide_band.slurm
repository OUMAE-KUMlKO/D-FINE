#!/bin/bash
#SBATCH --job-name=g5-wide-band
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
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
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/g5-wide-band-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-wide-band-cache-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
mkdir -p "$EXPERIMENT_ROOT/results"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv > "$EXPERIMENT_ROOT/hardware.csv"
"$PYTHON_BIN" -B tools/evaluate_g5_wide_band.py --phase probe \
  --model-spec "$EXPERIMENT_ROOT/model_spec.json" --output "$EXPERIMENT_ROOT/results/probe.json" --wide-chunk-size "${WIDE_CHUNK_SIZE:-32}"
"$PYTHON_BIN" -B tools/evaluate_g5_wide_band.py --phase evaluate \
  --model-spec "$EXPERIMENT_ROOT/model_spec.json" --output "$EXPERIMENT_ROOT/results/evaluate.json"
