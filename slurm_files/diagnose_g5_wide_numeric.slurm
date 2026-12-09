#!/bin/bash
#SBATCH --job-name=g5-wide-numeric
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:10:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/g5-wide-diag-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
"$PYTHON_BIN" -B tools/diagnose_wide_inference_path.py \
 --model-spec "$EXPERIMENT_ROOT/model_spec.json" --output "$EXPERIMENT_ROOT/numeric.json"
"$PYTHON_BIN" -B tools/diagnose_c_g5_projection.py \
 --model-spec "$EXPERIMENT_ROOT/model_spec.json" --output "$EXPERIMENT_ROOT/c_projection.json"
