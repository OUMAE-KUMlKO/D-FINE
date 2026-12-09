#!/bin/bash
#SBATCH --job-name=g5-c-boundary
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
export MPLCONFIGDIR="/tmp/g5-c-boundary-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
"$PYTHON_BIN" -B tools/diagnose_c_g5_boundary_projection.py \
 --model-spec "$EXPERIMENT_ROOT/model_spec.json" \
 --uniform-report /cluster/home/zzy/D-FINE/output/g5_wide_acceptance_20261209/c_projection.json \
 --output "$EXPERIMENT_ROOT/boundary_calibration.json"
"$PYTHON_BIN" -B tools/evaluate_c_projection_reuse.py \
 --model-spec "$EXPERIMENT_ROOT/model_spec.json" \
 --projection-report "$EXPERIMENT_ROOT/boundary_calibration.json" \
 --output "$EXPERIMENT_ROOT/evaluate.json"
