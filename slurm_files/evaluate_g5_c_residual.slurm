#!/bin/bash
#SBATCH --job-name=g5-c-residual16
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
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/g5-c-residual-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
for phase in evaluate benchmark; do
 /home/zzy/.conda/envs/dfine/bin/python -B tools/evaluate_c_residual_projection.py \
  --model-spec "$EXPERIMENT_ROOT/model_spec.json" \
  --projection-report "$EXPERIMENT_ROOT/projection_report.json" \
  --phase "$phase" --output "$EXPERIMENT_ROOT/${phase}.json"
done
