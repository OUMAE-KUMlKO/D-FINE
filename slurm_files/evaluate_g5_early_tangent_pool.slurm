#!/bin/bash
#SBATCH --job-name=g5-early-tangent
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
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
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/g5-early-tangent-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
run_case() {
 /home/zzy/.conda/envs/dfine/bin/python -B tools/evaluate_g5_early_tangent_pool.py \
  --model-spec "$EXPERIMENT_ROOT/model_spec.json" \
  --checkpoint /cluster/home/zzy/D-FINE/output/g5_wide_band_pair2_calibrated_20261209/results/wide/epoch_01.pth \
  --reference-validation /cluster/home/zzy/D-FINE/output/g5_conv_deploy_validation_20261209/evaluate.json \
  --phase "$1" --case "$2" --output "$EXPERIMENT_ROOT/$3.json"
}
run_case probe baseline probe
run_case benchmark baseline baseline_begin
run_case benchmark early early
run_case benchmark baseline baseline_end
run_case accuracy early accuracy
