#!/bin/bash
#SBATCH --job-name=g5-ordered-infer
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:20:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?}"
: "${EXPERIMENT_STAGE:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/g5-ordered-${SLURM_JOB_ID}"
export TORCHINDUCTOR_CACHE_DIR="/tmp/g5-inductor-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
set --
if [[ "${BASELINE_PROBABILITY:-0}" == "1" ]]; then set -- "$@" --baseline-probability; fi
if [[ "${BASELINE_STREAMLINE:-0}" == "1" ]]; then set -- "$@" --baseline-streamline; fi
/home/zzy/.conda/envs/dfine/bin/python -B tools/evaluate_g5_ordered_inference.py \
 --model-spec "$EXPERIMENT_ROOT/model_spec.json" \
 --checkpoint /cluster/home/zzy/D-FINE/output/g5_wide_band_pair2_calibrated_20261209/results/wide/epoch_01.pth \
 --reference-validation /cluster/home/zzy/D-FINE/output/g5_fixed_geometry_cache_20261209/evaluate.json \
 --experiment "$EXPERIMENT_STAGE" "$@" \
 --output "$EXPERIMENT_ROOT/evaluate.json"
