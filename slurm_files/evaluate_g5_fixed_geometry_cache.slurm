#!/bin/bash
#SBATCH --job-name=g5-fixed-geometry
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:07:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/g5-fixed-geometry-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
/home/zzy/.conda/envs/dfine/bin/python -B tools/evaluate_g5_fixed_geometry_cache.py \
 --model-spec "$EXPERIMENT_ROOT/model_spec.json" \
 --checkpoint /cluster/home/zzy/D-FINE/output/g5_wide_band_pair2_calibrated_20261209/results/wide/epoch_01.pth \
 --reference-accuracy /cluster/home/zzy/D-FINE/output/g5_wide_acceptance_20261209/wide_eval.json \
 --output "$EXPERIMENT_ROOT/evaluate.json"
