#!/bin/bash
#SBATCH --job-name=g5-backbone-tail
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
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/g5-backbone-tail-${SLURM_JOB_ID}"
export TORCHINDUCTOR_CACHE_DIR="$EXPERIMENT_ROOT/inductor_cache"
cd "$EXPERIMENT_ROOT/source"
run_case() {
 /home/zzy/.conda/envs/dfine/bin/python -B tools/evaluate_g5_backbone_tail_fusion.py \
  --model-spec "$EXPERIMENT_ROOT/model_spec.json" \
  --checkpoint /cluster/home/zzy/D-FINE/output/g5_wide_band_pair2_calibrated_20261209/results/wide/epoch_01.pth \
  --reference-validation /cluster/home/zzy/D-FINE/output/g5_core_tail_fusion_20261209/accuracy.json \
  --phase "$1" --case "$2" --output "$EXPERIMENT_ROOT/$3.json"
}
run_case probe compiled probe
run_case benchmark baseline original_begin
run_case benchmark compiled tail_begin
run_case benchmark combined combined
run_case benchmark compiled tail_end
run_case benchmark baseline original_end
run_case accuracy combined accuracy
