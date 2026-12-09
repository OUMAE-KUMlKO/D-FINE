#!/bin/bash
#SBATCH --job-name=g5-wide-accept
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
: "${ADAPTED_CHECKPOINT:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/g5-wide-accept-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
for evidence in wide original; do
 "$PYTHON_BIN" -B tools/evaluate_g5_wide_adaptation.py \
  --model-spec "$EXPERIMENT_ROOT/model_spec.json" --checkpoint "$ADAPTED_CHECKPOINT" \
  --evidence "$evidence" --phase evaluate --output "$EXPERIMENT_ROOT/${evidence}_eval.json"
done
"$PYTHON_BIN" -B tools/evaluate_g5_wide_adaptation.py \
 --model-spec "$EXPERIMENT_ROOT/model_spec.json" --checkpoint "$ADAPTED_CHECKPOINT" \
 --evidence wide --phase benchmark --output "$EXPERIMENT_ROOT/benchmark.json"
if [[ "${RUN_C_DIAGNOSTIC:-0}" == 1 ]]; then
 "$PYTHON_BIN" -B tools/diagnose_c_g5_projection.py \
  --model-spec "$EXPERIMENT_ROOT/model_spec.json" --output "$EXPERIMENT_ROOT/c_projection.json"
 "$PYTHON_BIN" -B tools/evaluate_c_projection_reuse.py \
  --model-spec "$EXPERIMENT_ROOT/model_spec.json" --projection-report "$EXPERIMENT_ROOT/c_projection.json" \
  --output "$EXPERIMENT_ROOT/c_reuse_eval.json"
fi
if [[ "${RUN_SPACING_DIAGNOSTIC:-0}" == 1 ]]; then
 for phase in evaluate benchmark; do
  "$PYTHON_BIN" -B tools/evaluate_g5_wide_spacing.py \
   --model-spec "$EXPERIMENT_ROOT/model_spec.json" --phase "$phase" \
   --output "$EXPERIMENT_ROOT/spacing_${phase}.json"
 done
fi
