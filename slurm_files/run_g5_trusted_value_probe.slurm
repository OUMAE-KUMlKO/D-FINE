#!/bin/bash
#SBATCH --job-name=g5-trusted-value
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --no-requeue

set -euo pipefail
: "${EXPERIMENT_ROOT:?Set the experiment directory}"
PROJECT_ROOT=/home/zzy/projects/occ_study/D-FINE_mine/D-FINE
TRAINING_ROOT="$PROJECT_ROOT/output/g5_boundary_aux_control_lowweight80_20261110"
DIAGNOSTIC_CACHE="$PROJECT_ROOT/output/g5_candidate_swap_diagnosis_20261111/results/cache"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-value-mpl-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-value-cache-${SLURM_JOB_ID}"

if [[ "${REUSE_VALUE_CACHE:-0}" != "1" ]]; then
"$PYTHON_BIN" tools/extract_g5_value_cache.py \
  --source "$TRAINING_ROOT/source" \
  --config "$TRAINING_ROOT/results/aux_control/effective_config.yml" \
  --checkpoint "$TRAINING_ROOT/results/aux_control/best.pth" \
  --output-dir "$EXPERIMENT_ROOT/training_cache" --device cuda

"$PYTHON_BIN" tools/train_g5_conditional_value.py \
  --cache-root "$EXPERIMENT_ROOT/training_cache" --output-dir "$EXPERIMENT_ROOT/value_head" \
  --phase calibrate --device cuda
fi

"$PYTHON_BIN" tools/evaluate_boundary_query_selection.py \
  --source "$TRAINING_ROOT/source" \
  --config "$TRAINING_ROOT/results/aux_control/effective_config.yml" \
  --checkpoint "$TRAINING_ROOT/results/aux_control/best.pth" \
  --output-dir "$EXPERIMENT_ROOT/gate_evaluation" --device cuda --num-workers 4 \
  --relation-strengths 1.0 --diagnostic-cache "$DIAGNOSTIC_CACHE" \
  --value-dir "$EXPERIMENT_ROOT/value_head" --value-phase gate

"$PYTHON_BIN" tools/train_g5_conditional_value.py \
  --cache-root "$EXPERIMENT_ROOT/training_cache" --output-dir "$EXPERIMENT_ROOT/value_head" \
  --phase train --device cuda --epochs 5 --batch-size 8 --num-workers 2

"$PYTHON_BIN" tools/evaluate_boundary_query_selection.py \
  --source "$TRAINING_ROOT/source" \
  --config "$TRAINING_ROOT/results/aux_control/effective_config.yml" \
  --checkpoint "$TRAINING_ROOT/results/aux_control/best.pth" \
  --output-dir "$EXPERIMENT_ROOT/value_evaluation" --device cuda --num-workers 4 \
  --diagnostic-cache "$DIAGNOSTIC_CACHE" \
  --value-dir "$EXPERIMENT_ROOT/value_head" --value-phase value
