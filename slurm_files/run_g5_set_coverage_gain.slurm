#!/bin/bash
#SBATCH --job-name=g5-set-coverage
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
CACHE_ROOT="$PROJECT_ROOT/output/g5_trusted_value_probe_20261111/training_cache"
LABEL_ROOT="$PROJECT_ROOT/output/g5_relation_head_probe_20261111/labels/train"
COVERAGE_LABEL_ROOT="$PROJECT_ROOT/output/g5_coverage_mask_control_20261111/coverage_labels"
DIAGNOSTIC_CACHE="$PROJECT_ROOT/output/g5_candidate_swap_diagnosis_20261111/results/cache"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-set-coverage-mpl-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-set-coverage-cache-${SLURM_JOB_ID}"

for group in nearest_control union_gain; do
  coverage_target=nearest_utility
  if [[ "$group" == union_gain ]]; then coverage_target=union_utility; fi
  "$PYTHON_BIN" tools/train_g5_coverage_value.py \
    --cache-root "$CACHE_ROOT" --labels-root "$LABEL_ROOT" \
    --coverage-labels-root "$COVERAGE_LABEL_ROOT" \
    --relation-checkpoint "$EXPERIMENT_ROOT/fixed_relation_head.pth" \
    --initial-value-checkpoint "$EXPERIMENT_ROOT/initial_value_head.pth" \
    --objective pair --coverage-target "$coverage_target" \
    --output-dir "$EXPERIMENT_ROOT/heads/$group" \
    --device cuda --epochs 5 --batch-size 8 --num-workers 2
done

"$PYTHON_BIN" tools/evaluate_boundary_query_selection.py \
  --source "$TRAINING_ROOT/source" \
  --config "$TRAINING_ROOT/results/aux_control/effective_config.yml" \
  --checkpoint "$TRAINING_ROOT/results/aux_control/best.pth" \
  --output-dir "$EXPERIMENT_ROOT/evaluation" --device cuda --num-workers 4 \
  --diagnostic-cache "$DIAGNOSTIC_CACHE" --coverage-value-root "$EXPERIMENT_ROOT/heads" \
  --coverage-value-groups nearest_control union_gain
