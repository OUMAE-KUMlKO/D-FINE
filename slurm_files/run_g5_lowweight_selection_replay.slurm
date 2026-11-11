#!/bin/bash
#SBATCH --job-name=g5-selection-replay
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --no-requeue

set -euo pipefail
: "${EXPERIMENT_ROOT:?Set the evaluation directory}"
TRAINING_ROOT=/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_aux_control_lowweight80_20261110
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-replay-mpl-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-replay-cache-${SLURM_JOB_ID}"

"$PYTHON_BIN" tools/evaluate_boundary_query_selection.py \
  --source "$TRAINING_ROOT/source" \
  --config "$TRAINING_ROOT/results/aux_control/effective_config.yml" \
  --checkpoint "$TRAINING_ROOT/results/aux_control/best.pth" \
  --output-dir "$EXPERIMENT_ROOT/results" --device cuda --num-workers 4
