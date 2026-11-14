#!/bin/bash
#SBATCH --job-name=g5-boundary-diagnose
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --no-requeue

set -euo pipefail
: "${DIAG_ROOT:?Set the diagnosis directory}"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
RUN_ROOT=/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_boundary_score80_strong_g5_20261112
SOURCE_ROOT="${SOURCE_ROOT:-$RUN_ROOT/source}"
COMPARISON="${COMPARISON:-original_top300}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-diag-mpl-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-diag-cache-${SLURM_JOB_ID}"
"$PYTHON_BIN" "$DIAG_ROOT/source/tools/diagnose_boundary_score.py" \
  --source "$SOURCE_ROOT" --config "$SOURCE_ROOT/configs/c_boundary_score.yml" \
  --checkpoint "$RUN_ROOT/results/c_boundary_score/best.pth" \
  --output-dir "$DIAG_ROOT/results" --batch-size 1 --num-workers 2 --comparison "$COMPARISON"
