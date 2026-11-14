#!/bin/bash
#SBATCH --job-name=g5-boundary-score80
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=48:00:00
#SBATCH --no-requeue

set -euo pipefail
: "${EXPERIMENT_ROOT:?Set the frozen experiment directory}"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
CHECKPOINT=$("$PYTHON_BIN" -c 'import json, sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$EXPERIMENT_ROOT/manifest.json")
mapfile -t RUN_GROUPS < <("$PYTHON_BIN" -c 'import json, sys; print("\n".join(json.load(open(sys.argv[1]))["groups_in_order"]))' "$EXPERIMENT_ROOT/manifest.json")
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-boundary-score-mpl-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-boundary-score-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))

if [[ ${#RUN_GROUPS[@]} -ne 1 || "${RUN_GROUPS[0]}" != g5_reference ]]; then
  "$PYTHON_BIN" tools/preflight_boundary_score.py \
    --config configs/c_boundary_score.yml --control-config configs/b_pool_control.yml \
    --g5-config configs/g5_reference.yml --checkpoint "$CHECKPOINT" \
    --output "$EXPERIMENT_ROOT/preflight.json"
fi

# The manifest specifies native G5, C-only, or C followed by independent B training.
# Every group shares one eight-GPU allocation; no second concurrent GPU job.
for GROUP in "${RUN_GROUPS[@]}"; do
  "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 \
    --master_port="$MASTER_PORT" tools/train_boundary_score.py \
    --config "configs/$GROUP.yml" --checkpoint "$CHECKPOINT" \
    --output-dir "$EXPERIMENT_ROOT/results/$GROUP" --seed 0
  MASTER_PORT=$((MASTER_PORT + 1))
done
