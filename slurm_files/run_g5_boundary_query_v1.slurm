#!/bin/bash
#SBATCH --job-name=g5-boundary-query-v1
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
SOURCE_DIR="$EXPERIMENT_ROOT/source"
CHECKPOINT=/cluster/home/zzy/D-FINE/desired_results/visdrone_g5_ddf_off_seed0_ap28.5186/training/best_stg2.pth
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$SOURCE_DIR"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-boundary-query-mpl-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-boundary-query-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))

# One allocation for preflight and both arms; no concurrent second GPU job.
"$PYTHON_BIN" tools/preflight_boundary_query.py \
  --config configs/boundary_query.yml --control-config configs/g5_control.yml \
  --checkpoint "$CHECKPOINT" --output "$EXPERIMENT_ROOT/preflight.json"

for GROUP in boundary_query g5_control; do
  "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 \
    --master_port="$MASTER_PORT" tools/train_boundary_query.py \
    --config "configs/$GROUP.yml" --checkpoint "$CHECKPOINT" \
    --output-dir "$EXPERIMENT_ROOT/results/$GROUP" --seed 0
done
