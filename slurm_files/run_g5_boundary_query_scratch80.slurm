#!/bin/bash
#SBATCH --job-name=g5-boundary-scratch80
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
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
test -f /home/zzy/projects/occ_study/D-FINE_mine/D-FINE/weight/hgnetv2/PPHGNetV2_B4_stage1.pth
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$SOURCE_DIR"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export PYTHONHASHSEED=0
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-query-scratch-mpl-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-query-scratch-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))

"$PYTHON_BIN" tools/preflight_boundary_query_scratch.py \
  --config configs/boundary_query.yml --control-config configs/g5_control.yml \
  --output "$EXPERIMENT_ROOT/preflight.json"

# Both arms share this single allocation; detector checkpoint arguments are absent.
for GROUP in boundary_query g5_control; do
  "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 \
    --master_port="$MASTER_PORT" tools/train_boundary_query_scratch.py \
    --config "configs/$GROUP.yml" --output-dir "$EXPERIMENT_ROOT/results/$GROUP" --seed 0
done
