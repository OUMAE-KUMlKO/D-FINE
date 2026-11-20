#!/bin/bash
#SBATCH --job-name=g5-c-query-content
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --no-requeue

set -euo pipefail
: "${EXPERIMENT_ROOT:?Set the frozen experiment directory}"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
CHECKPOINT=$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$EXPERIMENT_ROOT/manifest.json")
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-query-content-mpl-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-query-content-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))

"$PYTHON_BIN" tools/preflight_query_content.py \
  --config configs/query_content.yml --control-config configs/c_control.yml \
  --checkpoint "$CHECKPOINT" --output "$EXPERIMENT_ROOT/preflight.json"

"$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 \
  --master_port="$MASTER_PORT" tools/train_query_content.py \
  --config configs/query_content.yml --checkpoint "$CHECKPOINT" \
  --output-dir "$EXPERIMENT_ROOT/results/capacity" --seed 0 --mode capacity
MASTER_PORT=$((MASTER_PORT + 1))

"$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 \
  --master_port="$MASTER_PORT" tools/train_query_content.py \
  --config configs/query_content.yml --checkpoint "$CHECKPOINT" \
  --output-dir "$EXPERIMENT_ROOT/results/frozen_probe" --seed 0 --mode frozen --max-updates 300

GATE_STATUS=0
"$PYTHON_BIN" tools/prepare_query_content_run.py gate --experiment-root "$EXPERIMENT_ROOT" || GATE_STATUS=$?
if [[ "$GATE_STATUS" == 3 ]]; then
  echo "Frozen probe has insufficient validation trend; paired continuation was not started."
  exit 0
elif [[ "$GATE_STATUS" != 0 ]]; then
  exit "$GATE_STATUS"
fi

# Both paired groups start independently from C, never from the frozen probe.
for GROUP in c_control query_content; do
  MASTER_PORT=$((MASTER_PORT + 1))
  "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 \
    --master_port="$MASTER_PORT" tools/train_query_content.py \
    --config "configs/$GROUP.yml" --checkpoint "$CHECKPOINT" \
    --output-dir "$EXPERIMENT_ROOT/results/$GROUP" --seed 0 --mode paired
done
"$PYTHON_BIN" tools/prepare_query_content_run.py compare --experiment-root "$EXPERIMENT_ROOT"
