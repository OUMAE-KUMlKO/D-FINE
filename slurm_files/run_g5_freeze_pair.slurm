#!/bin/bash
#SBATCH --job-name=g5-content-freeze-pair
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:30:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set the frozen same-B paired experiment directory}"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
CHECKPOINT=$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$EXPERIMENT_ROOT/manifest.json")
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=2
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-freeze-pair-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-freeze-pair-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
# Both two-step capacity/state checks must pass before either one-epoch run.
for MODE in g5_pair_capacity g5_pair; do
  if [[ "$MODE" == g5_pair_capacity ]]; then OUTPUT_GROUP=capacity; else OUTPUT_GROUP=results; fi
  for GROUP in frozen trainable; do
    "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 \
      --master_port="$MASTER_PORT" tools/train_query_content.py \
      --config "configs/$GROUP.yml" --checkpoint "$CHECKPOINT" \
      --output-dir "$EXPERIMENT_ROOT/$OUTPUT_GROUP/$GROUP" --seed 2 \
      --mode "$MODE" --g5-update "$GROUP" --amp-init-scale 512 --content-supervision all
    MASTER_PORT=$((MASTER_PORT + 1))
  done
done
for GROUP in frozen trainable; do
  "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 \
    --master_port="$MASTER_PORT" tools/evaluate_query_content_ablation.py \
    --config "configs/$GROUP.yml" --checkpoint "$EXPERIMENT_ROOT/results/$GROUP/last.pth" \
    --output "$EXPERIMENT_ROOT/ablation/$GROUP.json"
  MASTER_PORT=$((MASTER_PORT + 1))
done
"$PYTHON_BIN" tools/prepare_g5_freeze_pair.py compare --experiment-root "$EXPERIMENT_ROOT"
