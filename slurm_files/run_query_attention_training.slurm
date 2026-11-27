#!/bin/bash
#SBATCH --job-name=g5-attention-pair-24ep
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=14:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set the frozen 24-epoch attention experiment directory}"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-attention-long-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-attention-long-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
for MODE in g5_pair_capacity g5_pair; do
  if [[ "$MODE" == g5_pair_capacity ]]; then OUTPUT_GROUP=capacity; else OUTPUT_GROUP=results; fi
  for GROUP in attention C; do
    CHECKPOINT=$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoints"][sys.argv[2]])' "$EXPERIMENT_ROOT/manifest.json" "$GROUP")
    COMMAND=("$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8
      --master_port="$MASTER_PORT" tools/train_query_content.py
      --config "configs/$GROUP.yml" --checkpoint "$CHECKPOINT"
      --output-dir "$EXPERIMENT_ROOT/$OUTPUT_GROUP/$GROUP" --seed 0
      --mode "$MODE" --g5-update trainable --multi-seed-repeat --multi-seed-epochs 24
      --amp-init-scale 256 --content-supervision all)
    if [[ "$GROUP" == C ]]; then COMMAND+=(--score-only-control); fi
    "${COMMAND[@]}"
    if [[ "$MODE" == g5_pair_capacity ]]; then
      "$PYTHON_BIN" - "$EXPERIMENT_ROOT/capacity/$GROUP/status.json" "$GROUP" <<'PY'
import json
import sys

status = json.load(open(sys.argv[1]))
expected = dict(status='completed', mode='g5_pair_capacity', planned_epochs=24,
                optimizer_updates=2, ema_updates=2, skipped_updates=0, capacity_steps=2,
                diagnostics_passed=True, total_batch_size=16, training_scale=800,
                amp_init_scale=256, amp_growth_interval=9697,
                fixed_state_unchanged=True, g5_state_unchanged=False,
                content_attention=sys.argv[2] == 'attention')
bad = {key: status.get(key) for key, value in expected.items() if status.get(key) != value}
if bad:
    raise SystemExit(f'Attention pair capacity failed: {bad}')
PY
    fi
    MASTER_PORT=$((MASTER_PORT + 1))
  done
done
"$PYTHON_BIN" tools/compare_query_attention_training.py --experiment-root "$EXPERIMENT_ROOT"
