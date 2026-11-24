#!/bin/bash
#SBATCH --job-name=g5-content-3seed-20ep
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=18:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set the frozen content-only experiment directory}"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-content-long-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-content-long-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
for RUN_SEED in 0 1 2; do
  export PYTHONHASHSEED="$RUN_SEED"
  CHECKPOINT=$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoints"][sys.argv[2]]["B"])' "$EXPERIMENT_ROOT/manifest.json" "$RUN_SEED")
  for MODE in g5_pair_capacity g5_pair; do
    if [[ "$MODE" == g5_pair_capacity ]]; then OUTPUT_GROUP=capacity; else OUTPUT_GROUP=results; fi
    "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 \
      --master_port="$MASTER_PORT" tools/train_query_content.py \
      --config "configs/seed${RUN_SEED}_B.yml" --checkpoint "$CHECKPOINT" \
      --output-dir "$EXPERIMENT_ROOT/$OUTPUT_GROUP/seed$RUN_SEED/B" --seed "$RUN_SEED" \
      --mode "$MODE" --g5-update trainable --multi-seed-repeat --multi-seed-epochs 20 \
      --amp-init-scale 512 --content-supervision all
    "$PYTHON_BIN" - "$EXPERIMENT_ROOT/$OUTPUT_GROUP/seed$RUN_SEED/B/status.json" "$MODE" <<'PY'
import json
import sys

status = json.load(open(sys.argv[1]))
capacity = sys.argv[2] == 'g5_pair_capacity'
updates = 2 if capacity else 8080
expected = dict(status='completed', mode=sys.argv[2], planned_epochs=20,
                optimizer_updates=updates, ema_updates=updates, skipped_updates=0,
                amp_init_scale=512, amp_growth_interval=8081,
                fixed_state_unchanged=True, g5_state_unchanged=False)
expected.update(dict(diagnostics_passed=True) if capacity else
                dict(completed_epochs=20, attempted_updates=8080))
bad = {key: status.get(key) for key, value in expected.items() if status.get(key) != value}
if bad:
    raise SystemExit(f'Content-only protocol failed: {bad}')
PY
    MASTER_PORT=$((MASTER_PORT + 1))
  done
done
