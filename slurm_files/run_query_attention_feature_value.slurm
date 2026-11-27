#!/bin/bash
#SBATCH --job-name=g5-attention-feature-v-10ep
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set the frozen feature-V experiment directory}"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-feature-v-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-feature-v-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
"$PYTHON_BIN" tools/probe_query_attention.py --mode preflight --experiment-root "$EXPERIMENT_ROOT"
"$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/probe_query_attention.py --mode evaluate --experiment-root "$EXPERIMENT_ROOT"
"$PYTHON_BIN" tools/prepare_query_attention_feature_value.py --stage materialize --output-dir "$EXPERIMENT_ROOT"
for MODE in g5_pair_capacity g5_pair; do
  if [[ "$MODE" == g5_pair_capacity ]]; then OUTPUT_GROUP=capacity; else OUTPUT_GROUP=results; fi
  MASTER_PORT=$((MASTER_PORT + 1))
  "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_port="$MASTER_PORT" \
    tools/train_query_content.py --config configs/attention.yml \
    --checkpoint "$EXPERIMENT_ROOT/initial_attention.pth" \
    --output-dir "$EXPERIMENT_ROOT/$OUTPUT_GROUP/attention" --seed 0 \
    --mode "$MODE" --g5-update trainable --multi-seed-repeat --multi-seed-epochs 10 \
    --amp-init-scale 256 --content-supervision all
  if [[ "$MODE" == g5_pair_capacity ]]; then
    "$PYTHON_BIN" - "$EXPERIMENT_ROOT/capacity/attention/status.json" "$EXPERIMENT_ROOT/manifest.json" <<'PY'
import json
import sys
status = json.load(open(sys.argv[1]))
expected = dict(status='completed', capacity_steps=2, optimizer_updates=2, ema_updates=2,
                skipped_updates=0, diagnostics_passed=True, planned_epochs=10,
                content_attention=True, content_attention_value_source='feature', amp_growth_interval=4041,
                content_attention_fixed_mass=json.load(open(sys.argv[2])).get('attention_fixed_mass'))
bad = {key: status.get(key) for key, value in expected.items() if status.get(key) != value}
if bad:
    raise SystemExit(f'Feature-V capacity failed: {bad}')
PY
  fi
done
RUN_DIAGNOSTICS=$("$PYTHON_BIN" -c 'import json,sys; print(int(json.load(open(sys.argv[1])).get("final_diagnostics", False)))' "$EXPERIMENT_ROOT/manifest.json")
if [[ "$RUN_DIAGNOSTICS" == 1 ]]; then
  MASTER_PORT=$((MASTER_PORT + 1))
  "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_port="$MASTER_PORT" \
    tools/evaluate_query_content_ablation.py --config configs/attention.yml \
    --checkpoint "$EXPERIMENT_ROOT/results/attention/last.pth" \
    --output "$EXPERIMENT_ROOT/final_ablation.json" --attention-diagnostics
  MASTER_PORT=$((MASTER_PORT + 1))
  "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_port="$MASTER_PORT" \
    tools/diagnose_query_content_geometry.py --config configs/attention.yml \
    --checkpoint "$EXPERIMENT_ROOT/results/attention/last.pth" \
    --reference-ablation "$EXPERIMENT_ROOT/final_ablation.json" --output "$EXPERIMENT_ROOT/final_geometry.json"
fi
"$PYTHON_BIN" tools/prepare_query_attention_feature_value.py --stage summarize --output-dir "$EXPERIMENT_ROOT"
