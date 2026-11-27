#!/bin/bash
#SBATCH --job-name=g5-query-continue40
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=24:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set the frozen continuation directory}"
: "${TRAINING_ROOT:?Set the completed full80 training directory}"
: "${REFERENCE_ROOT:?Set the verified epoch80 raw/EMA evaluation directory}"
: "${VARIANT:?Set sampling or v256}"
case "$VARIANT" in sampling|v256) ;; *) exit 2 ;; esac
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
GROUP_ROOT="$EXPERIMENT_ROOT/$VARIANT"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-continue40-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-continue40-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
"$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/continue_query_full80.py --config "configs/$VARIANT.yml" \
  --checkpoint "$TRAINING_ROOT/$VARIANT/results/best_stg2.pth" \
  --reference-ema "$REFERENCE_ROOT/$VARIANT/ema_ablation.json" \
  --reference-raw "$REFERENCE_ROOT/$VARIANT/raw_ablation.json" \
  --variant "$VARIANT" --output-dir "$GROUP_ROOT/results"
for COMPONENT in ema model; do
  MASTER_PORT=$((MASTER_PORT + 1))
  if [[ "$VARIANT" == sampling ]]; then
    "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_port="$MASTER_PORT" \
      tools/evaluate_boundary_first_sampling.py --config "configs/$VARIANT.yml" \
      --checkpoint "$GROUP_ROOT/results/last.pth" --component "$COMPONENT" \
      --output "$GROUP_ROOT/final_${COMPONENT}_ablation.json"
  else
    "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_port="$MASTER_PORT" \
      tools/evaluate_query_content_ablation.py --config "configs/$VARIANT.yml" \
      --checkpoint "$GROUP_ROOT/results/last.pth" --component "$COMPONENT" \
      --attention-diagnostics --output "$GROUP_ROOT/final_${COMPONENT}_ablation.json"
  fi
done
"$PYTHON_BIN" - "$GROUP_ROOT" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
for component in ('ema', 'model'):
    report = json.loads((root/f'final_{component}_ablation.json').read_text())
    assert report['passed'], f'{component} final ON/OFF failed'
    assert report['checkpoint_load']['epoch'] == 119
(root/'completion.json').write_text(json.dumps(dict(
    status='completed', completed_epochs=120, continued_epochs=40,
    final_ema_ablation_passed=True, final_raw_ablation_passed=True), indent=2)+'\n')
PY
