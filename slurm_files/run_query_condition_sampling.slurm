#!/bin/bash
#SBATCH --job-name=g5-query-conditioned-sampling
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set query-conditioned sampling experiment directory}"
: "${SOURCE_CHECKPOINT:?Set sampling epoch84 EMA checkpoint}"
: "${REFERENCE_ABLATION:?Set verified sampling epoch84 ON/OFF report}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="/tmp/g5-qcondition-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-qcondition-cache-${SLURM_JOB_ID}"
"$PYTHON_BIN" tools/probe_query_condition_sampling.py --config configs/query_condition_sampling.yml \
  --checkpoint "$SOURCE_CHECKPOINT" --output "$EXPERIMENT_ROOT/preflight.json"
"$PYTHON_BIN" - "$EXPERIMENT_ROOT/preflight.json" <<'PY'
import json,sys
assert json.load(open(sys.argv[1]))['passed'], 'Query-conditioned sampling preflight failed'
PY
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
"$PYTHON_BIN" -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/train_query_condition_sampling.py --config configs/query_condition_sampling.yml \
  --checkpoint "$SOURCE_CHECKPOINT" --reference-ablation "$REFERENCE_ABLATION" \
  --output-dir "$EXPERIMENT_ROOT/results"
for COMPONENT in model ema; do
  MASTER_PORT=$((MASTER_PORT + 1))
  "$PYTHON_BIN" -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
    tools/evaluate_query_condition_sampling.py --config configs/query_condition_sampling.yml \
    --checkpoint "$EXPERIMENT_ROOT/results/last.pth" --component "$COMPONENT" \
    --reference-ablation "$REFERENCE_ABLATION" --output "$EXPERIMENT_ROOT/final_${COMPONENT}_ablation.json"
done
"$PYTHON_BIN" - "$EXPERIMENT_ROOT" <<'PY'
from pathlib import Path
import json,sys
r=Path(sys.argv[1])
for component in ('model','ema'):
    assert json.loads((r/f'final_{component}_ablation.json').read_text())['passed']
p=r/'manifest.json';m=json.loads(p.read_text())
m.update(status='completed',final_ablation_passed=True)
p.write_text(json.dumps(m,indent=2)+'\n')
PY
