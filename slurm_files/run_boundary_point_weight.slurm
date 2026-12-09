#!/bin/bash
#SBATCH --job-name=g5-boundary-point-weight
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
: "${EXPERIMENT_ROOT:?Set point weight experiment directory}"
: "${SOURCE_CHECKPOINT:?Set sampling epoch84 EMA checkpoint}"
: "${REFERENCE_ABLATION:?Set verified sampling84 report}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="/tmp/g5-pointweight-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-pointweight-cache-${SLURM_JOB_ID}"
"$PYTHON_BIN" tools/probe_boundary_point_weight.py --config configs/point_weight.yml \
  --checkpoint "$SOURCE_CHECKPOINT" --output "$EXPERIMENT_ROOT/preflight.json"
"$PYTHON_BIN" - "$EXPERIMENT_ROOT/preflight.json" <<'PY'
import json,sys
assert json.load(open(sys.argv[1]))['passed'], 'Boundary point-weight preflight failed'
PY
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
"$PYTHON_BIN" -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/train_boundary_point_weight.py --config configs/point_weight.yml \
  --checkpoint "$SOURCE_CHECKPOINT" --reference-ablation "$REFERENCE_ABLATION" \
  --output-dir "$EXPERIMENT_ROOT/results"
for COMPONENT in model ema; do
  MASTER_PORT=$((MASTER_PORT + 1))
  "$PYTHON_BIN" -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
    tools/evaluate_boundary_point_weight.py --config configs/point_weight.yml \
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
