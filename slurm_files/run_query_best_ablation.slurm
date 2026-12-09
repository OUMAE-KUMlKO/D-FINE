#!/bin/bash
#SBATCH --job-name=g5-best-query-onoff
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set best-weight evaluation root}"
: "${TRAINING_ROOT:?Set completed continuation root}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="/tmp/g5-best-onoff-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-best-onoff-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
"$PYTHON_BIN" -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/evaluate_boundary_first_sampling.py --config configs/sampling.yml \
  --checkpoint "$TRAINING_ROOT/sampling/results/best.pth" --component ema \
  --output "$EXPERIMENT_ROOT/sampling/ablation.json"
MASTER_PORT=$((MASTER_PORT + 1))
"$PYTHON_BIN" -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/evaluate_query_content_ablation.py --config configs/v256.yml \
  --checkpoint "$TRAINING_ROOT/v256/results/best.pth" --component ema --attention-diagnostics \
  --output "$EXPERIMENT_ROOT/v256/ablation.json"
MASTER_PORT=$((MASTER_PORT + 1))
"$PYTHON_BIN" -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/diagnose_query_content_geometry.py --config configs/v256.yml \
  --checkpoint "$TRAINING_ROOT/v256/results/best.pth" \
  --reference-ablation "$EXPERIMENT_ROOT/v256/ablation.json" \
  --output "$EXPERIMENT_ROOT/v256/geometry.json"
"$PYTHON_BIN" - "$EXPERIMENT_ROOT" <<'PY'
from pathlib import Path
import json
import sys
root=Path(sys.argv[1])
for path in ('sampling/ablation.json','v256/ablation.json','v256/geometry.json'):
    assert json.loads((root/path).read_text())['passed'], path
p=root/'manifest.json';d=json.loads(p.read_text());d.update(status='completed',all_evaluations_passed=True);p.write_text(json.dumps(d,indent=2)+'\n')
PY
