#!/bin/bash
#SBATCH --job-name=g5-content2-lr01-120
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
: "${EXPERIMENT_ROOT:?}"
: "${SOURCE_RUN:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="/tmp/g5-content2-continue-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-content2-continue-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
cd "$EXPERIMENT_ROOT/source"
"$PYTHON_BIN" -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/continue_query_boundary_content_two_layer.py --config configs/sampling.yml \
  --source-run "$SOURCE_RUN" --output-dir "$EXPERIMENT_ROOT/results" --end-epoch 120 --lr-factor 0.1
"$PYTHON_BIN" - "$EXPERIMENT_ROOT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
status = json.loads((root/'results/status.json').read_text())
assert status['status'] == 'completed' and status['completed_epochs'] == 120
assert status['continued_epochs'] == 34
path = root/'manifest.json'
data = json.loads(path.read_text())
data.update(status='completed', initial_validation_passed=True)
path.write_text(json.dumps(data, indent=2)+'\n')
PY
