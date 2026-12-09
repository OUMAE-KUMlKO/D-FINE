#!/bin/bash
#SBATCH --job-name=g5-cache-diagnostic
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:45:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/g5-cache-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-cache-xdg-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
cd "$EXPERIMENT_ROOT/source"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv > "$EXPERIMENT_ROOT/hardware.csv"
"$PYTHON_BIN" -B -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/evaluate_g5_cache_diagnostic.py --phase evaluate \
  --model-spec "$EXPERIMENT_ROOT/model_spec.json" --reference "$EXPERIMENT_ROOT/reference.json" \
  --output-dir "$EXPERIMENT_ROOT/results"
"$PYTHON_BIN" -B tools/evaluate_g5_cache_diagnostic.py --phase benchmark \
  --model-spec "$EXPERIMENT_ROOT/model_spec.json" --reference "$EXPERIMENT_ROOT/reference.json" \
  --output-dir "$EXPERIMENT_ROOT/results"
"$PYTHON_BIN" -B - "$EXPERIMENT_ROOT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
accuracy = json.loads((root/'results/accuracy.json').read_text())
timing = json.loads((root/'results/timing.json').read_text())
assert accuracy['passed'] and timing['passed']
summary = dict(passed=True, accuracy=accuracy, timing=timing)
(root/'results/summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
manifest = json.loads((root/'manifest.json').read_text())
manifest['status'] = 'completed'
(root/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
PY
