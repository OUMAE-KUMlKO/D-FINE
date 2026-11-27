#!/bin/bash
#SBATCH --job-name=g5-first-sampling-24ep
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
: "${EXPERIMENT_ROOT:?Set the frozen sampling training directory}"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-first-sampling-training-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-first-sampling-training-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
"$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/train_query_content.py --config configs/sampling.yml \
  --checkpoint "$EXPERIMENT_ROOT/initial_sampling.pth" \
  --output-dir "$EXPERIMENT_ROOT/results/sampling" --seed 0 \
  --mode g5_pair --g5-update trainable --multi-seed-repeat --multi-seed-epochs 24 \
  --first-sampling-training --amp-init-scale 256
MASTER_PORT=$((MASTER_PORT + 1))
"$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/evaluate_boundary_first_sampling.py --config configs/sampling.yml \
  --checkpoint "$EXPERIMENT_ROOT/results/sampling/last.pth" --component ema \
  --output "$EXPERIMENT_ROOT/final_ema.json"
"$PYTHON_BIN" - "$EXPERIMENT_ROOT" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
status = json.loads((root / 'results/sampling/status.json').read_text())
diagnostics = json.loads((root / 'final_ema.json').read_text())
if status['status'] != 'completed' or not diagnostics['passed']:
    raise SystemExit('Training or final diagnostics did not complete')
path = root / 'manifest.json'
manifest = json.loads(path.read_text())
manifest.update(status='completed', completed_epochs=status['completed_epochs'],
                optimizer_updates=status['optimizer_updates'], skipped_updates=status['skipped_updates'],
                final_diagnostics_passed=True)
path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
PY
