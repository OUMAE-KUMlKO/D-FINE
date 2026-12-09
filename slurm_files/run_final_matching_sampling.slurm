#!/bin/bash
#SBATCH --job-name=g5-final-matching
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set experiment directory}"
: "${SOURCE_CHECKPOINT:?Set sampling84 EMA checkpoint}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="/tmp/g5-final-matching-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-final-matching-cache-${SLURM_JOB_ID}"
"$PYTHON_BIN" tools/probe_final_matching_sampling.py --config configs/final_matching.yml \
  --checkpoint "$SOURCE_CHECKPOINT" --output "$EXPERIMENT_ROOT/preflight.json"
"$PYTHON_BIN" - "$EXPERIMENT_ROOT/preflight.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1]))
assert p['passed'], 'Final matching preflight failed'
assert p['supervision_sets_differ'], 'No changed supervision pairs; training is unnecessary'
PY
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
"$PYTHON_BIN" -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/train_pre_reference_grad.py --config configs/final_matching.yml \
  --checkpoint "$SOURCE_CHECKPOINT" --pre-reference-grad 0 --objective final_matched_boxes \
  --output-dir "$EXPERIMENT_ROOT/results"
"$PYTHON_BIN" - "$EXPERIMENT_ROOT" <<'PY'
from pathlib import Path
import json,sys
r=Path(sys.argv[1]);assert json.loads((r/'results/status.json').read_text())['status']=='completed'
p=r/'manifest.json';m=json.loads(p.read_text());m['status']='completed'
p.write_text(json.dumps(m,indent=2)+'\n')
PY
