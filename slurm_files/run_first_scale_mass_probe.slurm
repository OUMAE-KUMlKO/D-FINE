#!/bin/bash
#SBATCH --job-name=g5-first-scale-mass-probe
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set diagnostic directory}"
: "${SOURCE_CHECKPOINT:?Set sampling epoch84 EMA checkpoint}"
: "${REFERENCE_ABLATION:?Set verified sampling84 report}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="/tmp/g5-scale-mass-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-scale-mass-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
"$PYTHON_BIN" -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/evaluate_first_scale_mass.py --config configs/scale_mass.yml \
  --checkpoint "$SOURCE_CHECKPOINT" --reference-ablation "$REFERENCE_ABLATION" \
  --output "$EXPERIMENT_ROOT/diagnostic.json"
"$PYTHON_BIN" - "$EXPERIMENT_ROOT" <<'PY'
from pathlib import Path
import json,sys
r=Path(sys.argv[1])
assert json.loads((r/'diagnostic.json').read_text())['passed']
p=r/'manifest.json';m=json.loads(p.read_text());m['status']='completed'
p.write_text(json.dumps(m,indent=2)+'\n')
PY
