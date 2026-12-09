#!/bin/bash
#SBATCH --job-name=g5-stage-score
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
: "${SOURCE_CHECKPOINT:?Set sampling84 EMA checkpoint}"
: "${LONG_RESULTS:?Set completed 23181 results directory}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="/tmp/g5-stage-score-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-stage-score-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
"$PYTHON_BIN" -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/diagnose_final_sampling_long.py --config configs/diagnostic.yml \
  --source-checkpoint "$SOURCE_CHECKPOINT" --best-checkpoint "$LONG_RESULTS/best_raw.pth" \
  --last-checkpoint "$LONG_RESULTS/last.pth" --output "$EXPERIMENT_ROOT/report.json"
"$PYTHON_BIN" - "$EXPERIMENT_ROOT" <<'PY'
from pathlib import Path
import json,sys
r=Path(sys.argv[1]); assert json.loads((r/'report.json').read_text())['passed']
p=r/'manifest.json';m=json.loads(p.read_text());m['status']='completed'
p.write_text(json.dumps(m,indent=2)+'\n')
PY
