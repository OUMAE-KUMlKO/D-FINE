#!/bin/bash
#SBATCH --job-name=g5-final-only-plus40
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=36:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set continuation root}"
: "${SOURCE_RUN:?Set original23404 root}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="/tmp/g5-final-plus40-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-final-plus40-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
RESUME_ARGS=()
if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then
  RESUME_ARGS=(--resume-checkpoint "$RESUME_CHECKPOINT")
fi
"$PYTHON_BIN" -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/continue_final_only_sampling.py --config configs/sampling.yml \
  --source-run "$SOURCE_RUN" --output-dir "$EXPERIMENT_ROOT/results" "${RESUME_ARGS[@]}"
"$PYTHON_BIN" - "$EXPERIMENT_ROOT" <<'PY'
from pathlib import Path
import json,sys
root=Path(sys.argv[1]);s=json.loads((root/'results/status.json').read_text())
assert s['status']=='completed' and s['continued_epochs']==40
p=root/'manifest.json';d=json.loads(p.read_text());d.update(status='completed',actual_completed_epochs=s['completed_epochs']);p.write_text(json.dumps(d,indent=2)+'\n')
PY
