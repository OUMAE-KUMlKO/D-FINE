#!/bin/bash
#SBATCH --job-name=g5-shared-evidence120
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=48:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?}"
: "${INITIALIZATION:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/g5-shared120-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-shared120-xdg-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
cd "$EXPERIMENT_ROOT/source"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv > "$EXPERIMENT_ROOT/hardware.csv"
run_distributed() {
  "$PYTHON_BIN" -B -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" "$@"
}
run_distributed tools/train_g5_shared_evidence_full120.py \
  --config configs/query_research/g5_c_shared_evidence_full120.yml \
  --initialization "$INITIALIZATION" --output-dir "$EXPERIMENT_ROOT" --phase preflight
run_distributed tools/train_g5_shared_evidence_full120.py \
  --config configs/query_research/g5_c_shared_evidence_full120.yml \
  --initialization "$INITIALIZATION" --output-dir "$EXPERIMENT_ROOT/results" --phase train
"$PYTHON_BIN" -B - "$EXPERIMENT_ROOT" <<'PY'
import json, sys
from pathlib import Path
root=Path(sys.argv[1])
status=json.loads((root/'results/status.json').read_text())
assert status['status']=='completed' and status['completed_epochs']==120
path=root/'manifest.json'
manifest=json.loads(path.read_text());manifest['status']='completed'
path.write_text(json.dumps(manifest,indent=2)+'\n')
PY
