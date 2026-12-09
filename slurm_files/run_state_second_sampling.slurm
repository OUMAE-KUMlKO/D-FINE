#!/bin/bash
#SBATCH --job-name=g5-state-second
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
: "${SOURCE_CHECKPOINT:?Set 23181 AP30.303356 best_raw checkpoint}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="/tmp/g5-state-second-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-state-second-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
"$PYTHON_BIN" -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/train_state_second_sampling.py --config configs/state_second.yml \
  --checkpoint "$SOURCE_CHECKPOINT" --output-dir "$EXPERIMENT_ROOT/results"
"$PYTHON_BIN" - "$EXPERIMENT_ROOT" <<'PY'
from pathlib import Path
import json,sys
root=Path(sys.argv[1])
status=json.loads((root/'results/status.json').read_text())
assert status['status']=='completed' and status['optimizer_updates']==404 and status['skipped_updates']==0
for name in ('raw_ablation','ema_ablation'):
    assert json.loads((root/'results'/f'{name}.json').read_text())['passed']
path=root/'manifest.json';manifest=json.loads(path.read_text())
manifest.update(status='completed',final_ablation_passed=True)
path.write_text(json.dumps(manifest,indent=2)+'\n')
PY
