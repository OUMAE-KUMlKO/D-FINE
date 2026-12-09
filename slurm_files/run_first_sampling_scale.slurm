#!/bin/bash
#SBATCH --job-name=g5-first-sampling-scale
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
: "${EXPERIMENT_ROOT:?Set the frozen scale experiment directory}"
: "${SOURCE_CHECKPOINT:?Set sampling epoch84 EMA checkpoint}"
: "${REFERENCE_ABLATION:?Set verified sampling epoch84 ON/OFF report}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="/tmp/g5-first-scale-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-first-scale-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
for SCALE in 0.5 1.5; do
  "$PYTHON_BIN" -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
    tools/evaluate_boundary_first_sampling.py --config configs/sampling.yml \
    --checkpoint "$SOURCE_CHECKPOINT" --component ema --sampling-scale "$SCALE" \
    --reference-ablation "$REFERENCE_ABLATION" \
    --output "$EXPERIMENT_ROOT/scale_${SCALE}/ablation.json"
  MASTER_PORT=$((MASTER_PORT + 1))
done
"$PYTHON_BIN" - "$EXPERIMENT_ROOT" <<'PY'
from pathlib import Path
import json,sys
r=Path(sys.argv[1])
for scale in ('0.5','1.5'):
    assert json.loads((r/f'scale_{scale}/ablation.json').read_text())['passed']
p=r/'manifest.json'
m=json.loads(p.read_text());m.update(status='completed',all_evaluations_passed=True)
p.write_text(json.dumps(m,indent=2)+'\n')
PY
