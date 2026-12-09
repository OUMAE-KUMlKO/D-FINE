#!/bin/bash
#SBATCH --job-name=g5-content-extend120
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
export MPLCONFIGDIR="/tmp/g5-content-extend-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-content-extend-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
cd "$EXPERIMENT_ROOT/source"
run_distributed() {
  "$PYTHON_BIN" -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" "$@"
}
run_distributed tools/continue_query_boundary_content.py --config configs/sampling.yml \
  --source-run "$SOURCE_RUN" --output-dir "$EXPERIMENT_ROOT/results" --end-epoch 120
for COMPONENT in ema model; do
  run_distributed tools/train_query_boundary_content_full80.py --config configs/sampling.yml \
    --initialization "$SOURCE_RUN/initialization.pth" --phase evaluate --expected-epochs 120 \
    --checkpoint "$EXPERIMENT_ROOT/results/last.pth" --component "$COMPONENT" \
    --output-dir "$EXPERIMENT_ROOT/final_content_ablation_${COMPONENT}.json"
done
"$PYTHON_BIN" - "$EXPERIMENT_ROOT" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
status=json.loads((root/'results/status.json').read_text())
assert status['status']=='completed' and status['completed_epochs']==120
for component in ('ema','model'):
    assert json.loads((root/f'final_content_ablation_{component}.json').read_text())['passed']
path=root/'manifest.json';data=json.loads(path.read_text());data.update(status='completed')
path.write_text(json.dumps(data,indent=2)+'\n')
PY
