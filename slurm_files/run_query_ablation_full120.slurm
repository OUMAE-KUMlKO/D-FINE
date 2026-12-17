#!/bin/bash
#SBATCH --job-name=query-ablation120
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
case "${QUERY_VARIANT:?}" in
  cq|q) CONFIG="configs/query_research/${QUERY_VARIANT}_only_full120.yml" ;;
  *) echo "QUERY_VARIANT must be cq or q" >&2; exit 2 ;;
esac
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/query-ablation120-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/query-ablation120-xdg-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
cd "$EXPERIMENT_ROOT/source"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv > "$EXPERIMENT_ROOT/hardware.csv"
run_distributed() {
  "$PYTHON_BIN" -B -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" "$@"
}
run_distributed tools/train_query_ablation_full120.py \
  --config "$CONFIG" --variant "$QUERY_VARIANT" \
  --initialization "$INITIALIZATION" --output-dir "$EXPERIMENT_ROOT" --phase preflight
run_distributed tools/train_query_ablation_full120.py \
  --config "$CONFIG" --variant "$QUERY_VARIANT" \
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
