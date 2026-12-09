#!/bin/bash
#SBATCH --job-name=g5-cache-timing-check
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:15:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/g5-cache-recheck-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-cache-recheck-xdg-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
for MODE in shared_evidence fixed_grid baseline; do
  /home/zzy/.conda/envs/dfine/bin/python -B - "$EXPERIMENT_ROOT" "$MODE" <<'PY'
from argparse import Namespace
from pathlib import Path
import sys
from tools import evaluate_g5_cache_diagnostic as diagnostic
root, mode = Path(sys.argv[1]), sys.argv[2]
diagnostic.MODES = (mode,)
diagnostic.run_benchmark(Namespace(model_spec=str(root/'model_spec.json'),
    output_dir=str(root/'timing_recheck'/mode)))
PY
done
