#!/bin/bash
#SBATCH --job-name=c-broad-confirmed
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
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
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/c-broad-confirmed-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/c-broad-confirmed-cache-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
run_phase() {
 /home/zzy/.conda/envs/dfine/bin/python -B -m torch.distributed.run --standalone --nproc_per_node=8 \
  tools/train_c_broad_confirmed_pair.py \
  --config configs/query_research/g5_c_wide_evidence_full120.yml \
  --checkpoint /cluster/home/zzy/D-FINE/output/g5_wide_evidence_full120_20261209/results/best_ema.pth \
  --reference /cluster/home/zzy/D-FINE/output/g5_wide_evidence_full120_20261209/results/metrics.jsonl \
  --output "$EXPERIMENT_ROOT/results" --phase "$1"
}
run_phase signal
if /home/zzy/.conda/envs/dfine/bin/python -B - "$EXPERIMENT_ROOT/results/signal.json" <<'PY'
import json,sys
with open(sys.argv[1]) as stream:
    result=json.load(stream)
sys.exit(0 if result['passed'] else 1)
PY
then
 run_phase preflight
 run_phase train
else
 echo "Fixed256-image signal criterion not met; preflight and training skipped."
fi
