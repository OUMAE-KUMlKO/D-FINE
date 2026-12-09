#!/bin/bash
#SBATCH --job-name=g5-wide-edge
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:10:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?}"
: "${ADAPTED_CHECKPOINT:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/g5-wide-edge-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
for phase in probe benchmark; do
 "$PYTHON_BIN" -B tools/evaluate_g5_wide_edge_buckets.py \
  --model-spec "$EXPERIMENT_ROOT/model_spec.json" --checkpoint "$ADAPTED_CHECKPOINT" \
  --phase "$phase" --output "$EXPERIMENT_ROOT/${phase}.json"
 if [[ "$phase" == probe ]]; then
  if ! "$PYTHON_BIN" -B - "$EXPERIMENT_ROOT/probe.json" <<'PY'
import json, sys
j=json.load(open(sys.argv[1]))
before=sum(row['work']['wide_2px']['padded_points'] for row in j['images'])
after=sum(row['work']['edge_2px']['padded_points'] for row in j['images'])
sys.exit(0 if j['passed'] and after < before else 1)
PY
  then exit 0; fi
 fi
done
if "$PYTHON_BIN" -B - "$EXPERIMENT_ROOT/benchmark.json" <<'PY'
import json, sys
j=json.load(open(sys.argv[1]))
sys.exit(0 if j['passed'] and j['latency_improvement_pct'] > .5 else 1)
PY
then
 "$PYTHON_BIN" -B tools/evaluate_g5_wide_edge_buckets.py \
  --model-spec "$EXPERIMENT_ROOT/model_spec.json" --checkpoint "$ADAPTED_CHECKPOINT" \
  --phase evaluate --output "$EXPERIMENT_ROOT/evaluate.json"
fi
