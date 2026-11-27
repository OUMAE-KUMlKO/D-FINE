#!/bin/bash
#SBATCH --job-name=g5-first-sampling-120
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:45:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set the frozen sampling experiment directory}"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
C_CHECKPOINT=/cluster/home/zzy/D-FINE/desired_results/visdroen_g5_queryselection/results/c_boundary_score/best.pth
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-first-sampling-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-first-sampling-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
"$PYTHON_BIN" tools/probe_boundary_first_sampling.py --config configs/sampling.yml \
  --checkpoint "$C_CHECKPOINT" --output "$EXPERIMENT_ROOT/preflight.json"
"$PYTHON_BIN" - "$EXPERIMENT_ROOT/preflight.json" <<'PY'
import json
import sys
if json.load(open(sys.argv[1])).get('passed') is not True:
    raise SystemExit('Sampling initialization/gradient preflight did not pass')
PY
"$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/train_query_content.py --config configs/sampling.yml \
  --checkpoint "$EXPERIMENT_ROOT/initial_sampling.pth" \
  --output-dir "$EXPERIMENT_ROOT/results/sampling" --seed 0 \
  --mode joint_probe --first-sampling-probe --probe-steps 120 --amp-init-scale 256
for COMPONENT in model ema; do
  MASTER_PORT=$((MASTER_PORT + 1))
  "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_port="$MASTER_PORT" \
    tools/evaluate_boundary_first_sampling.py --config configs/sampling.yml \
    --checkpoint "$EXPERIMENT_ROOT/results/sampling/last.pth" --component "$COMPONENT" \
    --output "$EXPERIMENT_ROOT/final_${COMPONENT}.json"
done
