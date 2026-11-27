#!/bin/bash
#SBATCH --job-name=g5-attention-v256-onoff
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:25:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set the frozen attention ablation directory}"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-attention-ablation-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-attention-ablation-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
CHECKPOINT=$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$EXPERIMENT_ROOT/manifest.json")
"$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/evaluate_query_content_ablation.py --config configs/attention.yml --checkpoint "$CHECKPOINT" \
  --output "$EXPERIMENT_ROOT/ablation.json" --attention-diagnostics
MASTER_PORT=$((MASTER_PORT + 1))
"$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/diagnose_query_content_geometry.py --config configs/attention.yml --checkpoint "$CHECKPOINT" \
  --reference-ablation "$EXPERIMENT_ROOT/ablation.json" --output "$EXPERIMENT_ROOT/geometry.json"
