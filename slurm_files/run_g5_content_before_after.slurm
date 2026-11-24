#!/bin/bash
#SBATCH --job-name=g5-content-before-after
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:20:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set the frozen before-after ablation directory}"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-content-before-after-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
for STAGE in before after; do
  CHECKPOINT=$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoints"][sys.argv[2]])' "$EXPERIMENT_ROOT/manifest.json" "$STAGE")
  "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 \
    --master_port="$MASTER_PORT" tools/evaluate_query_content_ablation.py \
    --config configs/c_frontend_content.yml --checkpoint "$CHECKPOINT" \
    --output "$EXPERIMENT_ROOT/$STAGE.json"
  MASTER_PORT=$((MASTER_PORT + 1))
done
