#!/bin/bash
#SBATCH --job-name=g5-content-supervision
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
: "${EXPERIMENT_ROOT:?Set the frozen experiment directory}"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
CHECKPOINT=$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$EXPERIMENT_ROOT/manifest.json")
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-content-supervision-mpl-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-content-supervision-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
for GROUP in all_losses_control normal_only; do
  SUPERVISION=all
  if [[ "$GROUP" == normal_only ]]; then SUPERVISION=normal_only; fi
  "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 \
    --master_port="$MASTER_PORT" tools/train_query_content.py \
    --config "configs/$GROUP.yml" --checkpoint "$CHECKPOINT" \
    --output-dir "$EXPERIMENT_ROOT/results/$GROUP" --seed 0 --mode frozen \
    --max-updates 300 --content-supervision "$SUPERVISION"
  MASTER_PORT=$((MASTER_PORT + 1))
done
"$PYTHON_BIN" tools/prepare_query_content_supervision_run.py compare --experiment-root "$EXPERIMENT_ROOT"
