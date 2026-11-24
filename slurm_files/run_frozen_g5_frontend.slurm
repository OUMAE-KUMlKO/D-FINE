#!/bin/bash
#SBATCH --job-name=frozen-g5-frontend
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set the frozen experiment directory}"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
CHECKPOINT=$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$EXPERIMENT_ROOT/manifest.json")
RUN_SEED=$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["seed"])' "$EXPERIMENT_ROOT/manifest.json")
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED="$RUN_SEED"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/frozen-g5-frontend-mpl-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/frozen-g5-frontend-cache-${SLURM_JOB_ID}"
if [[ -n "${REQUIRED_ABLATION:-}" ]]; then
  "$PYTHON_BIN" tools/prepare_frozen_g5_frontend_run.py ablation-gate \
    --ablation-report "$REQUIRED_ABLATION" --output-file "$EXPERIMENT_ROOT/ablation_gate.json"
fi
"$PYTHON_BIN" tools/preflight_frozen_g5_frontend.py \
  --config configs/c_frontend_content.yml --control-config configs/c_frontend.yml \
  --checkpoint "$CHECKPOINT" --output "$EXPERIMENT_ROOT/preflight.json" --seed "$RUN_SEED"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
for GROUP in c_frontend c_frontend_content; do
  "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 \
    --master_port="$MASTER_PORT" tools/train_query_content.py \
    --config "configs/$GROUP.yml" --checkpoint "$CHECKPOINT" \
    --output-dir "$EXPERIMENT_ROOT/results/$GROUP" --seed "$RUN_SEED" \
    --mode frontend_joint --content-supervision all
  MASTER_PORT=$((MASTER_PORT + 1))
done
"$PYTHON_BIN" tools/prepare_frozen_g5_frontend_run.py compare --experiment-root "$EXPERIMENT_ROOT"
