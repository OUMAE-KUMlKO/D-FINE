#!/bin/bash
#SBATCH --job-name=g5-c-content-3seed-3ep
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=05:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set the frozen three-seed experiment directory}"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-multiseed-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-multiseed-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
for RUN_SEED in 0 1 2; do
  export PYTHONHASHSEED="$RUN_SEED"
  for MODE in g5_pair_capacity g5_pair; do
    if [[ "$MODE" == g5_pair_capacity ]]; then OUTPUT_GROUP=capacity; else OUTPUT_GROUP=results; fi
    for GROUP in C B; do
      CHECKPOINT=$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoints"][sys.argv[2]][sys.argv[3]])' "$EXPERIMENT_ROOT/manifest.json" "$RUN_SEED" "$GROUP")
      EXTRA_ARGS=(--content-supervision all)
      if [[ "$GROUP" == C ]]; then EXTRA_ARGS+=(--score-only-control); fi
      "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 \
        --master_port="$MASTER_PORT" tools/train_query_content.py \
        --config "configs/seed${RUN_SEED}_${GROUP}.yml" --checkpoint "$CHECKPOINT" \
        --output-dir "$EXPERIMENT_ROOT/$OUTPUT_GROUP/seed$RUN_SEED/$GROUP" --seed "$RUN_SEED" \
        --mode "$MODE" --g5-update trainable --multi-seed-repeat --amp-init-scale 512 \
        "${EXTRA_ARGS[@]}"
      MASTER_PORT=$((MASTER_PORT + 1))
    done
  done
  "$PYTHON_BIN" tools/prepare_g5_multiseed.py compare --experiment-root "$EXPERIMENT_ROOT" --seed "$RUN_SEED"
done
"$PYTHON_BIN" tools/prepare_g5_multiseed.py summarize --experiment-root "$EXPERIMENT_ROOT"
