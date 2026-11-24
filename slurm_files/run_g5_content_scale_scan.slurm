#!/bin/bash
#SBATCH --job-name=g5-content-scale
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
: "${EXPERIMENT_ROOT:?Set the frozen content-scale experiment directory}"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-content-scale-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
for RUN_SEED in ${RUN_SEEDS:-0 1}; do
  export PYTHONHASHSEED="$RUN_SEED"
  CHECKPOINT=$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoints"][sys.argv[2]])' "$EXPERIMENT_ROOT/manifest.json" "$RUN_SEED")
  EVAL_ARGS=(--config "configs/seed${RUN_SEED}.yml" --checkpoint "$CHECKPOINT"
             --seed "$RUN_SEED" --output "$EXPERIMENT_ROOT/seed${RUN_SEED}.json")
  if [[ "$RUN_SEED" == 0 ]]; then
    EVAL_ARGS+=(--reference-ablation /home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_content_ablation_22335_20261120/ablation.json)
  fi
  "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 \
    --master_port="$MASTER_PORT" tools/evaluate_query_content_scale.py \
    "${EVAL_ARGS[@]}"
  MASTER_PORT=$((MASTER_PORT + 1))
done
