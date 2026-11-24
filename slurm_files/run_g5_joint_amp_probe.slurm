#!/bin/bash
#SBATCH --job-name=g5-joint-amp-probe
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
: "${EXPERIMENT_ROOT:?Set the frozen short AMP diagnostic directory}"
AMP_INITIAL_SCALE=${AMP_INITIAL_SCALE:-1024}
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
RUN_SEED=$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["seed"])' "$EXPERIMENT_ROOT/manifest.json")
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED="$RUN_SEED"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-joint-amp-probe-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-joint-amp-probe-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
for GROUP in c_frontend c_frontend_content; do
  CHECKPOINT=$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoints"][sys.argv[2]])' "$EXPERIMENT_ROOT/manifest.json" "$GROUP")
  "$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 \
    --master_port="$MASTER_PORT" tools/train_query_content.py \
    --config "configs/$GROUP.yml" --checkpoint "$CHECKPOINT" \
    --output-dir "$EXPERIMENT_ROOT/scale$AMP_INITIAL_SCALE/$GROUP" --seed "$RUN_SEED" \
    --mode joint_probe --content-supervision all --probe-steps 120 \
    --amp-init-scale "$AMP_INITIAL_SCALE"
  MASTER_PORT=$((MASTER_PORT + 1))
done
