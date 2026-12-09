#!/bin/bash
#SBATCH --job-name=g5-cache-pair3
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
: "${EXPERIMENT_ROOT:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/g5-cache-pair-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-cache-pair-xdg-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
cd "$EXPERIMENT_ROOT/source"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv > "$EXPERIMENT_ROOT/hardware.csv"
# A previously passed preflight may be copied into a clean retry directory.
PHASES=(preflight train)
if [[ -f "$EXPERIMENT_ROOT/results/preflight.json" ]]; then PHASES=(train); fi
# Separate torchrun processes discard every disposable preflight update and RNG state.
for phase in "${PHASES[@]}"; do
  "$PYTHON_BIN" -B -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
    tools/train_g5_cache_adaptation_pair.py --phase "$phase" \
    --config configs/query_research/g5_c_single_content_ap3046.yml \
    --checkpoint /cluster/home/zzy/D-FINE/output/g5_query_boundary_content_extend120_20261203/results/best_ema.pth \
    --reference-accuracy "$EXPERIMENT_ROOT/reference.json" \
    --output-dir "$EXPERIMENT_ROOT/results"
done
