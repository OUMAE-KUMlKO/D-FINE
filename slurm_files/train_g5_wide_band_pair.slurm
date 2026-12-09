#!/bin/bash
#SBATCH --job-name=g5-wide-pair2
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:55:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/g5-wide-pair-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-wide-pair-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
cd "$EXPERIMENT_ROOT/source"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv > "$EXPERIMENT_ROOT/hardware.csv"
for phase in preflight train; do
 "$PYTHON_BIN" -B -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/train_g5_wide_band_pair.py --phase "$phase" \
  --config configs/query_research/g5_c_single_content_ap3046.yml \
  --checkpoint /cluster/home/zzy/D-FINE/desired_results/visdrone_g5_shared_ap30.3292_20261209/training/best_ema.pth \
  --reference-accuracy "$EXPERIMENT_ROOT/reference.json" \
  --output-dir "$EXPERIMENT_ROOT/results" --epochs 2 --decoder-lr 5e-6 --g5-lr 5e-5
done
