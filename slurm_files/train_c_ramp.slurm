#!/bin/bash
#SBATCH --job-name=c-ramp
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:20:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/c-ramp-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/c-ramp-cache-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
for phase in preflight train; do
/home/zzy/.conda/envs/dfine/bin/python -B -m torch.distributed.run --standalone --nproc_per_node=8 \
 tools/train_c_ramp.py --phase "$phase" \
 --config configs/query_research/g5_c_wide_evidence_full120.yml \
 --weights /cluster/home/zzy/D-FINE/desired_results/visdrone_g5_shared_ap30.3292_20261209/training/best_ema.pth \
 --output "$EXPERIMENT_ROOT/results"
done
