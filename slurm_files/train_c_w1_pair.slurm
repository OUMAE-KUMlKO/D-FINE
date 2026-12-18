#!/bin/bash
#SBATCH --job-name=c-w1-admission
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:40:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/c-w1-admission-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/c-w1-admission-cache-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
for phase in preflight train; do
/home/zzy/.conda/envs/dfine/bin/python -B -m torch.distributed.run --standalone --nproc_per_node=8 \
 tools/train_c_w1_pair.py --phase "$phase" \
 --config configs/query_research/g5_c_wide_evidence_full120.yml \
 --weights /cluster/home/zzy/D-FINE/output/g5_wide_band_pair2_calibrated_20261209/results/wide \
 --output "$EXPERIMENT_ROOT/results"
done
