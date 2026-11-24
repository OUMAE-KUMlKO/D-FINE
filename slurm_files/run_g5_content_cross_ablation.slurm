#!/bin/bash
#SBATCH --job-name=g5-content-cross
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:15:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set the frozen cross-ablation experiment directory}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-content-cross-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
/home/zzy/.conda/envs/dfine/bin/python -m torch.distributed.run \
  --nnodes=1 --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/evaluate_query_content_cross_ablation.py \
  --config configs/c_frontend_content.yml \
  --checkpoint /home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_frozen_frontend_joint_20261120/results/c_frontend_content/best.pth \
  --reference-ablation /home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_content_ablation_22335_20261120/ablation.json \
  --output "$EXPERIMENT_ROOT/cross_ablation.json"
