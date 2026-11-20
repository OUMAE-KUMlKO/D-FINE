#!/bin/bash
#SBATCH --job-name=g5-content-diagnosis
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set diagnosis directory}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-content-diagnosis-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
/home/zzy/.conda/envs/dfine/bin/python tools/diagnose_query_content.py \
  --config configs/query_content.yml \
  --checkpoint /home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/g5_c_query_content_20261120/results/frozen_probe/last.pth \
  --output "$EXPERIMENT_ROOT/diagnosis.json"
