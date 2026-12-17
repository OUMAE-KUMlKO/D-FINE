#!/bin/bash
#SBATCH --job-name=c-pair-edges
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:10:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/c-pair-edges-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/c-pair-edges-cache-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
/home/zzy/.conda/envs/dfine/bin/python -B -m torch.distributed.run --standalone --nproc_per_node=8 \
 tools/evaluate_c_pair_edges.py \
 --config configs/query_research/g5_c_wide_evidence_full120.yml \
 --checkpoint /cluster/home/zzy/D-FINE/output/g5_wide_evidence_full120_20261209/results/best_ema.pth \
 --reference /cluster/home/zzy/D-FINE/output/g5_wide_evidence_full120_20261209/results/metrics.jsonl \
 --reference-report /cluster/home/zzy/D-FINE/output/c_coverage_risk_20261217/results/report.json \
 --readout "$EXPERIMENT_ROOT/source/readout.pt" \
 --geometry /cluster/home/zzy/D-FINE/output/c_coarse_boundary_geometry_20261217/results/geometry_step_200.pth \
 --output "$EXPERIMENT_ROOT/results"
