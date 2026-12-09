#!/bin/bash
#SBATCH --job-name=g5-shared-both32-eval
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
: "${EXPERIMENT_ROOT:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/g5-both32-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-both32-cache-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
/home/zzy/.conda/envs/dfine/bin/python -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 \
 tools/validate_shared_g5_fastpath.py --phase evaluate --mode both --chunk-size 32 \
 --model-spec "$EXPERIMENT_ROOT/model_spec.json" --output "$EXPERIMENT_ROOT/stage2/evaluation_both_32.json"
