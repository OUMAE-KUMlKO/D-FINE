#!/bin/bash
#SBATCH --job-name=dfine-ablation
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=2-00:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${SOURCE_ROOT:?Set SOURCE_ROOT to the final branch checkout}"
: "${CONFIG:?Set CONFIG to configs/ultimate/VARIANT.yml}"
: "${INITIALIZATION:?Set INITIALIZATION to the common zero-update checkpoint}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a new experiment directory}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/ultimate-mpl-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/ultimate-cache-${SLURM_JOB_ID}"
cd "$SOURCE_ROOT"
python -B -m torch.distributed.run --standalone --nproc_per_node=8 \
 tools/run_ultimate_ablation.py -c "$CONFIG" --phase preflight \
 --initialization "$INITIALIZATION" --output-dir "$OUTPUT_DIR/preflight"
python -B -m torch.distributed.run --standalone --nproc_per_node=8 \
 tools/run_ultimate_ablation.py -c "$CONFIG" --phase train \
 --initialization "$INITIALIZATION" --output-dir "$OUTPUT_DIR/results" \
 --preflight-report "$OUTPUT_DIR/preflight/preflight.json"
