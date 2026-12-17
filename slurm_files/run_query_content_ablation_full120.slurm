#!/bin/bash
#SBATCH --job-name=query-content-ablation
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=48:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${ABLATION_PHASE:?}"
: "${RT_ABLATION_ROOT:?}"
: "${G5_ABLATION_ROOT:?}"
case "$ABLATION_PHASE" in preflight|train) ;; *) exit 2 ;; esac

run_group() (
  framework="$1"
  mode="$2"
  phase="$3"
  case "$mode" in sampling_only|no_boundary) ;; *) exit 2 ;; esac
  if [ "$framework" = rtdetr ]; then
    source /soft/anaconda3/bin/activate rtdetr
    python_bin=/home/zzy/.conda/envs/rtdetr/bin/python
    experiment_root="$RT_ABLATION_ROOT"
    config="configs/query_research/rtdetr_hgnetv2_l_${mode}120.yml"
    entry=tools/train_content_ablation.py
  elif [ "$framework" = g5 ]; then
    module load gcc/8.3.0
    module load cuda/cuda12.4
    source /soft/anaconda3/bin/activate dfine
    python_bin=/home/zzy/.conda/envs/dfine/bin/python
    experiment_root="$G5_ABLATION_ROOT"
    config="configs/query_research/g5_c_wide_${mode}_full120.yml"
    entry=tools/train_g5_content_ablation_full120.py
  else
    exit 2
  fi
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
  export PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
  export MPLCONFIGDIR="/tmp/content-ablation-${SLURM_JOB_ID}-${framework}-${mode}"
  export XDG_CACHE_HOME="/tmp/content-ablation-xdg-${SLURM_JOB_ID}-${framework}-${mode}"
  master_port=$((20000 + 10#$SLURM_JOB_ID % 20000))
  output_dir="$experiment_root/$mode"
  if [ "$phase" = train ]; then output_dir="$output_dir/results"; fi
  cd "$experiment_root/source"
  nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv \
    > "$experiment_root/$mode/${phase}_hardware.csv"
  "$python_bin" -B -m torch.distributed.run --nproc_per_node=8 --master_port="$master_port" \
    "$entry" --config "$config" --initialization "$experiment_root/initialization.pth" \
    --output-dir "$output_dir" --content-ablation "$mode" --phase "$phase"
  "$python_bin" -B - "$experiment_root" "$mode" "$phase" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]) / sys.argv[2]
phase = sys.argv[3]
path = root / 'manifest.json'
manifest = json.loads(path.read_text())
if phase == 'preflight':
    manifest['preflight'] = 'passed'
else:
    status = json.loads((root / 'results/status.json').read_text())
    assert status['status'] == 'completed' and status['completed_epochs'] == 120
    manifest['status'] = 'completed'
path.write_text(json.dumps(manifest, indent=2) + '\n')
PY
)

if [ "$ABLATION_PHASE" = preflight ]; then
  for framework in rtdetr g5; do
    for mode in sampling_only no_boundary; do
      run_group "$framework" "$mode" preflight
    done
  done
else
  : "${ABLATION_FRAMEWORK:?}"
  : "${CONTENT_ABLATION:?}"
  run_group "$ABLATION_FRAMEWORK" "$CONTENT_ABLATION" train
fi
