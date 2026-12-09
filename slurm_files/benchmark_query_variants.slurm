#!/bin/bash
#SBATCH --job-name=g5-query-speed4
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/g5-query-speed-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-query-speed-cache-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv > "$EXPERIMENT_ROOT/hardware.csv"
mkdir -p "$EXPERIMENT_ROOT/results"
for CASE in dfine g5 g5_c single_content; do
  "$PYTHON_BIN" -B tools/benchmark_query_variants.py \
    --model-spec "$EXPERIMENT_ROOT/specs/$CASE.json" \
    --output "$EXPERIMENT_ROOT/results/$CASE.json" \
    --precision both --warmup 30 --iterations 100 --repeats 3
done
"$PYTHON_BIN" -B - "$EXPERIMENT_ROOT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
labels = ('dfine', 'g5', 'g5_c', 'single_content')
reports = {label: json.loads((root/'results'/f'{label}.json').read_text()) for label in labels}
assert all(row['passed'] for row in reports.values())
environment = reports['dfine']['environment']
for row in reports.values():
    for key in ('gpu', 'torch', 'cuda', 'cudnn', 'logical_device', 'cuda_visible_devices', 'host', 'slurm_job_id', 'tf32_matmul', 'tf32_cudnn'):
        assert row['environment'][key] == environment[key], key
summary = dict(passed=True, environment=environment, protocol=reports['dfine']['protocol'],
    execution_order=list(labels), models={label: dict(loaded=row['loaded'],
        model_spec=row['model_spec'], measurements={precision: {key: value[key]
            for key in ('forward', 'forward_and_postprocess', 'block_wall_mean_ms', 'peak_allocated_bytes')}
            for precision, value in row['results'].items()}) for label, row in reports.items()})
(root/'results/summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
p = root/'manifest.json'
manifest = json.loads(p.read_text()); manifest['status'] = 'completed'
p.write_text(json.dumps(manifest, indent=2)+'\n')
PY
