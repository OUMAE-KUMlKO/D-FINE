#!/bin/bash
#SBATCH --job-name=g5-shared-profile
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
export MPLCONFIGDIR="/tmp/g5-shared-profile-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-shared-profile-cache-${SLURM_JOB_ID}"
cd "$EXPERIMENT_ROOT/source"
mkdir -p "$EXPERIMENT_ROOT/results"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv > "$EXPERIMENT_ROOT/hardware.csv"
for PHASE in compare profile; do
  RESULT_NAME="$PHASE"
  if [ "$PHASE" = compare ]; then RESULT_NAME=comparison; fi
  "$PYTHON_BIN" -B tools/profile_shared_g5_inference.py \
    --phase "$PHASE" --model-spec "$EXPERIMENT_ROOT/model_spec.json" \
    --output "$EXPERIMENT_ROOT/results/$RESULT_NAME.json"
done
for CHUNK in 32 64 128 300; do
  "$PYTHON_BIN" -B tools/profile_shared_g5_inference.py \
    --phase benchmark --chunk-size "$CHUNK" \
    --model-spec "$EXPERIMENT_ROOT/model_spec.json" \
    --output "$EXPERIMENT_ROOT/results/chunk_$CHUNK.json"
done
"$PYTHON_BIN" -B - "$EXPERIMENT_ROOT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
result_dir = root/'results'
comparison = json.loads((result_dir/'comparison.json').read_text())
profile = json.loads((result_dir/'profile.json').read_text())
benchmarks = {str(chunk): json.loads((result_dir/f'chunk_{chunk}.json').read_text())
              for chunk in (32, 64, 128, 300)}
assert comparison['passed'] and comparison['chunk_restored'] and profile['passed']
assert len(comparison['images']) == 4
environment, protocol = benchmarks['32']['environment'], benchmarks['32']['protocol']
for report in (comparison, profile):
    for key, value in report['environment'].items():
        assert value == environment[key], key
for chunk, report in benchmarks.items():
    assert report['passed'] and report['chunk_restored']
    assert report['environment'] == environment and report['protocol'] == protocol
    assert report['chunk_size'] == int(chunk) and set(report['results']) == {'fp32'}
    result = report['results']['fp32']
    assert result['finite_outputs'] and result['ordinary_queries'] == 300
    assert len(result['rounds']) == 3 and result['forward']['samples'] == 300
    assert result['forward_and_postprocess']['samples'] == 300
    assert result['cache_diagnostic']['validated']
summary = dict(passed=True, environment=environment, protocol=protocol,
    comparison=str(result_dir/'comparison.json'), profile=str(result_dir/'profile.json'),
    trace=profile['trace'],
    chunks={chunk: dict(loaded=report['loaded'], **{key: report['results']['fp32'][key]
        for key in ('forward', 'forward_and_postprocess', 'block_wall_mean_ms',
                    'peak_allocated_bytes', 'cache_diagnostic')})
        for chunk, report in benchmarks.items()})
(result_dir/'stage1_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
manifest_path = root/'manifest.json'
manifest = json.loads(manifest_path.read_text())
manifest['stage1_status'] = 'completed'
manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
PY
