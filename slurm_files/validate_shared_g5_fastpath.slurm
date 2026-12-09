#!/bin/bash
#SBATCH --job-name=g5-shared-fastpath
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="/tmp/g5-shared-fastpath-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/g5-shared-fastpath-cache-${SLURM_JOB_ID}"
STAGE2="${STAGE2_DIR:-$EXPERIMENT_ROOT/stage2}"
cd "$EXPERIMENT_ROOT/source"
if [ -e "$STAGE2/comparison.json" ]; then
  echo 'Refusing to overwrite existing stage2 results' >&2
  exit 1
fi
mkdir -p "$STAGE2"
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv > "$STAGE2/hardware.csv"
"$PYTHON_BIN" -B tools/validate_shared_g5_fastpath.py \
  --phase compare --model-spec "$EXPERIMENT_ROOT/model_spec.json" \
  --output "$STAGE2/comparison.json"
for CASE in baseline_32 support_32 zero_32 both_32 both_300; do
  MODE="${CASE%_*}"
  CHUNK="${CASE##*_}"
  "$PYTHON_BIN" -B tools/validate_shared_g5_fastpath.py \
    --phase benchmark --mode "$MODE" --chunk-size "$CHUNK" \
    --model-spec "$EXPERIMENT_ROOT/model_spec.json" \
    --output "$STAGE2/$CASE.json"
done
"$PYTHON_BIN" -B tools/validate_shared_g5_fastpath.py \
  --phase benchmark --mode baseline --chunk-size 32 \
  --model-spec "$EXPERIMENT_ROOT/model_spec.json" \
  --output "$STAGE2/baseline_end_32.json"
"$PYTHON_BIN" -B - "$STAGE2" <<'PY'
import json, sys
from pathlib import Path
from tools.validate_shared_g5_fastpath import CASES, select_fastest

root = Path(sys.argv[1])
comparison = json.loads((root/'comparison.json').read_text())
reports = {f'{mode}_{chunk}': json.loads((root/f'{mode}_{chunk}.json').read_text())
           for mode, chunk in CASES}
reports['baseline_end_32'] = json.loads((root/'baseline_end_32.json').read_text())
baseline = reports['baseline_32']
environment, protocol = baseline['environment'], baseline['protocol']
assert len(comparison['images']) == 4
assert comparison['comparison_passed']['baseline_32']
for key, value in comparison['environment'].items():
    assert environment[key] == value, key
cases = []
for name, report in reports.items():
    assert report['passed'] and report['state_unchanged'] and report['context_restored'] and report['chunk_restored']
    assert report['fastpath_effective']
    assert report['environment'] == environment and report['protocol'] == protocol
    comparison_name = f"{report['mode']}_{report['chunk_size']}"
    assert (name == comparison_name or name == 'baseline_end_32' and comparison_name == 'baseline_32')
    assert set(report['results']) == {'fp32'}
    result = report['results']['fp32']
    assert result['finite_outputs'] and result['ordinary_queries'] == 300
    assert len(result['rounds']) == 3 and result['forward']['samples'] == 300
    assert result['forward_and_postprocess']['samples'] == 300
    assert result['cache_diagnostic']['validated']
    cases.append(dict(case=name, mode=report['mode'], chunk_size=report['chunk_size'], passed=report['passed'],
        comparison_passed=comparison['comparison_passed'][comparison_name],
        mean_ms=result['forward_and_postprocess']['mean_ms'],
        forward=result['forward'], forward_and_postprocess=result['forward_and_postprocess'],
        peak_allocated_bytes=result['peak_allocated_bytes'],
        block_wall_mean_ms=result['block_wall_mean_ms'], fastpath=report['fastpath'],
        cache_diagnostic=result['cache_diagnostic'], report=str(root/f'{name}.json')))
selected = dict(select_fastest(cases))
baseline_start_ms, baseline_end_ms = cases[0]['mean_ms'], cases[-1]['mean_ms']
baseline_ms = min(baseline_start_ms, baseline_end_ms)
baseline_control = dict(start_mean_ms=baseline_start_ms, end_mean_ms=baseline_end_ms,
    difference_ms=baseline_end_ms-baseline_start_ms,
    change_percent=100*(baseline_end_ms/baseline_start_ms-1),
    acceptance_threshold_ms=baseline_ms,
    rule='Candidate mean must be strictly below both independent baseline means')
selected.update(selection_metric='mean CUDA-event forward+native GPU postprocess milliseconds',
    baseline_control=baseline_control,
    baseline_mean_ms=baseline_ms, speedup=baseline_ms/selected['mean_ms'],
    latency_reduction_percent=100*(1-selected['mean_ms']/baseline_ms),
    evaluation_status='not_required_baseline_fastest' if selected['mode'] == 'baseline' else 'pending',
    accuracy_accepted=False, environment=environment, protocol=protocol)
(root/'selected.json').write_text(json.dumps(selected, indent=2, allow_nan=False)+'\n')
(root/'stage2_summary.json').write_text(json.dumps(dict(
    benchmark_completed=True, comparison=str(root/'comparison.json'),
    environment=environment, protocol=protocol, baseline_control=baseline_control, cases=cases, selected=selected),
    indent=2, allow_nan=False)+'\n')
print(json.dumps(dict(mode=selected['mode'], chunk_size=selected['chunk_size'],
                     speedup=selected['speedup'], evaluation_status=selected['evaluation_status'])), flush=True)
PY
read -r SELECTED_MODE SELECTED_CHUNK < <("$PYTHON_BIN" -B - "$STAGE2/selected.json" <<'PY'
import json, sys
selected = json.load(open(sys.argv[1]))
print(selected['mode'], selected['chunk_size'])
PY
)
if [ "$SELECTED_MODE" = baseline ]; then
  echo 'No accepted candidate beats both baseline measurements; no improvement or repeat evaluation.'
  exit 0
fi
EVALUATION_EXIT=0
"$PYTHON_BIN" -B -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=8 \
  tools/validate_shared_g5_fastpath.py --phase evaluate \
  --mode "$SELECTED_MODE" --chunk-size "$SELECTED_CHUNK" \
  --model-spec "$EXPERIMENT_ROOT/model_spec.json" \
  --output "$STAGE2/evaluation.json" || EVALUATION_EXIT=$?
"$PYTHON_BIN" -B - "$STAGE2" "$EVALUATION_EXIT" <<'PY'
import json, sys
from pathlib import Path
root, exit_code = Path(sys.argv[1]), int(sys.argv[2])
selected = json.loads((root/'selected.json').read_text())
metrics_path = root/'evaluation.json'
metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else None
accepted = exit_code == 0 and metrics is not None and metrics['passed']
selected.update(evaluation_status='accepted' if accepted else 'failed',
                accuracy_accepted=accepted, evaluation_exit_code=exit_code,
                evaluation=str(metrics_path),
                max_abs_metric_diff=None if metrics is None else metrics['max_abs_diff'])
(root/'selected.json').write_text(json.dumps(selected, indent=2, allow_nan=False)+'\n')
summary = json.loads((root/'stage2_summary.json').read_text())
summary.update(passed=accepted, selected=selected, evaluation=metrics)
(root/'stage2_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
PY
exit "$EVALUATION_EXIT"
