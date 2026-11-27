#!/bin/bash
#SBATCH --job-name=g5-full80-raw-ema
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
: "${EXPERIMENT_ROOT:?Set the frozen raw/EMA evaluation directory}"
: "${TRAINING_ROOT:?Set the completed full80 training directory}"
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="${TMPDIR:-/tmp}/g5-raw-ema-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="${TMPDIR:-/tmp}/g5-raw-ema-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
"$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/evaluate_boundary_first_sampling.py --config configs/sampling.yml \
  --checkpoint "$TRAINING_ROOT/sampling/results/evaluated/last.pth" --component model \
  --output "$EXPERIMENT_ROOT/sampling/raw_ablation.json"
MASTER_PORT=$((MASTER_PORT + 1))
"$PYTHON_BIN" -m torch.distributed.run --nnodes=1 --nproc_per_node=8 --master_port="$MASTER_PORT" \
  tools/evaluate_query_content_ablation.py --config configs/v256.yml \
  --checkpoint "$TRAINING_ROOT/v256/results/evaluated/last.pth" --component model \
  --attention-diagnostics --output "$EXPERIMENT_ROOT/v256/raw_ablation.json"
"$PYTHON_BIN" - "$EXPERIMENT_ROOT" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
names = ('AP', 'AP50', 'AP75', 'APs')
summary = dict(passed=True, metric_units='percent', delta_units='percentage points', variants={})
for variant in ('sampling', 'v256'):
    raw = json.loads((root/variant/'raw_ablation.json').read_text())
    ema = json.loads((root/variant/'ema_ablation.json').read_text())
    assert raw['passed'] and ema['passed']
    assert raw['checkpoint'] == ema['checkpoint']
    assert raw['checkpoint_load']['epoch'] == ema['checkpoint_load']['epoch'] == 79
    assert raw['checkpoint_load']['component'] == 'model'
    assert ema['checkpoint_load']['component'] == 'ema.module'
    assert raw['checkpoint_load']['expected_metrics'] is None
    assert raw['enabled_matches_checkpoint'] is None
    assert ema['enabled_matches_checkpoint'] is True
    assert raw['precision'] == ema['precision'] == 'FP32'
    assert raw['world_size'] == ema['world_size'] == 8
    assert raw['total_batch_size'] == ema['total_batch_size'] == 32
    rows = {}
    for label, report in (('raw', raw), ('ema', ema)):
        for mode, key in (('on', 'enabled_metrics'), ('off', 'disabled_metrics')):
            rows[f'{label}_{mode}'] = dict(zip(names, [100*x for x in report[key]['coco_eval_bbox'][:4]]))
    delta = {}
    for label, left, right in (
        ('raw_on_minus_off', 'raw_on', 'raw_off'), ('ema_on_minus_off', 'ema_on', 'ema_off'),
        ('on_raw_minus_ema', 'raw_on', 'ema_on'), ('off_raw_minus_ema', 'raw_off', 'ema_off')):
        delta[label] = {name: rows[left][name] - rows[right][name] for name in names}
    delta['module_contribution_raw_minus_ema'] = {
        name: delta['raw_on_minus_off'][name] - delta['ema_on_minus_off'][name] for name in names}
    summary['variants'][variant] = dict(metrics=rows, deltas=delta)
(root/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
manifest_path = root/'manifest.json'
manifest = json.loads(manifest_path.read_text())
manifest.update(status='completed', all_evaluations_passed=True, summary=str(root/'summary.json'))
manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
PY
