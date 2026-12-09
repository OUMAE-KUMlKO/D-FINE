#!/bin/bash
#SBATCH --job-name=query-instance
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --no-requeue
set -euo pipefail
: "${EXPERIMENT_ROOT:?Set experiment directory}"
: "${SOURCE_CHECKPOINT:?Set 23181 best_raw checkpoint}"
module load gcc/8.3.0
module load cuda/cuda12.4
source /soft/anaconda3/bin/activate dfine
PYTHON_BIN=/home/zzy/.conda/envs/dfine/bin/python
cd "$EXPERIMENT_ROOT/source"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export MPLCONFIGDIR="/tmp/query-instance-${SLURM_JOB_ID}"
export XDG_CACHE_HOME="/tmp/query-instance-cache-${SLURM_JOB_ID}"
MASTER_PORT=$((20000 + 10#$SLURM_JOB_ID % 20000))
run_phase() {
  "$PYTHON_BIN" -m torch.distributed.run --nproc_per_node=8 --master_port="$MASTER_PORT" \
    tools/train_query_instance_pair.py --config configs/paired.yml \
    --checkpoint "$SOURCE_CHECKPOINT" --output-dir "$EXPERIMENT_ROOT" "$@"
}
run_phase --phase initial
run_phase --phase calibrate
# Both two-update probes are discarded before either formal arm starts.
run_phase --phase preflight
run_phase --phase train --arm control
run_phase --phase train --arm instance
run_phase --phase final
"$PYTHON_BIN" - "$EXPERIMENT_ROOT" <<'PY'
from pathlib import Path
import json, sys
root = Path(sys.argv[1])
assert json.loads((root/'initial_comparison.json').read_text())['passed']
assert json.loads((root/'preflight.json').read_text())['passed']
for arm in ('control', 'instance'):
    status = json.loads((root/arm/'status.json').read_text())
    assert status['status'] == 'completed' and status['optimizer_updates'] == 1212
    assert status['skipped_updates'] == 0 and status['ema_updates'] == 1212
assert json.loads((root/'final_comparison.json').read_text())['passed']
assert json.loads((root/'source_comparison.json').read_text())['passed']
for rank in range(8):
    a = json.loads((root/'control'/f'input_trace_rank{rank}.json').read_text())
    b = json.loads((root/'instance'/f'input_trace_rank{rank}.json').read_text())
    assert a == b and len(a) == 1212, f'Input trace differs on rank{rank}'
path = root/'manifest.json'
manifest = json.loads(path.read_text())
manifest.update(status='completed', paired_input_traces_equal=True)
path.write_text(json.dumps(manifest, indent=2)+'\n')
PY
