#!/bin/bash
# Reproduce the archived raw model with the retained 39ms deployment contexts.
set -euo pipefail
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 {probe|benchmark|accuracy} NEW_OUTPUT_JSON" >&2
    exit 2
fi
case "$1" in probe|benchmark|accuracy) ;; *) echo "Unsupported phase: $1" >&2; exit 2 ;; esac
g5_archive_root="${G5_39MS_ARCHIVE_DIR:-/cluster/home/zzy/D-FINE/desired_results/visdrone_g5_wide_ap30.5270_39ms_20261209}"
g5_source_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
g5_python="${G5_PYTHON:-/home/zzy/.conda/envs/dfine/bin/python}"
g5_spec="$(mktemp /tmp/g5-39ms-spec.XXXXXX.json)"
trap 'rm -f "$g5_spec"' EXIT
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
export PYTHONDONTWRITEBYTECODE=1
"$g5_python" -B - "$g5_archive_root" "$g5_source_root" "$g5_spec" <<'PY'
import json
from pathlib import Path
import sys
archive, source, destination = map(Path, sys.argv[1:])
spec = json.loads((archive / 'architecture_spec.json').read_text())
spec['source'] = str(source.resolve())
spec['config'] = str((archive / 'evaluation.yml').resolve())
# The historical EMA checkpoint string verifies raw-checkpoint ancestry only.
# The driver replaces it with --checkpoint and explicitly selects `model`.
destination.write_text(json.dumps(spec, indent=2) + '\n')
PY
"$g5_python" -B "$g5_source_root/tools/evaluate_g5_backbone_tail_fusion.py" \
    --model-spec "$g5_spec" \
    --checkpoint "$g5_archive_root/weights/model.pth" \
    --reference-validation "$g5_archive_root/runtime/reference_validation.json" \
    --case combined --phase "$1" --output "$2"
