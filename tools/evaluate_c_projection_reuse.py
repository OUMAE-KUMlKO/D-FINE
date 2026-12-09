#!/usr/bin/env python3
"""One frozen-detector AP diagnostic for C-map affine reconstruction of G5."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import evaluate_shared_g5_archive as archive
from tools import profile_shared_g5_inference as stage1
from tools.diagnose_c_g5_projection import reuse_c_projection
from tools.evaluate_g5_wide_band import run_evaluation
from tools.validate_shared_g5_fastpath import restoration_stamp, state_stamp


def main(args):
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    spec = archive.read_spec(args.model_spec)
    calibration = json.loads(Path(args.projection_report).read_text())
    if (Path(spec['source']) != ROOT
            or calibration['model_spec']['checkpoint'] != spec['checkpoint']
            or calibration['model_spec']['component'] != spec['component']
            or len(calibration['fit']['image_ids']) != 64
            or len(calibration['holdout']['image_ids']) != 32):
        raise ValueError('Expected the matching frozen EMA and full 64/32-image calibration')
    entry = stage1.benchmark_entry()
    model, postprocessor, loaded = stage1.prepare(entry, spec)
    model.float().requires_grad_(False)
    before_state, before_methods = state_stamp(model), restoration_stamp(model)
    with reuse_c_projection(model, calibration['activation_ridge_affine']) as counts:
        result = run_evaluation(entry, model, postprocessor, loaded, spec, 2., 128)
    if counts != dict(c_projections=137, g5_reconstructions=137):
        raise RuntimeError(f'Expected one C-map reconstruction per validation batch: {counts}')
    restored = before_methods == restoration_stamp(model)
    unchanged = before_state == state_stamp(model)
    result.update(model_spec=spec, loaded=loaded, environment=stage1.environment(),
                  c_projection_reuse=counts, calibration_file=str(Path(args.projection_report).resolve()),
                  frozen_detector=True, calibration_fitted=True,
                  interpretation='C projected spatial map reuse; not C nine-point boundary-token reuse',
                  post_context_methods_restored=restored, post_context_weights_unchanged=unchanged)
    result['passed'] = result['passed'] and restored and unchanged
    archive.write_json(output, result)
    if not result['passed']:
        raise RuntimeError('C projection diagnostic failed its restoration checks')
    print(json.dumps(dict(passed=True, points=result['metric_points'], counts=counts)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-spec', required=True)
    parser.add_argument('--projection-report', required=True)
    parser.add_argument('--output', required=True)
    main(parser.parse_args())
