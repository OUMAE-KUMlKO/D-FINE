#!/usr/bin/env python3
"""Re-evaluate historical checkpoints through the unified entry, sequentially."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def compare_metrics(actual, expected, tolerance=1e-8):
    if (len(actual) != 12 or len(expected) != 12
            or not all(math.isfinite(float(v)) for v in [*actual, *expected])):
        raise ValueError('Expected twelve finite COCO metrics')
    delta = [float(a)-float(b) for a,b in zip(actual, expected)]
    return dict(passed=max(map(abs, delta)) <= tolerance,
                exact=all(value == 0 for value in delta),
                max_abs_difference=max(map(abs, delta)),
                delta_points=[100*value for value in delta])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    results = []
    for case in manifest['cases']:
        destination = output/case['name']
        command = [sys.executable, '-B', '-m', 'torch.distributed.run', '--standalone',
                   '--nproc_per_node=8', str(ROOT/'tools/run_ultimate_ablation.py'),
                   '-c', str(ROOT/'configs/ultimate'/f"{case['variant']}.yml"),
                   '--phase', 'evaluate', '--checkpoint', case['checkpoint'],
                   '--component', case['component'], '--output-dir', str(destination)]
        result = dict(case)
        try:
            subprocess.run(command, cwd=ROOT, check=True)
            evaluation = json.loads((destination/'evaluation.json').read_text())
            actual = evaluation['metrics']['coco_eval_bbox']
            if (evaluation['images'] != 548 or not evaluation['provenance']['strict_load']
                    or evaluation['component'] != case['component']):
                raise ValueError('Wrong validation images, component or loading mode')
            result.update(actual_metrics=actual, images=evaluation['images'], strict_load=True,
                          **compare_metrics(actual, case['expected_metrics'], case.get('tolerance', 1e-8)))
        except (subprocess.CalledProcessError, ValueError, OSError, KeyError) as error:
            result.update(passed=False, error=str(error))
        results.append(result)
        report = dict(passed=len(results) == len(manifest['cases']) and all(r['passed'] for r in results),
            complete=len(results) == len(manifest['cases']), source=str(ROOT), world_size=8,
            validation_batch_size=32, precision='float32', training_steps=0,
            tolerance=1e-8, cases=results)
        (output/'comparison.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        print(json.dumps(dict(case=case['name'], passed=result['passed'],
            max_abs_difference=result.get('max_abs_difference'), error=result.get('error'))), flush=True)
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
