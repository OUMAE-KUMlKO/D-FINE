"""Add AI-TOD size metrics to archived inference without editing frozen sources."""
import argparse
import importlib
import json
import os
from pathlib import Path
import runpy
import sys

import numpy as np

SIZE_RANGES = {
    'verytiny': [0, 64], 'tiny': [64, 256],
    'small': [256, 1024], 'medium': [1024, 1e10],
}
COCO_NAMES = ['AP', 'AP50', 'AP75', 'APsmall', 'APmedium', 'APlarge',
              'AR1', 'AR10', 'AR100', 'ARsmall', 'ARmedium', 'ARlarge']


def configure_sizes(evaluator):
    p = evaluator.params
    for name, bounds in SIZE_RANGES.items():
        label = 'aitod_' + name
        if label not in p.areaRngLbl:
            p.areaRngLbl.append(label)
            p.areaRng.append(list(bounds))
    p.maxDets = [1, 10, 100, 1500]


def count_size_annotations(annotations):
    return {name: sum(not a.get('iscrowd', 0) and low <= a['area'] <= high
                      for a in annotations)
            for name, (low, high) in SIZE_RANGES.items()}


def extract_metrics(evaluator):
    p = evaluator.params

    def metric(area='all', max_dets=100, iou=None, recall=False):
        area_idx = p.areaRngLbl.index(area)
        det_idx = p.maxDets.index(max_dets)
        values = evaluator.eval['recall' if recall else 'precision']
        values = values[..., area_idx, det_idx]
        if iou is not None:
            values = values[np.isclose(p.iouThrs, iou)]
        valid = values[values > -1]
        return float(valid.mean() * 100) if valid.size else None

    coco_values = [metric(), metric(iou=.5), metric(iou=.75)]
    coco_values += [metric(area) for area in ('small', 'medium', 'large')]
    coco_values += [metric(max_dets=m, recall=True) for m in (1, 10, 100)]
    coco_values += [metric(area, recall=True) for area in ('small', 'medium', 'large')]
    result = {'coco_percent': dict(zip(COCO_NAMES, coco_values))}
    for max_dets in (100, 1500):
        values = {'AP': metric(max_dets=max_dets),
                  'AP50': metric(max_dets=max_dets, iou=.5),
                  'AP75': metric(max_dets=max_dets, iou=.75)}
        for name, short in [('verytiny', 'vt'), ('tiny', 't'), ('small', 's'), ('medium', 'm')]:
            for prefix, iou, recall in [('AP', None, False), ('AP50', .5, False),
                                        ('AP75', .75, False), ('AR', None, True)]:
                values[prefix + short] = metric('aitod_' + name, max_dets, iou, recall)
        result['aitod_maxdets_' + str(max_dets)] = values
    return result


def install_evaluator_hook(evaluator_class, record, output_dir):
    original_init = evaluator_class.__init__

    def configure(wrapper):
        configure_sizes(wrapper.coco_eval['bbox'])

    def init(wrapper, *args, **kwargs):
        original_init(wrapper, *args, **kwargs)
        configure(wrapper)

    if hasattr(evaluator_class, 'cleanup'):
        original_cleanup = evaluator_class.cleanup

        def cleanup(wrapper):
            original_cleanup(wrapper)
            configure(wrapper)

        evaluator_class.cleanup = cleanup

    def summarize(wrapper):
        ev = wrapper.coco_eval['bbox']
        result = extract_metrics(ev)
        # Native solvers continue to receive the original COCO12 layout.
        ev.stats = np.array([result['coco_percent'][k] / 100
                             if result['coco_percent'][k] is not None else -1
                             for k in COCO_NAMES])
        if int(os.environ.get('RANK', '0')) != 0:
            return
        expected = record['expected_metrics_percent']
        deltas = {k: result['coco_percent'][k] - value
                  for k, value in expected.items()
                  if value is not None and result['coco_percent'].get(k) is not None}
        result.update({
            'record': record,
            'protocol': {'area_ranges_pixels_squared': SIZE_RANGES,
                         'area_boundary': 'inclusive, using original annotation.area',
                         'iou_thresholds': ev.params.iouThrs.tolist(),
                         'max_dets': ev.params.maxDets, 'postprocess_topk': 300,
                         'metric_unit': 'percent', 'empty_bin_value': None},
            'noncrowd_annotation_counts': count_size_annotations(ev.cocoGt.anns.values()),
            'control_delta_percent': deltas,
            'control_max_abs_delta_percent': max(map(abs, deltas.values())) if deltas else None,
            'control_matches': bool(deltas) and max(map(abs, deltas.values())) <= 1e-4,
            'job_id': os.environ.get('SLURM_JOB_ID'),
        })
        path = Path(output_dir) / 'size_metrics.json'
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        print('COCO100 control:', json.dumps(result['coco_percent']))
        print('AI-TOD sizes, maxDets=100:', json.dumps(result['aitod_maxdets_100']))
        print('AI-TOD sizes, maxDets=1500:', json.dumps(result['aitod_maxdets_1500']))
        print('COCO control max delta (AP points):', result['control_max_abs_delta_percent'])

    evaluator_class.__init__ = init
    evaluator_class.summarize = summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    record = json.loads(Path(args.record).read_text())
    output_dir = str(Path(args.output_dir).resolve())
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    if (Path(output_dir) / 'size_metrics.json').exists():
        raise FileExistsError('Select a new output directory; metrics already exist')
    sys.path.insert(0, record['source_dir'])
    os.chdir(record['workdir'])
    module_path = ('src.data.dataset.coco_eval' if record['family'] == 'dfine'
                   else 'src.data.coco.coco_eval')
    evaluator_class = importlib.import_module(module_path).CocoEvaluator
    install_evaluator_hook(evaluator_class, record, output_dir)
    if record['family'] == 'rtdetr':
        from rtdetr_size_adapter import run
        run(record, output_dir)
    else:
        train = str(Path(record['source_dir']) / 'train.py')
        sys.argv = [train, '-c', record['config'], '-r', record['checkpoint'],
                    '--test-only', '--use-amp', '-d', 'cuda', '--seed', str(record['seed']),
                    '--output-dir', output_dir, '--summary-dir', output_dir + '/summary',
                    '-u', 'use_ema=' + str(record['weights'] == 'ema'), 'use_wandb=False',
                    'HGNetv2.pretrained=False',
                    'val_dataloader.total_batch_size=' + str(record['eval_batch'] * record['nproc'])]
        runpy.run_path(train, run_name='__main__')


if __name__ == '__main__':
    main()
