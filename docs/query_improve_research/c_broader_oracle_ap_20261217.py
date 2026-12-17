"""CPU COCO evaluation using the broader oracle's actual GPU postprocessor outputs.

The original twelve metrics must be exactly equal before broader-oracle AP is
accepted. No sigmoid, box conversion, scaling, or Top300 reselection occurs here.
"""
import argparse
import json
from pathlib import Path

import torch
import yaml
from faster_coco_eval import COCO
from faster_coco_eval.utils.pytorch import FasterCocoEvaluator

from c_qualified_oracle_ap_20261217 import METRICS


ROOT = Path('/cluster/home/zzy/D-FINE/output/c_broader_swap_oracle_20261217')


def evaluate(records, coco, mode):
    evaluator = FasterCocoEvaluator(coco, ['bbox'])
    evaluator.world_size = 1
    image_ids = sorted(records)
    for start in range(0, len(image_ids), 32):
        predictions = {}
        for image_id in image_ids[start:start + 32]:
            prediction = records[image_id]['gpu_postprocessed'][mode]
            assert set(prediction) == {'boxes', 'scores', 'labels'}
            assert prediction['boxes'].shape == (300, 4)
            assert prediction['scores'].shape == prediction['labels'].shape == (300,)
            assert prediction['boxes'].dtype == prediction['scores'].dtype == torch.float32
            assert prediction['labels'].dtype == torch.int64
            assert all(value.device.type == 'cpu' for value in prediction.values())
            assert all(torch.isfinite(value).all() for value in prediction.values())
            assert ((prediction['labels'] >= 0) & (prediction['labels'] < 10)).all()
            predictions[image_id] = prediction
        evaluator.update(predictions)
    evaluator.synchronize_between_processes()
    evaluator.accumulate()
    evaluator.summarize()
    result = evaluator.coco_eval['bbox'].stats.tolist()
    assert len(result) == 12 and torch.isfinite(torch.tensor(result)).all()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=ROOT / 'results/records.pt')
    parser.add_argument('--qualified-result', type=Path,
                        default=Path(__file__).with_name('c_qualified_oracle_ap_20261217.json'))
    parser.add_argument('--output', type=Path, default=Path(__file__).with_suffix('.json'))
    args = parser.parse_args()
    cache = torch.load(args.cache, map_location='cpu', weights_only=False)
    metadata, records = cache['initialization'], cache['images']
    assert len(records) == 548
    assert metadata['epoch'] == 85 and metadata['component'] == 'ema.module'
    config = yaml.safe_load(Path(metadata['config']).read_text())
    assert config['num_classes'] == 10 and config['use_focal_loss'] is True
    assert config['remap_mscoco_category'] is False
    assert config['DFINEPostProcessor']['num_top_queries'] == 300
    annotation = Path(config['val_dataloader']['dataset']['ann_file'])
    coco = COCO(str(annotation))
    assert sorted(records) == sorted(coco.getImgIds())
    assert sorted(coco.getCatIds()) == list(range(10))
    expected = metadata['expected_metrics']
    qualified = json.loads(args.qualified_result.read_text())
    assert qualified['expected_metrics12'] == expected and qualified['oracle_evaluated']
    original = evaluate(records, coco, 'original')
    exact = original == expected
    report = dict(
        cache=str(args.cache), annotation=str(annotation), initialization=metadata,
        images=len(records), metric_names=METRICS, original_metrics_exact=exact,
        expected_metrics12=expected, original_metrics12=original,
        original_minus_expected_points=[100 * (a - b) for a, b in zip(original, expected)],
        protocol=dict(evaluator='faster_coco_eval.utils.pytorch.FasterCocoEvaluator',
                      iou_types=['bbox'], num_classes=10, remap_mscoco_category=False,
                      predictions='Saved actual GPU postprocessor XYXY boxes, scores and labels',
                      no_cpu_sigmoid_resize_or_reselection=True, no_model_forward=True,
                      max_dets=[1, 10, 100]),
        qualified_reference=dict(
            result=str(args.qualified_result), metrics12=qualified['oracle_metrics12'],
            original_metrics_exact=qualified['original_metrics_exact'],
            original_minus_expected_points=qualified['original_minus_expected_points'],
            cpu_reconstruction_tolerance_raw=qualified['cpu_reconstruction_tolerance_raw'],
            note=('The earlier qualified-oracle AP used CPU sigmoid/resize with saved GPU Top300. '
                  'Its original AP/APs were exact; original APm differed by about 9.65e-7 points. '
                  'The broader oracle here uses actual GPU postprocessing.')),
        interpretation='AP of these specific GT oracle constructions, not deployable selectors or theoretical upper bounds.')
    if exact:
        broader = evaluate(records, coco, 'broader')
        report.update(
            broader_evaluated=True, broader_metrics12=broader,
            broader_minus_original_points=[100 * (a - b) for a, b in zip(broader, original)],
            broader_minus_qualified_points=[100 * (a - b) for a, b in
                                           zip(broader, qualified['oracle_metrics12'])])
    else:
        report.update(broader_evaluated=False,
                      stop_reason='Original twelve metrics did not reproduce exactly; no tolerance applied.')
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({key: report[key] for key in
                      ('original_metrics_exact', 'original_minus_expected_points')}, ensure_ascii=False))
    if exact:
        print('broader_minus_original_points', report['broader_minus_original_points'])
        print('broader_minus_qualified_points', report['broader_minus_qualified_points'])
    print('output', args.output)


if __name__ == '__main__':
    main()
