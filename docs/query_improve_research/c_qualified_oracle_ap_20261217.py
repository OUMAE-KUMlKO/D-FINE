"""CPU COCO evaluation of the saved 24968 GT-qualified swap oracle.

Original source comparison reports exactness and a 1e-7 absolute raw-metric
tolerance for CPU reconstruction only; this is not a model-reproduction test.
No network forward or GT-dependent modification of cached predictions is used.
"""
import argparse
import json
from pathlib import Path

import torch
import torchvision
import yaml
from faster_coco_eval import COCO
from faster_coco_eval.utils.pytorch import FasterCocoEvaluator


ROOT = Path('/cluster/home/zzy/D-FINE/output/c_qualified_swap_oracle_retry_20261217')
METRICS = ['AP', 'AP50', 'AP75', 'APs', 'APm', 'APl',
           'AR1', 'AR10', 'AR100', 'ARs', 'ARm', 'ARl']


def postprocess(final, width, height, classes=10):
    """Native FP32 box conversion/scaling with saved GPU class-query Top300."""
    logits, boxes = final['pred_logits'], final['pred_boxes']
    indices = final['top300_indices']
    assert logits.shape == (300, classes) and boxes.shape == (300, 4)
    assert logits.dtype == boxes.dtype == torch.float32
    assert indices.shape == (300,) and indices.unique().numel() == 300
    assert indices.min() >= 0 and indices.max() < logits.numel()
    assert torch.isfinite(logits).all() and torch.isfinite(boxes).all()
    bbox_pred = torchvision.ops.box_convert(boxes, in_fmt='cxcywh', out_fmt='xyxy')
    # The frozen dataset's orig_size is [width, height], with no category remap.
    bbox_pred *= torch.tensor([width, height]).repeat(2)
    labels = indices - indices // classes * classes
    return dict(labels=labels, boxes=bbox_pred[indices // classes],
                scores=logits.sigmoid().flatten()[indices])


def evaluate(records, coco, mode):
    evaluator = FasterCocoEvaluator(coco, ['bbox'])
    evaluator.world_size = 1
    image_ids = sorted(records)
    # Equivalent independent per-image evaluation, accumulated in image-ID order.
    for start in range(0, len(image_ids), 32):
        predictions = {}
        for image_id in image_ids[start:start + 32]:
            image = coco.imgs[image_id]
            predictions[image_id] = postprocess(
                records[image_id]['final'][mode], image['width'], image['height'])
        evaluator.update(predictions)
    evaluator.synchronize_between_processes()
    evaluator.accumulate()
    evaluator.summarize()
    result = evaluator.coco_eval['bbox'].stats.tolist()
    assert len(result) == 12 and all(torch.isfinite(torch.tensor(result)))
    return result


def cpu_score_order_diagnostics(records):
    """Check whether CPU sigmoid preserves the cached descending GPU order."""
    result = dict(images_with_cpu_score_inversion=0, adjacent_score_inversions=0,
                  same_class_score_inversions=0, adjacent_cpu_ties_with_distinct_logits=0,
                  max_cpu_score_inversion=0.0, examples=[])
    for image_id, record in sorted(records.items()):
        final = record['final']['original']
        indices = final['top300_indices']
        logits = final['pred_logits'].flatten()[indices]
        scores = logits.sigmoid()
        difference = scores[1:] - scores[:-1]
        inversions = torch.nonzero(difference > 0).flatten()
        result['images_with_cpu_score_inversion'] += int(inversions.numel() > 0)
        result['adjacent_score_inversions'] += inversions.numel()
        result['adjacent_cpu_ties_with_distinct_logits'] += int(
            ((difference == 0) & (logits[1:] != logits[:-1])).sum())
        if inversions.numel():
            result['max_cpu_score_inversion'] = max(
                result['max_cpu_score_inversion'], float(difference[inversions].max()))
            if len(result['examples']) < 3:
                index = int(inversions[0])
                result['examples'].append(dict(image_id=image_id, gpu_order_positions=[index, index + 1],
                    class_query_indices=indices[index:index + 2].tolist(),
                    cpu_scores=scores[index:index + 2].tolist(), logits=logits[index:index + 2].tolist()))
        for label in range(10):
            per_class = scores[indices % 10 == label]
            result['same_class_score_inversions'] += int((per_class[1:] > per_class[:-1]).sum())
    result['limitation'] = ('This check only tests within-image ordering. The cache lacks GPU sigmoid '
        'scores and postprocessed pixel boxes; cross-image near ties or scaling differences cannot be '
        'excluded, and the precise APm discrepancy cannot be uniquely attributed from this cache.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=ROOT / 'results/records.pt')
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
    original = evaluate(records, coco, 'original')
    exact = original == expected
    reconstruction_tolerance = 1e-7
    accepted = max(abs(a - b) for a, b in zip(original, expected)) <= reconstruction_tolerance
    report = dict(
        cache=str(args.cache), annotation=str(annotation), initialization=metadata,
        images=len(records), metric_names=METRICS, original_metrics_exact=exact,
        cpu_reconstruction_tolerance_raw=reconstruction_tolerance,
        cpu_reconstruction_within_tolerance=accepted,
        tolerance_scope='Only CPU reconstruction of cached GPU predictions, not model reproduction.',
        expected_metrics12=expected, original_metrics12=original,
        original_minus_expected_points=[100 * (a - b) for a, b in zip(original, expected)],
        protocol=dict(evaluator='faster_coco_eval.utils.pytorch.FasterCocoEvaluator',
                      iou_types=['bbox'], num_classes=10, remap_mscoco_category=False,
                      top300='saved native GPU indices; no CPU reselection',
                      boxes='native torchvision CXCYWH-to-XYXY FP32, times original W/H',
                      scores='CPU FP32 sigmoid of saved logits',
                      max_dets=[1, 10, 100], no_model_forward=True),
        interpretation='AP of this GT oracle construction, not a deployable model or theoretical upper bound.')
    if not exact:
        report['cpu_score_order_diagnostics'] = cpu_score_order_diagnostics(records)
    if accepted:
        oracle = evaluate(records, coco, 'oracle')
        report.update(oracle_evaluated=True, oracle_metrics12=oracle,
                      oracle_minus_original_points=[100 * (a - b) for a, b in zip(oracle, original)])
    else:
        report['oracle_evaluated'] = False
        report['stop_reason'] = 'Original CPU reconstruction exceeded the explicit 1e-7 raw-metric tolerance.'
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k: report[k] for k in (
        'original_metrics_exact', 'original_minus_expected_points')}, ensure_ascii=False))
    if accepted:
        print('oracle_minus_original_points', report['oracle_minus_original_points'])
    print('output', args.output)


if __name__ == '__main__':
    main()
