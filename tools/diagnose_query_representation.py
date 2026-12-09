#!/usr/bin/env python3
"""Read-only full-query capture using the retained model's frozen source tree."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch


def cpu(value):
    return value.detach().as_subclass(torch.Tensor).cpu().clone()


def xyxy(boxes):
    return torch.cat((boxes[..., :2] - boxes[..., 2:] / 2,
                      boxes[..., :2] + boxes[..., 2:] / 2), -1)


def post_indices(logits, count=300):
    scores, ids = logits.sigmoid().flatten(1).topk(count, dim=-1)
    return scores, ids // logits.shape[-1], ids % logits.shape[-1]


def annotation_ids(annotations, target, input_hw):
    annotations = [a for a in annotations if not a.get('iscrowd', 0)]
    boxes = torch.tensor([a['bbox'] for a in annotations], dtype=torch.float32).reshape(-1, 4)
    boxes[:, 2:] += boxes[:, :2]
    width, height = target['orig_size'].tolist()
    boxes[:, 0::2].clamp_(0, width)
    boxes[:, 1::2].clamp_(0, height)
    valid = (boxes[:, 2:] > boxes[:, :2]).all(-1)
    selected = [a for a, keep in zip(annotations, valid) if keep]
    expected = cpu(target['boxes']) / torch.tensor([input_hw[1], input_hw[0]] * 2)
    torch.testing.assert_close(boxes[valid] / torch.tensor([width, height] * 2),
                               expected, rtol=1e-5, atol=1e-6)
    assert [a['category_id'] for a in selected] == target['labels'].tolist()
    return torch.tensor([a['id'] for a in selected], dtype=torch.long)


def unique_records(shards):
    unique, count = {}, 0
    for rows in shards:
        for row in rows:
            count += 1
            if row['image_id'] in unique:
                assert torch.equal(unique[row['image_id']]['gt_ids'], row['gt_ids'])
            unique.setdefault(row['image_id'], row)
    return [unique[key] for key in sorted(unique)], count


def finish_records(args, actual, expected, source_module, cached_only=False):
    root = Path(args.output_dir).resolve()
    rows, count = unique_records(torch.load(root / f'records_rank{rank}.pt',
        map_location='cpu', weights_only=False) for rank in range(8))
    assert len(rows) == 548 and sum(len(r['gt_ids']) for r in rows) == 38759
    import yaml
    config = yaml.safe_load((Path(args.frozen_source) / 'configs/final_boxes40.yml').read_text())
    ann_file = config['val_dataloader']['dataset']['ann_file']
    if cached_only:
        from faster_coco_eval import COCO
        from faster_coco_eval.utils.pytorch import FasterCocoEvaluator
        evaluator = FasterCocoEvaluator(COCO(ann_file), ['bbox'])
        evaluator.world_size = 1
        predictions = {}
        for row in rows:
            predictions[row['image_id']] = dict(labels=row['post_labels'], scores=row['post_scores'],
                boxes=row['boxes']['final'][row['post_query_ids']] * row['orig_size'].repeat(2))
        evaluator.update(predictions)
        evaluator.synchronize_between_processes()
        evaluator.accumulate()
        evaluator.summarize()
        actual = evaluator.coco_eval['bbox'].stats.tolist()
    assert len(actual) == len(expected)
    deviation = max(abs(a-b) for a, b in zip(actual, expected))
    assert deviation <= 1e-8, f'Raw metric reproduction failed: {deviation}'
    coco_matches(rows, ann_file, root)
    report = dict(passed=True, checkpoint=str(Path(args.checkpoint).resolve()), component='model',
        source=str(Path(args.frozen_source).resolve()), source_module=source_module, precision='FP32', world_size=8,
        images=len(rows), observed_images=count, padding_images=count-len(rows),
        total_gt=sum(len(r['gt_ids']) for r in rows), small_gt=sum(int((r['gt_area'] < 1024).sum()) for r in rows),
        coco_eval_bbox=actual, expected_coco_eval_bbox=expected, max_metric_deviation=deviation,
        state_tensors=1272, strict_load=True, trained=False, finalized_from_cache=cached_only,
        padding_policy='First occurrence in rank order, same as native evaluator; padding predictions need not be query-wise identical',
        matching='Standard pycocotools greedy matching at IoU .5/.75, area all, per-class maxDets100; native top300 query-class predictions',
        cache='records_rank0.pt through records_rank7.pt; all 300 queries at all four stages')
    (root / 'capture_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


class Capture:
    def __init__(self, model):
        self.current = {}
        self.previous = model.first_sampling_observer
        self.model = model
        self.handles = [model.frontend.register_forward_hook(self.frontend),
                        model.decoder.dec_score_head[0].register_forward_hook(self.pre_logits)]
        model.first_sampling_observer = self.observe

    def frontend(self, module, inputs, output):
        ids = output['pool']['selected_local']
        self.current['coarse'] = cpu(output['boxes_unact'].sigmoid())
        self.current['coarse_logits'] = cpu(output['enc_logits'].gather(
            1, ids[..., None].expand(-1, -1, output['enc_logits'].shape[-1])))

    def pre_logits(self, module, inputs, output):
        self.current['pre_logits'] = cpu(output)

    def observe(self, event, data):
        assert data.get('num_denoising', 0) == 0
        if event == 'first_attention':
            for key in ('locations', 'original_locations', 'attention_weights'):
                self.current[key] = cpu(data[key])
        elif event == 'pre_boxes':
            self.current['pre'] = cpu(data['boxes'])
        elif event == 'layer_boxes' and data['layer_index'] == 0:
            self.current['first_g5'] = cpu(data['boxes'])

    def close(self):
        self.model.first_sampling_observer = self.previous
        for handle in self.handles:
            handle.remove()


def coco_matches(records, ann_file, output_dir):
    """Standard COCO greedy matches, only two thresholds/area=all; no extra inference."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    predictions = []
    for row in records:
        scale = row['orig_size'].repeat(2)
        boxes = row['boxes']['final'][row['post_query_ids']] * scale
        boxes[:, 2:] -= boxes[:, :2]
        for box, score, label in zip(boxes.tolist(), row['post_scores'].tolist(), row['post_labels'].tolist()):
            predictions.append(dict(image_id=row['image_id'], bbox=box, score=score, category_id=label))
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(ann_file)
        dt = gt.loadRes(predictions)
        evaluator = COCOeval(gt, dt, 'bbox')
        evaluator.params.imgIds = [r['image_id'] for r in records]
        evaluator.params.iouThrs = np.array([.5, .75])
        evaluator.params.areaRng = [[0., 1e10]]
        evaluator.params.areaRngLbl = ['all']
        evaluator.params.maxDets = [100]
        evaluator.evaluate()
    matched = {str(r['image_id']): {'0.5': [], '0.75': []} for r in records}
    for item in evaluator.evalImgs:
        if item is None:
            continue
        for idx, threshold in enumerate(('0.5', '0.75')):
            matched[str(item['image_id'])][threshold].extend(int(gt_id) for j, gt_id in enumerate(item['gtIds'])
                if item['gtMatches'][idx, j] > 0 and not item['gtIgnore'][j])
    (output_dir / 'coco_matches.json').write_text(json.dumps(matched) + '\n')


@torch.no_grad()
def run(args):
    frozen = Path(args.frozen_source).resolve()
    sys.path.insert(0, str(frozen))
    from src.core import YAMLConfig
    from src.misc import dist_utils
    import src
    assert Path(src.__file__).resolve().is_relative_to(frozen)
    dist_utils.setup_distributed(seed=0)
    assert dist_utils.get_world_size() == 8
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    cfg = YAMLConfig(str(frozen / 'configs/final_boxes40.yml'))
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    options = cfg.yaml_cfg['DFINEBoundaryScore']
    assert options['first_sampling'] and options['use_boundary_score']
    assert not options['second_sampling'] and not options['use_query_content']
    assert cfg.yaml_cfg['DFINETransformer']['num_queries'] == 300
    assert cfg.yaml_cfg['DFINETransformer']['num_layers'] == 6
    assert cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] == 0
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    expected = checkpoint['raw_metrics']['coco_eval_bbox']
    assert abs(expected[0] - .303033556226) < 1e-8
    assert checkpoint['epoch'] == 5 and len(checkpoint['model']) == 1272
    model = cfg.model
    model.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    model.float().to(device).eval().requires_grad_(False)
    assert len(model.refiner.heads) == 6 and model.first_sampling_enabled
    loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    assert len(loader.dataset) == 548
    postprocessor = cfg.postprocessor.to(device).eval()
    evaluator = cfg.evaluator
    evaluator.cleanup()
    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    capture = Capture(model)
    records = []
    try:
        for batch, (samples, targets) in enumerate(loader):
            capture.current = {}
            samples = samples.to(device)
            output = model(samples)
            state = capture.current
            state['final'] = cpu(output['pred_boxes'])
            state['final_logits'] = cpu(output['pred_logits'])
            scores, query_ids, labels = map(cpu, post_indices(output['pred_logits']))
            sizes = torch.stack([t['orig_size'] for t in targets]).to(device)
            results = postprocessor(output, sizes)
            for idx, target in enumerate(targets):
                image_id = int(target['image_id'].item())
                annotations = loader.dataset.coco.loadAnns(loader.dataset.coco.getAnnIds(imgIds=[image_id]))
                gt_ids = annotation_ids(annotations, target, samples.shape[-2:])
                torch.testing.assert_close(scores[idx], cpu(results[idx]['scores']), rtol=0, atol=0)
                torch.testing.assert_close(labels[idx], cpu(results[idx]['labels']), rtol=0, atol=0)
                assert state['locations'][idx].shape == (300, 8, 12, 2)
                torch.testing.assert_close(state['attention_weights'][idx].sum(-1),
                                           torch.ones(300, 8), rtol=1e-5, atol=1e-6)
                row = dict(image_id=image_id, orig_size=cpu(target['orig_size']),
                    gt_ids=gt_ids, gt_labels=cpu(target['labels']), gt_area=cpu(target['area']),
                    gt_boxes=cpu(target['boxes']) / torch.tensor([samples.shape[-1], samples.shape[-2]] * 2),
                    boxes={name: xyxy(state[name][idx]) for name in ('coarse', 'pre', 'first_g5', 'final')},
                    logits={name: state[name + '_logits'][idx] for name in ('coarse', 'pre', 'final')},
                    post_query_ids=query_ids[idx], post_labels=labels[idx], post_scores=scores[idx],
                    **{key: state[key][idx] for key in ('locations', 'original_locations', 'attention_weights')})
                records.append(row)
            evaluator.update({int(t['image_id'].item()): r for t, r in zip(targets, results)})
            if batch % 5 == 0:
                print(json.dumps(dict(batch=batch + 1, batches=len(loader), rank_images=len(records))), flush=True)
    finally:
        capture.close()
    torch.save(records, root / f'records_rank{dist_utils.get_rank()}.pt')
    evaluator.synchronize_between_processes()
    evaluator.accumulate()
    evaluator.summarize()
    actual = evaluator.coco_eval['bbox'].stats.tolist()
    deviation = max(abs(a-b) for a, b in zip(actual, expected))
    assert deviation <= 1e-8, f'Raw 12-metric reproduction failed: {deviation}'
    torch.distributed.barrier()
    if dist_utils.is_main_process():
        finish_records(args, actual, expected, src.__file__)
    torch.distributed.barrier()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--frozen-source', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--finalize-cached', action='store_true')
    args = parser.parse_args()
    if args.finalize_cached:
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        expected = checkpoint['raw_metrics']['coco_eval_bbox']
        assert abs(expected[0] - .303033556226) < 1e-8
        del checkpoint
        finish_records(args, None, expected, str(Path(args.frozen_source).resolve() / 'src/__init__.py'), True)
    else:
        run(args)
