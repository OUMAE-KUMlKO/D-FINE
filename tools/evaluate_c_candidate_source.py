#!/usr/bin/env python3
"""Observe native G5+Q candidate geometry without changing decoder inputs."""
import argparse
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.c_selection_diagnostic_stats import summarize_selection
from tools.evaluate_c_reranking_strength import RecordingLoader, add_counts, annotation_boxes, write_json


def build_native_model(args):
    from src.core import YAMLConfig
    from tools.query_ablation_no_g5 import NativeQueryFrontEnd
    from tools.query_g5_ablation import configure_g5_query_ablation

    cfg = YAMLConfig(str(args.config))
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    torch.manual_seed(0)
    model = configure_g5_query_ablation(cfg.model)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    epoch = checkpoint['epoch']
    expected = next(json.loads(line) for line in args.reference.open()
                    if json.loads(line)['epoch'] == epoch)['metrics']['coco_eval_bbox']
    state = checkpoint['ema']['module']
    model.load_state_dict(state, strict=True)
    if (len(state) != 1278 or not isinstance(model.frontend, NativeQueryFrontEnd)
            or model.frontend.use_boundary_score or model.frontend.pool_size != 300
            or len(model.refiner.heads) != 6 or not model.first_sampling_enabled
            or not model.boundary_content.enabled):
        raise ValueError('Expected native Top300 + full first-layer Q + six shared wide G5 layers')
    model.float().eval().requires_grad_(False)
    model.checkpoint_strips = False
    return cfg, model, dict(epoch=epoch, completed_epochs=epoch+1, component='ema.module',
        state_tensors=len(state), strict_load=True, expected_metrics=expected,
        checkpoint=str(args.checkpoint.resolve()), config=str(args.config.resolve()), source=str(ROOT))


class NativeCandidateRecorder:
    def __init__(self):
        self.targets = None
        self.records = {}

    @torch.no_grad()
    def capture(self, _module, inputs, output):
        if self.targets is None:
            return
        memory, logits, anchors, _feature, bbox_head, _score_head, _shapes = inputs
        native = output['pool']['ids']
        scores = logits.amax(-1)
        if (native.shape[1] != 300 or memory.shape[1] < 1200
                or not torch.equal(native, scores.topk(300, dim=1).indices)):
            raise RuntimeError('Observer requires the actual native Top300 order and at least 1200 candidates')
        mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, native, True)
        extra = scores.masked_fill(mask, -torch.inf).topk(900, dim=1).indices
        extra_memory = memory.gather(1, extra[..., None].expand(-1, -1, memory.shape[-1]))
        extra_anchors = anchors.expand(memory.shape[0], -1, -1).gather(
            1, extra[..., None].expand(-1, -1, 4))
        extra_boxes = (bbox_head(extra_memory) + extra_anchors).sigmoid()
        # Reuse the exact boxes already sent to the native initializer.
        boxes = torch.cat((output['enc_boxes'], extra_boxes), dim=1).detach().cpu()
        pool_ids = torch.cat((native, extra), dim=1).detach().cpu()
        for index, target in enumerate(self.targets):
            image_id = int(target['image_id'])
            record = dict(boxes=boxes[index], ids=pool_ids[index])
            if image_id in self.records:
                previous = self.records[image_id]
                if not torch.equal(record['ids'], previous['ids']) or not torch.equal(record['boxes'], previous['boxes']):
                    raise RuntimeError('Repeated observation of the same image must preserve candidate geometry')
            self.records[image_id] = record
        # A forward hook returning None leaves every decoder input untouched.


def summarize_records(shards, coco):
    records = {}
    for shard in shards:
        for image_id, record in shard.items():
            records.setdefault(image_id, record)
    if len(records) != 548:
        raise RuntimeError(f'Expected 548 unique validation images, got {len(records)}')
    aggregate = {}
    native = torch.arange(300)
    for image_id, record in records.items():
        boxes = record['boxes']
        xyxy = torch.cat((boxes[:, :2]-boxes[:, 2:]/2, boxes[:, :2]+boxes[:, 2:]/2), dim=-1)
        gt, small = annotation_boxes(coco, image_id)
        # The existing tested helper requires reference keys; all three refer
        # to the same native selection here, not to three interventions.
        statistics = summarize_selection(xyxy, {label: native for label in ('0', '0.5', '1')}, gt, small)
        row = {key: statistics[key] for key in ('images', 'gt_count', 'pool_count', 'pool')}
        row['native300'] = statistics['selections']['0']
        aggregate = add_counts(aggregate, row)
    return aggregate


def compare_sources(native, c_report):
    c = c_report['candidate_coverage']
    if not c_report['passed'] or native['gt_count'] != c['gt_count'] or native['images'] != c['images']:
        raise ValueError('C reference must pass and use exactly the same GT population')
    rows = []
    for label, values in (
            ('without_C/native300', native['native300']),
            ('without_C/pool1200', native['pool']),
            ('C_trained/native300', c['selections']['0']),
            ('C_trained/C_selected300', c['selections']['1']),
            ('C_trained/pool1200', c['pool'])):
        row = dict(candidate_group=label, mean_max_iou={}, covered=values['covered'], coverage_fraction={})
        for group in ('all', 'small'):
            count = native['gt_count'][group]
            row['mean_max_iou'][group] = values['max_iou_sum'][group] / count if count else None
        for threshold, counts in values['covered'].items():
            row['coverage_fraction'][threshold] = {
                group: counts[group] / native['gt_count'][group] if native['gt_count'][group] else None
                for group in ('all', 'small')}
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--c-reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate
    from tools.train_g5_wide_evidence_full120 import wide_training_context, validate_cache_counts

    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected one complete eight-GPU node')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    if dist_utils.is_main_process():
        args.output.mkdir(parents=True, exist_ok=False)
    torch.distributed.barrier()
    cfg, model, metadata = build_native_model(args)
    model.to(device)
    loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    if len(loader.dataset) != 548 or loader.batch_size != 4:
        raise ValueError('Expected 548 validation images and global validation batch32')
    criterion = cfg.criterion.to(device).eval()
    postprocessor = cfg.postprocessor.to(device).eval()
    recorder = NativeCandidateRecorder()
    handle = model.frontend.register_forward_hook(recorder.capture)
    try:
        with wide_training_context(model, checkpoint_encoding=False) as context:
            with torch.no_grad(), torch.autocast('cuda', enabled=False):
                images, targets = next(iter(loader))
                images = images.to(device)
                baseline = model(images)
                recorder.targets = targets
                observed = model(images)
                recorder.targets = None
                if not all(torch.equal(baseline[key], observed[key]) for key in ('pred_logits', 'pred_boxes')):
                    raise RuntimeError('Candidate observation must exactly preserve native predictions')
                del images, targets, baseline, observed
                metrics, evaluator = evaluate(model, criterion, postprocessor, RecordingLoader(loader, recorder),
                    cfg.evaluator, device, metadata['epoch'], use_wandb=False)
            execution = validate_cache_counts(context.report())
    finally:
        handle.remove()
        recorder.targets = None
    actual = list(map(float, metrics['coco_eval_bbox']))
    if len(actual) != 12 or not torch.isfinite(torch.tensor(actual)).all():
        raise RuntimeError('Expected twelve finite COCO metrics')
    delta = [100*(value-expected) for value, expected in zip(actual, metadata['expected_metrics'])]
    if max(map(abs, delta)) > 1e-6:
        raise RuntimeError(f'Native G5+Q EMA metrics failed to reproduce: {delta}')
    if len(set(map(int, evaluator.coco_eval['bbox'].params.imgIds))) != 548:
        raise RuntimeError('Accuracy evaluation must include 548 unique images')
    shards = [None] * 8
    torch.distributed.all_gather_object(shards, recorder.records)
    if dist_utils.is_main_process():
        coverage = summarize_records(shards, loader.dataset.coco)
        c_report = json.loads(args.c_reference.read_text())
        comparison = compare_sources(coverage, c_report)
        report = dict(metadata, passed=True, training_steps=0, images=548, world_size=8, global_batch_size=32,
            original_prediction_exact=True, metrics12=actual, delta_points=delta, execution=execution,
            candidate_coverage=coverage, comparison=comparison, c_reference=str(args.c_reference.resolve()),
            candidate_source='Native Top300 in original order; append the strongest 900 excluded candidates. '
                             'First 300 boxes reuse encoder output exactly; only extra 900 boxes are computed.',
            scope='Class-agnostic geometric coverage across separately trained EMA checkpoints. '
                  'This is descriptive candidate-source evidence, not causal attribution to C or its supervision.')
        write_json(args.output/'report.json', report)
        write_json(args.output/'comparison.json', dict(gt_count=coverage['gt_count'], rows=comparison))
        print('candidate_group | small covered@0.5 | small coverage@0.5 | small mean maxIoU', flush=True)
        for row in comparison:
            print(f"{row['candidate_group']} | {row['covered']['0.5']['small']} | "
                  f"{row['coverage_fraction']['0.5']['small']:.6f} | {row['mean_max_iou']['small']:.6f}", flush=True)
        print(json.dumps(dict(passed=True, AP=100*actual[0], APs=100*actual[3], report=str(args.output/'report.json'))), flush=True)
    dist_utils.cleanup()


if __name__ == '__main__':
    main()
