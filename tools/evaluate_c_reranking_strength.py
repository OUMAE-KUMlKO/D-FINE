#!/usr/bin/env python3
"""Same-checkpoint C scoring intervention with intact Q and shared wide G5."""
import argparse
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.c_reranking_strength import CScoreStrength
from tools.c_selection_diagnostic_stats import summarize_selection


def write_json(path, result):
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def build_model(args):
    from src.core import YAMLConfig
    from tools.query_boundary_content_live import install_boundary_content

    cfg = YAMLConfig(str(args.config))
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    torch.manual_seed(0)
    model = cfg.model
    install_boundary_content(model)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    epoch = checkpoint['epoch']
    expected = next(json.loads(line) for line in args.reference.open()
                    if json.loads(line)['epoch'] == epoch)['metrics']['coco_eval_bbox']
    state = checkpoint['ema']['module']
    model.load_state_dict(state, strict=True)
    if (len(state) != 1284 or len(model.refiner.heads) != 6
            or not model.first_sampling_enabled or not model.boundary_content.enabled
            or model.frontend.num_queries != 300 or model.frontend.pool_size != 1200
            or model.frontend.content_head is not None):
        raise ValueError('Expected C + full first-layer Q + six wide G5 layers')
    model.float().eval().requires_grad_(False)
    model.checkpoint_strips = False
    return cfg, model, dict(epoch=epoch, completed_epochs=epoch+1, component='ema.module',
        state_tensors=len(state), strict_load=True, expected_metrics=expected,
        checkpoint=str(args.checkpoint.resolve()), config=str(args.config.resolve()), source=str(ROOT))


class SelectionRecorder:
    def __init__(self):
        self.alpha = None
        self.targets = None
        self.records = {}

    def capture(self, module, inputs, output):
        if self.targets is None:
            return
        pool = output['pool']
        for index, target in enumerate(self.targets):
            image_id = int(target['image_id'])
            ids = pool['ids'][index].detach().cpu()
            boxes = pool['boxes'][index].detach().cpu()
            selected = pool['selected_local'][index].detach().cpu()
            if image_id not in self.records:
                self.records[image_id] = dict(ids=ids, boxes=boxes, selected={})
            record = self.records[image_id]
            if not torch.equal(ids, record['ids']) or not torch.equal(boxes, record['boxes']):
                raise RuntimeError('C strength must not change pool identities or coarse boxes')
            record['selected'][self.alpha] = selected


class RecordingLoader:
    def __init__(self, loader, recorder):
        self.loader, self.recorder = loader, recorder

    def __len__(self):
        return len(self.loader)

    def __getattr__(self, name):
        return getattr(self.loader, name)

    def __iter__(self):
        try:
            for samples, targets in self.loader:
                self.recorder.targets = targets
                yield samples, targets
        finally:
            self.recorder.targets = None


def annotation_boxes(coco, image_id):
    image = coco.imgs[image_id]
    w, h = image['width'], image['height']
    boxes, small = [], []
    for annotation in coco.imgToAnns[image_id]:
        if annotation.get('iscrowd', 0):
            continue
        x, y, width, height = annotation['bbox']
        box = [max(0, min(w, x)), max(0, min(h, y)),
               max(0, min(w, x+width)), max(0, min(h, y+height))]
        if box[2] <= box[0] or box[3] <= box[1]:
            continue
        boxes.append([box[0]/w, box[1]/h, box[2]/w, box[3]/h])
        small.append(annotation['area'] < 32**2)
    return torch.tensor(boxes, dtype=torch.float64).reshape(-1, 4), torch.tensor(small, dtype=torch.bool)


def add_counts(first, second):
    if isinstance(second, dict):
        return {key: add_counts(first.get(key, {} if isinstance(value, dict) else 0), value)
                for key, value in second.items()}
    return first + second


def aggregate_records(all_records, coco):
    records = {}
    for shard in all_records:
        for image_id, record in shard.items():
            records.setdefault(image_id, record)
    if len(records) != 548:
        raise ValueError(f'Expected 548 unique images, got {len(records)}')
    aggregate = {}
    for image_id, record in records.items():
        if set(record['selected']) != {'0', '0.5', '1'}:
            raise ValueError('Missing actual forward selection for an alpha')
        boxes = record['boxes']
        xyxy = torch.cat((boxes[:, :2]-boxes[:, 2:]/2, boxes[:, :2]+boxes[:, 2:]/2), dim=-1)
        gt, small = annotation_boxes(coco, image_id)
        row = summarize_selection(xyxy, record['selected'], gt, small)
        aggregate = add_counts(aggregate, row)
    return aggregate


def run_accuracy(cfg, model, metadata, args):
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate
    from tools.train_g5_wide_evidence_full120 import wide_training_context, validate_cache_counts

    if dist_utils.get_world_size() != 8:
        raise ValueError('Use one 8-GPU node for the existing evaluation batch protocol')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    model.to(device)
    loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    if len(loader.dataset) != 548 or loader.batch_size != 4:
        raise ValueError('Expected 548 validation images and four images per GPU')
    criterion = cfg.criterion.to(device).eval()
    postprocessor = cfg.postprocessor.to(device).eval()
    recorder = SelectionRecorder()
    wrapped = RecordingLoader(loader, recorder)
    handle = model.frontend.register_forward_hook(recorder.capture)
    results = dict(metadata, passed=False, training_steps=0, world_size=8,
                   global_batch_size=32, images=548, cases={})
    try:
        for alpha in (1, .5, 0):
            label = str(alpha)
            recorder.alpha = label
            with wide_training_context(model, checkpoint_encoding=False) as context:
                with torch.no_grad(), torch.autocast('cuda', enabled=False):
                    if alpha == 1:
                        images = next(iter(loader))[0].to(device)
                        baseline = model(images)
                        with CScoreStrength(model.frontend, 1):
                            identity = model(images)
                        if not all(torch.equal(baseline[key], identity[key])
                                   for key in ('pred_logits', 'pred_boxes')):
                            raise RuntimeError('Alpha=1 must exactly preserve original predictions')
                        del images, baseline, identity
                    with CScoreStrength(model.frontend, alpha):
                        metrics, evaluator = evaluate(model, criterion, postprocessor, wrapped,
                            cfg.evaluator, device, metadata['epoch'], use_wandb=False)
                execution = validate_cache_counts(context.report())
            actual = list(map(float, metrics['coco_eval_bbox']))
            if not all(torch.isfinite(torch.tensor(actual))) or len(actual) != 12:
                raise RuntimeError('Expected twelve finite COCO metrics')
            unique_ids = evaluator.coco_eval['bbox'].params.imgIds
            if len(set(map(int, unique_ids))) != 548:
                raise RuntimeError('Evaluation must include all 548 unique images')
            delta = [100*(a-b) for a,b in zip(actual, metadata['expected_metrics'])]
            if alpha == 1 and max(map(abs, delta)) > 1e-6:
                raise RuntimeError(f'Original EMA metrics failed to reproduce: {delta}')
            results['cases'][label] = dict(metrics12=actual, delta_points=delta,
                execution=execution, original_prediction_exact=True if alpha == 1 else None)
            if dist_utils.is_main_process():
                write_json(args.output / f'alpha_{label}.json', results['cases'][label])
                print(json.dumps(dict(alpha=alpha, AP=100*actual[0], APs=100*actual[3],
                                      delta_AP=delta[0], delta_APs=delta[3])), flush=True)
    finally:
        handle.remove()
    all_records = [None] * dist_utils.get_world_size()
    torch.distributed.all_gather_object(all_records, recorder.records)
    if dist_utils.is_main_process():
        results['candidate_coverage'] = aggregate_records(all_records, loader.dataset.coco)
        results['passed'] = True
        write_json(args.output / 'report.json', results)
        print(json.dumps(dict(passed=True, report=str(args.output/'report.json'))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=('cpu', 'accuracy'), required=True)
    args = parser.parse_args()
    from src.misc import dist_utils
    if args.phase == 'accuracy':
        dist_utils.setup_distributed(seed=0)
    if dist_utils.is_main_process():
        args.output.mkdir(parents=True, exist_ok=False)
    if args.phase == 'accuracy':
        torch.distributed.barrier()
    cfg, model, metadata = build_model(args)
    if args.phase == 'cpu':
        write_json(args.output/'report.json', dict(metadata, passed=True, phase='cpu'))
        print(json.dumps(dict(passed=True, state_tensors=metadata['state_tensors'],
                              epoch=metadata['epoch'], component=metadata['component'])), flush=True)
    else:
        run_accuracy(cfg, model, metadata, args)
        dist_utils.cleanup()


if __name__ == '__main__':
    main()
