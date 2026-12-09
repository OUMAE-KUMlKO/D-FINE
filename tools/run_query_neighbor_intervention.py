#!/usr/bin/env python3
"""GT-assisted causal diagnostic; frozen raw model, no training or new sampling."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_query_representation import Capture, annotation_ids, cpu, post_indices, xyxy
from query_neighbor_intervention import build_interventions
from query_representation_metrics import box_iou

ARMS = ('baseline', 'neighbor', 'background')


class InterventionCapture(Capture):
    def __init__(self, model):
        super().__init__(model)
        self.handles.append(model.decoder.decoder.layers[0].register_forward_hook(self.first_query))

    def frontend(self, module, inputs, output):
        super().frontend(module, inputs, output)
        self.current['content'] = cpu(output['content'])
        self.current['selected'] = cpu(output['pool']['selected_local'])

    def first_query(self, module, inputs, output):
        self.current['first_query'] = cpu(output)


class CoreIntervention:
    def __init__(self, attention):
        self.attention = attention
        self.original = attention.ms_deformable_attn_core
        attention.ms_deformable_attn_core = self.forward
        self.arm = 'baseline'
        self.calls = 0
        self.plan = None

    def forward(self, value, shapes, locations, weights, points):
        self.calls += 1
        if self.arm == 'baseline':
            return self.original(value, shapes, locations, weights, points)
        assert torch.equal(locations, self.locations)
        assert torch.equal(weights, self.weights)
        return self.original(value, shapes, locations, self.plan[self.arm], points)

    def prepare(self, baseline, matched_boxes, eligible, targets, device):
        self.locations = baseline['locations'].to(device)
        self.weights = baseline['attention_weights'].to(device)
        self.plan = build_interventions(self.locations, self.weights, matched_boxes.to(device),
            eligible.to(device), [t.to(device) for t in targets], strength=.5)
        assert torch.isfinite(self.plan['neighbor']).all() and torch.isfinite(self.plan['background']).all()
        offset = 0
        for level, count in enumerate((3, 6, 3)):
            reference = self.weights[..., offset:offset+count]
            for arm in ('neighbor', 'background'):
                removal = (reference - self.plan[arm][..., offset:offset+count]).sum(-1)
                torch.testing.assert_close(removal, self.plan['removed_mass'][..., level], rtol=1e-5, atol=1e-7)
            offset += count

    def close(self):
        self.attention.ms_deformable_attn_core = self.original


def fixed_correspondence(coarse, targets, input_hw):
    boxes, eligible = torch.zeros_like(coarse), torch.zeros(coarse.shape[:2], dtype=torch.bool)
    records, gt_boxes = [], []
    scale = torch.tensor([input_hw[1], input_hw[0]] * 2)
    for i, target in enumerate(targets):
        gt = cpu(target['boxes']) / scale
        gt_boxes.append(gt)
        iou = box_iou(xyxy(coarse[i]), gt)
        q, g = linear_sum_assignment(iou, maximize=True)
        fixed = torch.full((len(gt),), -1, dtype=torch.long)
        quality = torch.zeros(len(gt))
        fixed[g] = torch.from_numpy(q)
        quality[g] = torch.from_numpy(iou[q, g]).float()
        boxes[i, q] = gt[g]
        eligible[i, q] = (cpu(target['area'])[g] < 1024) & (quality[g] >= .3)
        records.append(dict(fixed_query_ids=fixed, fixed_coarse_iou=quality))
    return boxes, eligible, records, gt_boxes


@torch.no_grad()
def run(args):
    frozen = Path(args.frozen_source).resolve()
    sys.path.insert(0, str(frozen))
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.data.dataset.coco_eval import CocoEvaluator
    import src
    assert Path(src.__file__).resolve().is_relative_to(frozen)
    dist_utils.setup_distributed(seed=0)
    assert dist_utils.get_world_size() == 8
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    cfg = YAMLConfig(str(frozen / 'configs/final_boxes40.yml'))
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    assert cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] == 0
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    expected = checkpoint['raw_metrics']['coco_eval_bbox']
    assert abs(expected[0] - .303033556226) < 1e-8 and checkpoint['epoch'] == 5
    assert len(checkpoint['model']) == 1272
    model = cfg.model
    model.load_state_dict(checkpoint['model'], strict=True)
    del checkpoint
    model.float().to(device).eval().requires_grad_(False)
    assert len(model.refiner.heads) == 6 and model.decoder.num_queries == 300
    assert model.first_sampling_enabled and not model.second_sampling_enabled
    assert model.frontend.content_head is None
    loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    assert len(loader.dataset) == 548
    postprocessor = cfg.postprocessor.to(device).eval()
    evaluators = {arm: CocoEvaluator(loader.dataset.coco, ['bbox']) for arm in ARMS}
    capture = InterventionCapture(model)
    intervention = CoreIntervention(model.decoder.decoder.layers[0].cross_attn)
    root = Path(args.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    records = []
    try:
        for batch, (samples, targets) in enumerate(loader):
            samples = samples.to(device)
            sizes = torch.stack([t['orig_size'] for t in targets]).to(device)
            states = {}
            baseline = None
            for arm in ARMS:
                intervention.arm, intervention.calls = arm, 0
                capture.current = {}
                output = model(samples)
                current = capture.current
                assert intervention.calls == 1
                current['final'] = cpu(output['pred_boxes'])
                current['final_logits'] = cpu(output['pred_logits'])
                if arm == 'baseline':
                    baseline = current
                    matched_boxes, eligible, fixed, gt_boxes = fixed_correspondence(
                        baseline['coarse'], targets, samples.shape[-2:])
                    intervention.prepare(baseline, matched_boxes, eligible, gt_boxes, device)
                    removed = cpu(intervention.plan['removed_mass'])
                else:
                    for key in ('coarse', 'coarse_logits', 'content', 'selected',
                                'locations', 'original_locations', 'attention_weights'):
                        assert torch.equal(current[key], baseline[key]), f'Protected input changed: {arm}/{key}'
                scores, query_ids, labels = map(cpu, post_indices(output['pred_logits']))
                results = postprocessor(output, sizes)
                for i, result in enumerate(results):
                    assert torch.equal(scores[i], cpu(result['scores']))
                    assert torch.equal(labels[i], cpu(result['labels']))
                evaluators[arm].update({int(t['image_id'].item()): r for t, r in zip(targets, results)})
                query_difference = (current['first_query'] - baseline['first_query']).norm(dim=-1)
                relative = query_difference / baseline['first_query'].norm(dim=-1).clamp_min(1e-12)
                states[arm] = [dict(
                    boxes={stage: xyxy(current[stage][i]) for stage in ('pre', 'first_g5', 'final')},
                    logits={stage: current[stage+'_logits'][i] for stage in ('pre', 'final')},
                    post_query_ids=query_ids[i], post_scores=scores[i], post_labels=labels[i],
                    first_query_relative_l2=relative[i]) for i in range(len(targets))]
            for i, target in enumerate(targets):
                image_id = int(target['image_id'].item())
                annotations = loader.dataset.coco.loadAnns(loader.dataset.coco.getAnnIds(imgIds=[image_id]))
                records.append(dict(image_id=image_id, orig_size=cpu(target['orig_size']),
                    gt_ids=annotation_ids(annotations, target, samples.shape[-2:]),
                    gt_boxes=gt_boxes[i], gt_labels=cpu(target['labels']), gt_area=cpu(target['area']),
                    eligible=eligible[i], removed_mass=removed[i], **fixed[i],
                    states={arm: states[arm][i] for arm in ARMS}))
            if batch % 5 == 0:
                print(json.dumps(dict(batch=batch+1, batches=len(loader), rank_images=len(records))), flush=True)
    finally:
        intervention.close()
        capture.close()
    torch.save(records, root / f'records_rank{dist_utils.get_rank()}.pt')
    metrics = {}
    for arm in ARMS:
        evaluators[arm].synchronize_between_processes()
        evaluators[arm].accumulate()
        evaluators[arm].summarize()
        metrics[arm] = evaluators[arm].coco_eval['bbox'].stats.tolist()
    assert len(metrics['baseline']) == len(expected)
    deviation = max(abs(a-b) for a, b in zip(metrics['baseline'], expected))
    assert deviation <= 1e-8, deviation
    if dist_utils.is_main_process():
        report = dict(passed=True, component='model', checkpoint=str(Path(args.checkpoint).resolve()),
            frozen_source=str(frozen), original_state_tensors=1272, precision='FP32', world_size=8,
            metrics=metrics, baseline_max_metric_deviation=deviation, trained=False,
            gt_assisted_intervention=True, deployable=False, strength=.5,
            intervention='Per query/head/level remove 0.5*min(neighbor_mass,background_mass), no renormalization',
            eligibility='Fixed coarse max-total-IoU Hungarian match; original GT area<1024 and matched coarse IoU>=0.3',
            invariants='C content/selection/coarse logits+boxes, attention locations and original weights exactly equal across all arms; equal removed mass per head/level',
            metric_deltas_pp={f'{a}_minus_{b}':[100*(x-y) for x,y in zip(metrics[a],metrics[b])]
                for a,b in (('neighbor','baseline'),('background','baseline'),('neighbor','background'))})
        (root/'run_report.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report),flush=True)
    torch.distributed.barrier()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--frozen-source', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    run(parser.parse_args())
