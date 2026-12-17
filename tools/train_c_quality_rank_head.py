#!/usr/bin/env python3
"""Calibrate an independent C ranking head on a frozen C+Q+wide-G5 model."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.misc import dist_utils
from tools.c_quality_rank_head import (
    install_quality_rank_head, final_quality_targets, scalar_quality_vfl,
)
from tools.evaluate_c_native_anchor_pair import evaluate_model
from tools.evaluate_c_reranking_strength import build_model, RecordingLoader, write_json
from tools.train_g5_cache_adaptation_pair import snapshot_frozen_state, check_frozen_state
from tools.train_g5_wide_evidence_full120 import wide_training_context, validate_cache_counts

STEPS, DATA_EPOCH = 200, 85


class RankCapture:
    def __init__(self, model):
        self.features = self.pool = None
        self.targets = None
        self.records = {}
        self.class_aware = model.frontend.quality_rank_head.class_aware
        feature_handle=(model.frontend.boundary_encoder.register_forward_pre_hook(self.capture_raw_features)
                        if model.frontend.quality_rank_head.raw_evidence else
                        model.frontend.fusion.register_forward_hook(self.capture_features))
        self.handles = [feature_handle,
                        model.frontend.register_forward_hook(self.capture_pool)]

    def capture_raw_features(self,module,inputs):
        self.features=inputs[0].detach()

    def capture_features(self, module, inputs, output):
        self.features = output.detach()

    def capture_pool(self, module, inputs, output):
        pool = output['pool']
        self.pool = {key: pool[key].detach() for key in ('logits', 'memory', 'selected_local', 'selection_scores')}
        if self.targets is not None:
            base = pool['logits'].detach().float().amax(-1)
            old = base.argsort(dim=1, descending=True, stable=True)[:, :300]
            selected = pool['selected_local']
            delta = pool['selection_scores'] - base
            for i, target in enumerate(self.targets):
                common = int(torch.isin(selected[i], old[i]).sum())
                self.records[int(target['image_id'])] = dict(common=common, replaced=300-common,
                    unchanged_positions=int((selected[i] == old[i]).sum()),
                    residual_mean=float(delta[i].mean()), residual_abs_mean=float(delta[i].abs().mean()),
                    residual_abs_max=float(delta[i].abs().max()))

    def selected_inputs(self):
        selected = self.pool['selected_local']
        if self.class_aware:
            base = self.pool['logits'].float().gather(1, selected[..., None].expand(-1,-1,self.pool['logits'].shape[-1]))
        else:
            base = self.pool['logits'].float().amax(-1).gather(1, selected)
        features = self.features.gather(1, selected[..., None].expand(-1, -1, self.features.shape[-1])).float()
        memory = self.pool['memory'].gather(1, selected[..., None].expand(-1, -1, self.pool['memory'].shape[-1])).float()
        actual = self.pool['selection_scores'].gather(1, selected)
        return base, features, memory, actual

    def close(self):
        for handle in self.handles:
            handle.remove()


def evaluate_rank(cfg, model, criterion, loader, device, capture):
    capture.records.clear()
    result = evaluate_model(cfg, model, criterion, RecordingLoader(loader, capture), device, DATA_EPOCH)
    shards = dist_utils.all_gather(capture.records)
    if dist_utils.is_main_process():
        records = {}
        for shard in shards:
            records.update(shard)
        if len(records) != 548:
            raise RuntimeError('Ranking statistics must cover 548 unique validation images')
        result['ranking'] = dict(images=548,
            mean_replaced=sum(row['replaced'] for row in records.values())/548,
            images_with_changed_set=sum(row['replaced'] > 0 for row in records.values()),
            mean_unchanged_positions=sum(row['unchanged_positions'] for row in records.values())/548,
            residual_mean=sum(row['residual_mean'] for row in records.values())/548,
            residual_abs_mean=sum(row['residual_abs_mean'] for row in records.values())/548,
            residual_abs_max=max(row['residual_abs_max'] for row in records.values()))
    result.update(scoring_intervention=bool(model.frontend.quality_rank_head.enabled),
                  original_detector_frozen=True,
                  trainable_parameters=sum(p.numel() for p in model.frontend.quality_rank_head.parameters()))
    return result


def train_step(model, parallel_head, criterion, optimizer, capture, images, targets, inspect):
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad(), wide_training_context(model, checkpoint_encoding=False) as context:
        output = model(images)
        indices = criterion.matcher(output, targets)['indices']
        quality, positive = final_quality_targets(output, targets, indices)
        execution = validate_cache_counts(context.report()) if inspect else None
    base, features, memory, actual = capture.selected_inputs()
    logits = parallel_head(base, features, memory)
    class_aware = model.frontend.quality_rank_head.class_aware
    ranking = logits.detach().amax(-1) if class_aware else logits.detach()
    logit_error = float((ranking-actual).abs().max()) if inspect else None
    if inspect and not torch.allclose(ranking, actual, rtol=1e-6, atol=1e-6):
        raise RuntimeError('Training logit must equal the actual selected ranking score')
    normalizer = images.new_tensor(sum(len(target['labels']) for target in targets))
    torch.distributed.all_reduce(normalizer)
    normalizer = float((normalizer/dist_utils.get_world_size()).clamp(min=1))
    if class_aware:
        loss = criterion.loss_labels_vfl(dict(pred_logits=logits, pred_boxes=output['pred_boxes'].detach()),
                                        targets, indices, normalizer)['loss_vfl']
    else:
        loss = scalar_quality_vfl(logits, quality, positive, normalizer,
                                 alpha=criterion.alpha, gamma=criterion.gamma)
    if not bool(torch.isfinite(loss)):
        raise RuntimeError('Nonfinite independent ranking loss')
    loss.backward()
    head = model.frontend.quality_rank_head
    gradients = torch.cat([p.grad.flatten() for p in head.parameters()])
    if not bool(torch.isfinite(gradients).all()) or not float(gradients.norm()) > 0:
        raise RuntimeError('Independent ranking head needs a finite nonzero gradient')
    sync_error = None
    if inspect:
        average = gradients.clone()
        torch.distributed.all_reduce(average)
        average.div_(dist_utils.get_world_size())
        sync_error = float((gradients-average).abs().max())
        if not torch.allclose(gradients, average, atol=1e-7, rtol=1e-5):
            raise RuntimeError('Independent ranking gradients differ across DDP ranks')
        if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
            raise RuntimeError('A frozen detector parameter received a gradient')
    norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.))
    optimizer.step()
    with torch.no_grad():
        total = correct = 0
        for i, ((src, dst), target) in enumerate(zip(indices, targets)):
            total += len(src)
            correct += int((output['pred_logits'][i, src].argmax(-1) == target['labels'][dst]).sum())
        residual = ranking-(base.amax(-1) if class_aware else base)
    return dict(loss=float(loss.detach()), preclip_norm=norm, selected_positives=int(positive.sum()),
        matched_class_correct=correct, matched_count=total,
        mean_matched_iou=float(quality[positive].mean()) if bool(positive.any()) else 0.,
        residual_abs_mean=float(residual.abs().mean()),
        residual_positive_mean=float(residual[positive].mean()) if bool(positive.any()) else 0.,
        residual_negative_mean=float(residual[~positive].mean()) if bool((~positive).any()) else 0.,
        gradient_sync_max_abs=sync_error, selection_logit_max_abs_error=logit_error, execution=execution)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--head-mode', choices=('boundary_linear', 'joint_mlp', 'joint_class_mlp', 'joint_raw_mlp'), default='boundary_linear')
    parser.add_argument('--steps', type=int, choices=(200, 1200), default=200)
    parser.add_argument('--short-reference', type=Path)
    args = parser.parse_args()
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected one full eight-GPU node')
    rank = dist_utils.get_rank()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    torch.distributed.barrier()
    cfg, model, metadata = build_model(args)
    if metadata['epoch'] != DATA_EPOCH:
        raise ValueError('Expected the same epoch86 EMA as previous C diagnostics')
    frozen = snapshot_frozen_state(model)
    head = install_quality_rank_head(model, mode=args.head_mode)
    model.to(device).eval()
    head_parameters = sum(p.numel() for p in head.parameters())
    expected_parameters = dict(boundary_linear=33, joint_mlp=9281, joint_class_mlp=9578, joint_raw_mlp=20545)[args.head_mode]
    if (head_parameters != expected_parameters or
            sum(p.numel() for p in model.parameters() if p.requires_grad) != head_parameters):
        raise RuntimeError('Only the specified independent head may be trainable')
    criterion = cfg.criterion.to(device).eval()
    capture = RankCapture(model)
    val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    val_loader.generator = torch.Generator().manual_seed(100000+rank)
    images, _ = next(iter(val_loader))
    images = images.to(device)
    with torch.no_grad(), wide_training_context(model, checkpoint_encoding=False):
        head.enabled = False
        original = model(images)
        head.enabled = True
        current = model(images)
    if not all(torch.equal(original[key], current[key]) for key in ('pred_logits', 'pred_boxes')):
        raise RuntimeError('Zero-initialized ranking head changed predictions')
    del images, original, current
    initial = evaluate_rank(cfg, model, criterion, val_loader, device, capture)
    deviation = max(abs(a-b) for a,b in zip(initial['metrics12'], metadata['expected_metrics']))
    if deviation != 0:
        raise RuntimeError(f'Initial twelve metrics changed: {deviation}')
    metadata.update(method='independent_final_quality_rank_head', original_detector_frozen=True,
        detector_mode='eval; no DN, auxiliary or original detection losses needed for head-only calibration',
        head_mode=args.head_mode, trainable_parameters=head_parameters,
        attempted_steps=args.steps, data_epoch=DATA_EPOCH, dtype='float32',
        global_batch_size=16, lr=1e-3, weight_decay=0., clip_grad_norm=1., seed=0,
        target='detached final classification Hungarian IoU; selected queries only',
        class_aware_quality=head.class_aware,
        original_pool_logits_unchanged=True, initialization_prediction_exact=True)
    if rank == 0:
        write_json(args.output/'initial_evaluation.json', dict(initial, max_abs_deviation=deviation))
        write_json(args.output/'settings.json', metadata)
    parallel_head = torch.nn.parallel.DistributedDataParallel(head, device_ids=[device.index], broadcast_buffers=False)
    train_loader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
    train_loader.sampler.seed = 0
    train_loader.set_epoch(DATA_EPOCH)
    train_loader.sampler.set_epoch(DATA_EPOCH)
    if len(train_loader) != 404 or train_loader.batch_size != 2:
        raise ValueError('Expected the existing global batch16 training pipeline')
    start = time.monotonic()
    evaluations = {}
    head_initial = {key:value.detach().clone() for key,value in head.state_dict().items()}
    for phase, attempts in (('preflight', 2), ('train', args.steps)):
        head.load_state_dict(head_initial, strict=True)
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0., betas=(.9, .999))
        dist_utils.setup_seed(rank)
        train_loader.generator = torch.Generator().manual_seed(rank)
        iterator = iter(train_loader)
        traces, checks = [], []
        for step in range(attempts):
            try:
                images, targets = next(iterator)
            except StopIteration:
                data_epoch=DATA_EPOCH+step//len(train_loader)
                train_loader.set_epoch(data_epoch)
                train_loader.sampler.set_epoch(data_epoch)
                iterator=iter(train_loader)
                images, targets=next(iterator)
            if images.shape[-2:] != (640, 640):
                raise RuntimeError('Expected the existing fixed640 late-stage training pipeline')
            traces.append([int(target['image_id']) for target in targets])
            images = images.to(device)
            targets = [{key:value.to(device) if isinstance(value, torch.Tensor) else value
                        for key,value in target.items()} for target in targets]
            row = train_step(model, parallel_head, criterion, optimizer, capture,
                             images, targets, inspect=phase == 'preflight')
            row.update(step=step+1, data_epoch=DATA_EPOCH+step//len(train_loader),
                       elapsed_seconds=time.monotonic()-start)
            if phase == 'preflight':
                checks.append(row)
            if rank == 0:
                with (args.output/f'{phase}_metrics.jsonl').open('a') as f:
                    f.write(json.dumps(row, allow_nan=False)+'\n')
                if step == 0 or (step+1)%20 == 0:
                    print(json.dumps(dict(phase=phase, **row)), flush=True)
            del images, targets
            if phase == 'train' and step+1 in (100, 200, 600, 1200):
                result = evaluate_rank(cfg, model, criterion, val_loader, device, capture)
                if step+1==200 and args.short_reference is not None:
                    previous=json.loads(args.short_reference.read_text())
                    if result['metrics12'] != previous['metrics12']:
                        raise RuntimeError('The first 200 steps did not reproduce the completed short run')
                    result['previous_200_step_metrics_exact']=True
                evaluations[str(step+1)] = result
                if rank == 0:
                    write_json(args.output/f'evaluation_step_{step+1}.json', result)
                    torch.save(dict(model={key:value.detach().cpu() for key,value in model.state_dict().items()},
                        step=step+1, initialization=metadata), args.output/f'model_step_{step+1}.pth')
        local = dict(rank=rank, successful_updates=attempts, skipped_updates=0, checks=checks, input_trace=traces)
        gathered = dist_utils.all_gather(local)
        if rank == 0:
            write_json(args.output/f'{phase}.json', dict(passed=True, phase=phase, ranks=gathered,
                discarded_updates=phase == 'preflight', successful_updates=attempts))
    check_frozen_state(model, frozen)
    head.enabled = False
    disabled = evaluate_rank(cfg, model, criterion, val_loader, device, capture)
    if disabled['metrics12'] != initial['metrics12']:
        raise RuntimeError('Frozen-detector OFF must exactly reproduce the initial twelve metrics')
    head.enabled = True
    if rank == 0:
        write_json(args.output/'off_evaluation.json', disabled)
        report = dict(passed=True, initialization=metadata, initial=initial, evaluations=evaluations, off=disabled,
            on_minus_off_points={key:[100*(a-b) for a,b in zip(result['metrics12'], disabled['metrics12'])]
                                 for key,result in evaluations.items()},
            frozen_state_exact=True, off_metrics_exact=True, elapsed_seconds=time.monotonic()-start)
        write_json(args.output/'final_comparison.json', report)
        print(json.dumps(dict(passed=True, on_minus_off_points=report['on_minus_off_points'])), flush=True)
    capture.close()
    dist_utils.cleanup()


if __name__ == '__main__':
    main()
