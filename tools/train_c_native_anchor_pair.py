#!/usr/bin/env python3
"""Paired 200-step full-detector probe of C's native-score VFL anchoring."""
import argparse
from contextlib import ExitStack
import copy
import json
import math
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.core import YAMLConfig
from src.misc import dist_utils
from tools.c_native_score_anchor import CNativeScoreAnchor
from tools.evaluate_c_native_anchor_pair import evaluate_model
from tools.evaluate_c_reranking_strength import write_json
from tools.final_only_sampling_gradient import FinalOnlySamplingGradient
from tools.query_boundary_content_live import install_boundary_content
from tools.train_boundary_query import guard_raw_losses
from tools.train_query_full80 import criterion_fp32_inputs
from tools.train_g5_cache_adaptation_pair import (
    capture_torch_rng, restore_torch_rng, same_torch_rng,
    snapshot_frozen_state, check_frozen_state, paired_optimizer_step,
)
from tools.train_g5_wide_evidence_full120 import (
    freeze_unused_encoders, wide_training_context, validate_cache_counts, evaluation_parameters,
)

ARMS = ('control', 'anchored')
WEIGHTS = dict(control=0., anchored=.5)
STEPS, DATA_EPOCH = 200, 85


def training_mode(model):
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def build_pair(args, device):
    cfg = YAMLConfig(str(args.config))
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    torch.manual_seed(getattr(args, 'seed', 0))
    raw = cfg.model
    install_boundary_content(raw)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    state = checkpoint['ema']['module']
    if checkpoint['epoch'] != 85 or len(state) != 1284:
        raise ValueError('Expected the diagnosed epoch86 C+Q+wide G5 EMA')
    raw.load_state_dict(state, strict=True)
    if freeze_unused_encoders(raw) != 249920:
        raise ValueError('Unexpected inactive later G5 encoders')
    raw.float()
    models = dict(control=raw, anchored=copy.deepcopy(raw))
    if any(not torch.equal(value, models['anchored'].state_dict()[key])
           for key, value in raw.state_dict().items()):
        raise RuntimeError('Initial paired model states differ')
    expected = next(json.loads(line)['metrics']['coco_eval_bbox']
                    for line in args.reference.open() if json.loads(line)['epoch'] == 85)
    metadata = dict(checkpoint=str(args.checkpoint.resolve()), initialization_component='ema.module',
        source_epoch=85, source_completed_epochs=86, expected_metrics=expected,
        state_tensors=1284, strict_load=True, initial_pair_state_exact=True,
        new_ema=False, evaluation_component='model', optimizer_state_loaded=False,
        source=str(ROOT), seed=getattr(args, 'seed', 0), attempted_steps=STEPS, data_epoch=DATA_EPOCH,
        train_batch_size=16, val_batch_size=32, main_lr=1e-5, backbone_lr=5e-7,
        all_original_active_parameters_trainable=True, batch_norm_statistics_frozen=True)
    del checkpoint, state
    criteria = dict(control=cfg.criterion, anchored=copy.deepcopy(cfg.criterion))
    frozen, optimizers = {}, {}
    for arm, model in models.items():
        frozen[arm] = snapshot_frozen_state(model)
        model.to(device)
        criterion = criteria[arm].to(device)
        criterion.register_forward_pre_hook(criterion_fp32_inputs, with_kwargs=True)
        guard_raw_losses(criterion)
        settings = cfg.yaml_cfg['optimizer']
        groups = YAMLConfig.get_optim_params(settings, model)
        for group in groups:
            if 'lr' in group:
                group['lr'] *= .04
        optimizers[arm] = torch.optim.AdamW(groups, lr=1e-5,
            weight_decay=settings['weight_decay'], betas=tuple(settings['betas']))
        assigned = [id(parameter) for group in optimizers[arm].param_groups for parameter in group['params']]
        if len(assigned) != len(set(assigned)) or set(assigned) != {
                id(parameter) for parameter in model.parameters() if parameter.requires_grad}:
            raise RuntimeError('Each active parameter must enter the optimizer exactly once')
    metadata['trainable_parameters'] = sum(parameter.numel() for parameter in raw.parameters()
                                           if parameter.requires_grad)
    return cfg, models, criteria, frozen, optimizers, metadata


def gradient_norm(model, prefix):
    values = [parameter.grad.detach().float().square().sum()
              for name, parameter in model.named_parameters()
              if name.startswith(prefix) and parameter.grad is not None]
    return float(torch.stack(values).sum().sqrt()) if values else 0.


def gradient_norm_log(norm):
    """Represent an allowed AMP gradient overflow without emitting invalid JSON."""
    finite = math.isfinite(norm)
    kind = None if finite else ('nan' if math.isnan(norm) else ('inf' if norm > 0 else '-inf'))
    return dict(preclip_norm=norm if finite else None, preclip_norm_finite=finite,
                preclip_norm_nonfinite=kind)


def train_batch(models, parallel, criteria, optimizers, scalers, routes, anchors,
                images, targets, step, inspect=False):
    rng_before = capture_torch_rng()
    rows, signatures = {}, {}
    finite = True
    for arm in ARMS:
        if arm == 'anchored':
            restore_torch_rng(rng_before)
        model, criterion = models[arm], criteria[arm]
        training_mode(model)
        criterion.train()
        optimizer, scaler = optimizers[arm], scalers[arm]
        optimizer.zero_grad(set_to_none=True)
        with wide_training_context(model, checkpoint_encoding=True) as execution:
            with torch.autocast('cuda'):
                predictions = parallel[arm](images, targets=targets)
            stats = model.boundary_content.last_stats
            if not stats['dn_exact'] or stats['dn_queries'] <= 0 or not stats['enabled']:
                raise RuntimeError('The full Q and untouched DN prefix must remain active')
            with torch.autocast('cuda', enabled=False):
                losses = criterion(predictions, targets, epoch=DATA_EPOCH, step=step,
                    global_step=DATA_EPOCH*404+step, epoch_step=404)
            if not any('_dn_' in key for key in losses) or not any('_aux_' in key for key in losses):
                raise RuntimeError('Full auxiliary and DN losses are required')
            if any(float(value.detach()) != 0 for key, value in losses.items() if 'loss_ddf' in key):
                raise RuntimeError('DDF must remain disabled')
            if step == 0:
                signatures[arm] = dict(pred_boxes=predictions['pred_boxes'].detach().cpu(),
                    pred_logits=predictions['pred_logits'].detach().cpu(),
                    losses={key: value.detach().cpu() for key, value in losses.items()})
            objective = sum(losses.values())
            if not bool(torch.isfinite(objective)):
                raise RuntimeError('Nonfinite full loss before either optimizer updates')
            routes[arm].prepare(losses, scaler.get_scale())
            scaler.scale(objective).backward()
            if inspect:
                cache_report = validate_cache_counts(execution.report())
        scaler.unscale_(optimizer)
        if inspect:
            expected_sampler = routes[arm].last_target.clone()
            torch.distributed.all_reduce(expected_sampler)
            expected_sampler.div_(dist_utils.get_world_size()*scaler.get_scale())
            if not torch.allclose(model.first_sampling_head.projection.weight.grad,
                                  expected_sampler, rtol=1e-4, atol=1e-6):
                raise RuntimeError('The original sampler final-localization gradient rule changed')
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), .1))
        finite = finite and math.isfinite(norm)
        rows[arm] = dict(loss=float(objective.detach()), **gradient_norm_log(norm),
                         anchor=dict(anchors[arm].last_stats), dn_queries=stats['dn_queries'])
        if inspect:
            gradients = {prefix: gradient_norm(model, prefix) for prefix in (
                'backbone.', 'encoder.', 'decoder.enc_score_head.', 'frontend.delta_projection.',
                'first_sampling_head.', 'boundary_content.', 'refiner.heads.0.projection.')}
            if not all(math.isfinite(value) and value > 0 for value in gradients.values()):
                raise RuntimeError(f'Missing/nonfinite required gradients: {gradients}')
            if any(parameter.grad is not None for parameter in model.parameters() if not parameter.requires_grad):
                raise RuntimeError('A frozen parameter acquired a gradient')
            rows[arm].update(gradient_norms=gradients, execution=cache_report,
                            sampler_gradient_rule_verified=True)
        after = capture_torch_rng()
        if arm == 'control':
            rng_after = after
        elif not same_torch_rng(rng_after, after):
            raise RuntimeError('Paired forwards consumed different random trajectories')
        del predictions, losses, objective
    if step == 0:
        first, second = (signatures[arm] for arm in ARMS)
        if not all(torch.equal(first[key], second[key]) for key in ('pred_logits', 'pred_boxes')):
            raise RuntimeError('First paired training predictions must be identical')
        if first['losses'].keys() != second['losses'].keys():
            raise RuntimeError('The loss schema must remain unchanged')
        other = {key: torch.equal(value, second['losses'][key])
                 for key, value in first['losses'].items() if key != 'loss_vfl_enc_0'}
        if not all(other.values()):
            raise RuntimeError(f'Unexpected initial loss changes: {[key for key, same in other.items() if not same]}')
        stats = rows['anchored']['anchor']
        if abs(float(second['losses']['loss_vfl_enc_0']) - stats['mixed_vfl']) > 1e-6:
            raise RuntimeError('Encoder VFL does not equal the configured mixture')
        rows['initial_comparison'] = dict(predictions_exact=True, unchanged_loss_count=len(other),
                                         only_changed_loss='loss_vfl_enc_0', anchor_formula_verified=True)
    flag = torch.tensor(int(finite), dtype=torch.int32, device=images.device)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
    # Reuse the previously tested synchronized AMP updater under its fixed key names.
    stepped = paired_optimizer_step(
        dict(control=optimizers['control'], shared=optimizers['anchored']),
        dict(control=scalers['control'], shared=scalers['anchored']), bool(flag.item()))
    return rows, stepped


def compare_initial_predictions(models, loader, device):
    images = next(iter(loader))[0].to(device)
    predictions = {}
    for arm, model in models.items():
        model.eval()
        with evaluation_parameters(model), wide_training_context(model, checkpoint_encoding=False):
            with torch.no_grad(), torch.autocast('cuda', enabled=False):
                output = model(images)
                predictions[arm] = {key: output[key].detach().cpu() for key in ('pred_boxes', 'pred_logits')}
    if not all(torch.equal(predictions['control'][key], predictions['anchored'][key])
               for key in ('pred_boxes', 'pred_logits')):
        raise RuntimeError('Initial FP32 paired predictions differ')


def save_pair_evaluation(cfg, models, criteria, loader, device, output, step, metadata):
    results = {arm: evaluate_model(cfg, models[arm], criteria[arm], loader, device, DATA_EPOCH)
               for arm in ARMS}
    if dist_utils.is_main_process():
        comparison = dict(step=step, cases=results,
            anchored_minus_control_points=[100*(a-b) for a,b in zip(
                results['anchored']['metrics12'], results['control']['metrics12'])],
            delta_initial_points={arm:[100*(a-b) for a,b in zip(
                results[arm]['metrics12'], metadata['expected_metrics'])] for arm in ARMS})
        write_json(output/f'comparison_step_{step:03d}.json', comparison)
        for arm in ARMS:
            torch.save(dict(model=models[arm].state_dict(), arm=arm, attempted_steps=step,
                anchor_weight=WEIGHTS[arm], metrics=results[arm], initialization=metadata,
                evaluation_component='model', new_ema=False), output/f'{arm}_step_{step:03d}.pth')
        print(json.dumps(dict(step=step, AP={arm:100*results[arm]['metrics12'][0] for arm in ARMS},
            APs={arm:100*results[arm]['metrics12'][3] for arm in ARMS})), flush=True)
    torch.distributed.barrier()


def run(args):
    seed = getattr(args, 'seed', 0)
    dist_utils.setup_distributed(seed=seed)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected a single full eight-GPU node')
    rank = dist_utils.get_rank()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    output = args.output.resolve()
    if rank == 0:
        if args.phase == 'preflight':
            output.mkdir(parents=True, exist_ok=False)
        else:
            report = json.loads((output/'preflight.json').read_text())
            if (not report['passed'] or len(report['ranks']) != 8
                    or report['initialization']['checkpoint'] != str(args.checkpoint.resolve())
                    or (output/'training_started.json').exists()):
                raise ValueError('Fresh training requires a passed preflight and an unused output')
    torch.distributed.barrier()
    cfg, models, criteria, frozen, optimizers, metadata = build_pair(args, device)
    val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    val_loader.generator = torch.Generator().manual_seed(100000+seed+rank)
    if args.phase == 'preflight':
        compare_initial_predictions(models, val_loader, device)
        initial = evaluate_model(cfg, models['control'], criteria['control'], val_loader, device, DATA_EPOCH)
        deviation = max(abs(a-b) for a,b in zip(initial['metrics12'], metadata['expected_metrics']))
        if deviation > 1e-8:
            raise RuntimeError(f'Initial metrics failed reproduction: {deviation}')
        if rank == 0:
            write_json(output/'initial_evaluation.json', dict(initial, max_abs_deviation=deviation,
                pair_initial_predictions_exact=True))
    parallel = {arm: torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index],
                broadcast_buffers=False, find_unused_parameters=True) for arm, model in models.items()}
    scalers = {arm:torch.cuda.amp.GradScaler(init_scale=256., growth_interval=10000) for arm in ARMS}
    if metadata.get('resume_scaler_state'):
        for scaler in scalers.values():
            scaler.load_state_dict(metadata['resume_scaler_state'])
    train_loader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
    train_loader.generator = torch.Generator().manual_seed(seed+rank)
    train_loader.sampler.seed = seed
    train_loader.set_epoch(DATA_EPOCH)
    train_loader.sampler.set_epoch(DATA_EPOCH)
    if len(train_loader) != 404 or train_loader.batch_size != 2:
        raise ValueError('Expected the original 6471-image, global batch16 training loader')
    dist_utils.setup_seed(seed+rank)
    attempts = 2 if args.phase == 'preflight' else STEPS
    traces, records, successful = [], [], 0
    start = time.monotonic()
    if rank == 0 and args.phase == 'train':
        write_json(output/'training_started.json', metadata)
    with ExitStack() as stack:
        anchors = {arm:stack.enter_context(CNativeScoreAnchor(models[arm], criteria[arm], WEIGHTS[arm]))
                   for arm in ARMS}
        routes = {arm:stack.enter_context(FinalOnlySamplingGradient(
                    models[arm].first_sampling_head.projection.weight)) for arm in ARMS}
        iterator = iter(train_loader)
        for step in range(attempts):
            images, targets = next(iterator)
            allowed_sizes = metadata.get('allowed_train_resolutions', [[640, 640]])
            if list(images.shape[-2:]) not in allowed_sizes:
                raise RuntimeError('Input size differs from the declared training pipeline')
            traces.append(dict(step=step+1, image_ids=[int(target['image_id']) for target in targets]))
            images = images.to(device)
            targets = [{key:value.to(device) if isinstance(value, torch.Tensor) else value
                        for key,value in target.items()} for target in targets]
            rows, stepped = train_batch(models, parallel, criteria, optimizers, scalers,
                routes, anchors, images, targets, step, inspect=args.phase == 'preflight')
            successful += int(stepped)
            if args.phase == 'preflight' and not stepped:
                raise RuntimeError('Disposable preflight skipped an optimizer update')
            row = dict(step=step+1, successful_updates=successful, skipped_updates=step+1-successful,
                       arms=rows, paired_random_trajectory_exact=True,
                       elapsed_seconds=time.monotonic()-start)
            if args.phase == 'preflight':
                records.append(row)
            if rank == 0:
                with (output/f'{args.phase}_metrics.jsonl').open('a') as file:
                    file.write(json.dumps(row, allow_nan=False)+'\n')
                if step == 0 or (step+1)%20 == 0:
                    print(json.dumps(dict(step=step+1, successful_updates=successful,
                        loss={arm:rows[arm]['loss'] for arm in ARMS},
                        anchor={arm:rows[arm]['anchor'] for arm in ARMS},
                        elapsed_seconds=row['elapsed_seconds'])), flush=True)
            del images, targets
            if args.phase == 'train' and step+1 in metadata.get('evaluation_steps', (100, 200)):
                save_pair_evaluation(cfg, models, criteria, val_loader, device, output, step+1, metadata)
        for arm in ARMS:
            check_frozen_state(models[arm], frozen[arm])
            if routes[arm].replacements != attempts or anchors[arm].report()['encoder_calls'] != attempts:
                raise RuntimeError('A required sampling-gradient or encoder-anchor call was missed')
        local = dict(rank=rank, successful_updates=successful, skipped_updates=attempts-successful,
            frozen_and_bn_unchanged=metadata.get('batch_norm_statistics_frozen', True),
            frozen_parameters_unchanged=True, paired_random_trajectory_exact=True,
            anchor_calls={arm:anchors[arm].report()['encoder_calls'] for arm in ARMS},
            records=records, input_trace=traces)
    gathered = dist_utils.all_gather(local)
    if rank == 0:
        write_json(output/f'{args.phase}.json', dict(passed=True, phase=args.phase,
            initialization=metadata, ranks=gathered, successful_updates=successful,
            skipped_updates=attempts-successful, attempted_updates=attempts,
            transient_updates_discarded=args.phase == 'preflight',
            elapsed_seconds=time.monotonic()-start))
        print(json.dumps(dict(phase=args.phase, passed=True, successful_updates=successful)), flush=True)
    dist_utils.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=('preflight', 'train'), required=True)
    parser.add_argument('--seed', type=int, default=0)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
