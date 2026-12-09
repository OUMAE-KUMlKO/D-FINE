#!/usr/bin/env python3
"""Train only zero-start first-layer tangent-detail sampling residuals on the fixed sampling epoch84 EMA."""
import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.misc import dist_utils
from src.solver.det_engine import evaluate
from tools.evaluate_query_content_ablation import METRIC_TOLERANCE, metric_vector
from tools.train_boundary_query import criterion_inputs, guard_raw_losses, require_finite, write_json
from tools.train_query_content import set_training_mode

HEAD_WEIGHT = 'first_sampling_head.tangent_projection.weight'
SOURCE_CHECKPOINT = Path('/home/zzy/projects/occ_study/D-FINE_mine/D-FINE/output/'
                         'g5_sampling_v256_continue40_20261127_r1/sampling/results/best.pth')


def freeze_existing(model):
    trainable = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name == HEAD_WEIGHT)
        if parameter.requires_grad:
            trainable.append(name)
    if trainable != [HEAD_WEIGHT]:
        raise ValueError('Expected exactly the new tangent-detail sampling projection to train')


def load_initial_state(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if (not isinstance(checkpoint, dict)
            or checkpoint.get('epoch', checkpoint.get('last_epoch')) != 83
            or not isinstance(checkpoint.get('ema'), dict)
            or not isinstance(checkpoint['ema'].get('module'), dict)):
        raise ValueError('Expected the complete epoch83 / completed84 sampling EMA')
    expected = model.state_dict()
    source = checkpoint['ema']['module']
    new_keys = {HEAD_WEIGHT} if HEAD_WEIGHT in expected else set()
    if new_keys != {HEAD_WEIGHT} or set(source) != set(expected)-new_keys:
        raise ValueError('Only first_sampling_head.tangent_projection.weight may be absent from the source')
    if expected[HEAD_WEIGHT].shape != (48, 1152) or bool(expected[HEAD_WEIGHT].count_nonzero()):
        raise ValueError('Expected a zero-initialized 55296-parameter tangent-detail sampling head')
    if any(not isinstance(source[key], torch.Tensor) or source[key].shape != expected[key].shape
           or source[key].dtype != expected[key].dtype
           for key in source):
        raise ValueError('Frozen detector tensor shape or dtype differs from the source EMA')
    metrics = checkpoint.get('metrics', {})
    metric_vector(metrics)
    loaded = model.load_state_dict(source, strict=False)
    if set(loaded.missing_keys) != new_keys or loaded.unexpected_keys:
        raise ValueError(f'Unexpected initialization load result: {loaded}')
    freeze_existing(model)
    return dict(checkpoint=str(Path(checkpoint_path).resolve()), checkpoint_component='ema.module',
                source_epoch=83, source_completed_epochs=84, expected_metrics=metrics,
                initialized_new_keys=[HEAD_WEIGHT], original_tensors=len(source),
                strict_existing_tensors=True, trainable_parameters=55296,
                optimizer_restored=False, scaler_restored=False, new_head_optimization_steps=0)


def build_model(config, checkpoint):
    from src.core import YAMLConfig

    if Path(checkpoint).resolve() != SOURCE_CHECKPOINT.resolve():
        raise ValueError('Expected the unique sampling epoch83 EMA source checkpoint')
    cfg = YAMLConfig(str(config))
    data = cfg.yaml_cfg
    options = data['DFINEBoundaryScore']
    decoder = data['DFINETransformer']
    if (data['model'] != 'DFINEBoundaryScore' or options.get('second_sampling', False)
            or options.get('first_sampling_query_conditioned', False)
            or options.get('first_weighting', False)
            or not options.get('first_sampling_tangent_detail')
            or not options.get('first_sampling') or options.get('first_sampling_max_pixels', 2.) != 2.
            or not options.get('use_boundary_score') or options.get('query_pool_size') != 1200
            or options.get('use_query_content', False) or options.get('content_attention', False)
            or options.get('query_conditioned', False) or options.get('selection_penalty', 0) != 0
            or decoder['num_queries'] != 300 or decoder['num_layers'] != 6
            or decoder['num_points'] != [3, 6, 3]
            or data['DFINECriterion']['weight_dict']['loss_ddf'] != 0):
        raise ValueError('Expected unchanged sampling/C/G5 plus only first-layer tangent-detail sampling')
    data['HGNetv2']['pretrained'] = False
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = cfg.model
    provenance = load_initial_state(model, checkpoint)
    if (not model.first_sampling_enabled or model.second_sampling_enabled
            or model.first_weight_enabled
            or model.first_sampling_head.tangent_projection is None
            or not model.first_sampling_head.tangent_enabled
            or model.first_sampling_head.query_projection is not None
            or model.frontend.content_head is not None):
        raise ValueError('Expected first-layer tangent-detail sampling only, with no content head')
    return cfg, model, provenance


def set_head_training_mode(model):
    """Keep original aux/DN outputs, but never update fixed BN statistics."""
    set_training_mode(model, True)


def snapshot_base(model):
    return {key: value.detach().cpu().clone()
            for key, value in dist_utils.de_parallel(model).state_dict().items()
            if key != HEAD_WEIGHT}


def assert_base_unchanged(model, reference):
    state = dist_utils.de_parallel(model).state_dict()
    if set(reference) != {key for key in state if key != HEAD_WEIGHT}:
        raise RuntimeError('Frozen detector state keys changed')
    for key, value in reference.items():
        if not torch.equal(state[key].detach().cpu(), value):
            raise RuntimeError(f'Frozen detector state changed: {key}')
    return True


class TangentHeadEMA:
    """Average only the new head; all old tensors stay bitwise identical."""
    def __init__(self, model, decay=.99):
        self.module = deepcopy(dist_utils.de_parallel(model)).eval().requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        source = dist_utils.de_parallel(model).state_dict()[HEAD_WEIGHT]
        self.module.state_dict()[HEAD_WEIGHT].mul_(self.decay).add_(source, alpha=1-self.decay)
        self.updates += 1

    def state_dict(self):
        return dict(module=self.module.state_dict(), updates=self.updates, decay=self.decay,
                    averaged_keys=[HEAD_WEIGHT])


def step_optimizer(scaler, optimizer, ema, model):
    """AMP can skip; observe the real call instead of inferring it from the scale."""
    calls = []
    handle = optimizer.register_step_post_hook(lambda *args: calls.append(True))
    try:
        scaler.step(optimizer)
        scaler.update()
    finally:
        handle.remove()
    if len(calls) > 1:
        raise RuntimeError('Expected at most one optimizer update per training attempt')
    if calls:
        ema.update(model)
    return bool(calls)


def evaluate_model(model, criterion, postprocessor, loader, evaluator, device, epoch, enabled=True):
    parameters = list(model.parameters())
    flags = [parameter.requires_grad for parameter in parameters]
    raw_model = dist_utils.de_parallel(model)
    old_enabled = raw_model.first_sampling_head.tangent_enabled
    try:
        model.requires_grad_(False)
        raw_model.first_sampling_head.tangent_enabled = enabled
        metrics, _ = evaluate(model, criterion, postprocessor, loader, evaluator, device,
                              epoch=epoch, use_wandb=False)
        metric_vector(metrics)
        return metrics
    finally:
        raw_model.first_sampling_head.tangent_enabled = old_enabled
        for parameter, flag in zip(parameters, flags):
            parameter.requires_grad_(flag)


def reference_deviations(actual, expected):
    values = [abs(a-b) for a,b in zip(metric_vector(actual), metric_vector(expected))]
    if not all(dist_utils.all_gather(max(values) <= METRIC_TOLERANCE)):
        raise RuntimeError('Tangent OFF or zero-weight initialization did not reproduce all twelve metrics within tolerance')
    return values


def checkpoint_state(model, ema, optimizer, scaler, epoch, raw_metrics, ema_metrics,
                     provenance, updates, skips):
    return dict(checkpoint_role='tangent_sampling_frozen_base_head_training',
        model=dist_utils.de_parallel(model).state_dict(), ema=ema.state_dict(),
        optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
        metrics=ema_metrics, raw_metrics=raw_metrics, epoch=epoch, completed_epochs=epoch+1,
        source_epoch=83, source_completed_epochs=84, nominal_completed_epochs=85+epoch,
        source_checkpoint=provenance['checkpoint'], optimizer_updates=updates,
        skipped_updates=skips, trainable_keys=[HEAD_WEIGHT],
        learning_rate=optimizer.param_groups[0]['lr'],
        lr_schedule=dict(kind='cosine_by_epoch', start=1e-4, end=1e-5, epochs=40,
                         completed_epochs=epoch+1))


def validate_training_protocol(cfg):
    data = cfg.yaml_cfg
    if (cfg.epochs != 40 or data['train_dataloader']['total_batch_size'] != 16
            or data['val_dataloader']['total_batch_size'] != 32
            or data['train_dataloader']['collate_fn']['stop_epoch'] != 72
            or data['train_dataloader']['dataset']['transforms']['policy']['epoch'] != 72):
        raise ValueError('Expected forty epochs, train/val batches16/32 and unchanged stage2 augmentation')


def epoch_learning_rate(epoch):
    """Fixed epoch cosine: first/last trained epochs use exactly 1e-4/1e-5."""
    if not 0 <= epoch < 40:
        raise ValueError('Tangent training epoch must be in [0, 39]')
    return 1e-5 + .5*(1e-4-1e-5)*(1+math.cos(math.pi*epoch/39))


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--reference-ablation', required=True)
    parser.add_argument('--output-dir', required=True)
    args = parser.parse_args()
    dist_utils.setup_distributed(seed=0)
    output = Path(args.output_dir)
    failed = False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Tangent-detail sampling head training requires exactly eight GPU processes')
        rank = dist_utils.get_rank()
        device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', rank)))
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=False)
            write_json(output/'status.json', dict(status='initializing', completed_epochs=0))
        torch.distributed.barrier()
        cfg, raw_model, provenance = build_model(args.config, args.checkpoint)
        data = cfg.yaml_cfg
        validate_training_protocol(cfg)
        reference = json.loads(Path(args.reference_ablation).read_text())
        if (not reference.get('passed') or not reference.get('enabled_matches_checkpoint')
                or reference.get('checkpoint_load', {}).get('epoch') != 83
                or reference['checkpoint_load'].get('component') != 'ema.module'
                or Path(reference['checkpoint']).resolve() != Path(args.checkpoint).resolve()):
            raise ValueError('Expected the verified sampling84 EMA ON/OFF report for this checkpoint')
        reference_deviations(reference['enabled_metrics'], provenance['expected_metrics'])
        frozen_reference = snapshot_base(raw_model)
        if cfg.sync_bn:
            raw_model = nn.SyncBatchNorm.convert_sync_batchnorm(raw_model)
        raw_model.to(device)
        criterion = cfg.criterion.to(device)
        guard_raw_losses(getattr(criterion, 'base_criterion', criterion))
        postprocessor = cfg.postprocessor.to(device)
        train_loader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
        val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
        if len(train_loader) != 404 or len(train_loader.dataset) != 6471 or len(val_loader.dataset) != 548:
            raise ValueError('Expected 404 training attempts and the original 6471/548 image split')
        for loader, offset in ((train_loader, 0), (val_loader, 100000)):
            loader.generator = torch.Generator().manual_seed(offset+rank)
            if isinstance(loader.sampler, torch.utils.data.DistributedSampler):
                loader.sampler.seed = offset
        weight = dict(raw_model.named_parameters())[HEAD_WEIGHT]
        optimizer = torch.optim.AdamW([weight], lr=1e-4, weight_decay=1.25e-4, betas=(.9,.999))
        scaler = torch.cuda.amp.GradScaler(init_scale=256., growth_interval=10000)
        ema = TangentHeadEMA(raw_model, decay=.99)
        model = dist_utils.warp_model(raw_model, find_unused_parameters=False)
        evaluator = cfg.evaluator
        provenance.update(source=str(ROOT), reference_ablation=str(Path(args.reference_ablation).resolve()),
            epochs=40, absolute_data_epochs=list(range(84,124)), seed=0, world_size=8,
            total_batch_size=16, validation_total_batch_size=32,
            learning_rate=1e-4, final_learning_rate=1e-5,
            lr_schedule='cosine_by_fixed_epoch_0_to_39', weight_decay=1.25e-4, clip_max_norm=.1,
            amp_init_scale=256., amp_growth_interval=10000, ema_decay=.99,
            ema_averaged_keys=[HEAD_WEIGHT], ema_updates_only_on_optimizer_step=True,
            primary_component='model', auxiliary_component='ema.module',
            old_parameters_frozen=True, bn_policy='eval', original_losses_unchanged=True,
            augmentation_restarted=False, optimizer_resume=False,
            first_sampling_always_enabled=True, source_enabled_is_tangent_off=True,
            tangent_off_preserves_first_sampling=True,
            tangent_detail_scope='decoder_layer0_stride8_three_existing_points',
            tangent_projection_bias=False, tangent_norm_affine=False,
            first_sampling_max_pixels=2., attention_weights_unchanged=True)
        if dist_utils.is_main_process():
            (output/'effective_config.yml').write_text(yaml.safe_dump(data, sort_keys=False))
            write_json(output/'provenance.json', provenance)

        def validate(module, epoch, enabled=True):
            return evaluate_model(module, criterion, postprocessor, val_loader, evaluator,
                                  device, epoch, enabled=enabled)

        initial_on = validate(raw_model, 83)
        initial_off = validate(raw_model, 83, enabled=False)
        initial_checks = dict(on=reference_deviations(initial_on, provenance['expected_metrics']),
                              off=reference_deviations(initial_off, provenance['expected_metrics']))
        assert_base_unchanged(raw_model, frozen_reference)
        assert_base_unchanged(ema.module, frozen_reference)
        if dist_utils.is_main_process():
            write_json(output/'initial_validation.json', dict(passed=True, on=initial_on, off=initial_off,
                metric_deviations=initial_checks, metric_tolerance=METRIC_TOLERANCE,
                max_metric_deviations={key:max(values) for key,values in initial_checks.items()},
                frozen_base_unchanged=True, new_head_zero=True, source_epoch=83))
            write_json(output/'status.json', dict(status='training', completed_epochs=0,
                initial_validation_passed=True, optimizer_updates=0, skipped_updates=0))
        torch.distributed.barrier()
        dist_utils.setup_seed(0)
        updates = skips = 0
        best_raw = best_ema = float('-inf')
        started = time.monotonic()
        for epoch in range(40):
            learning_rate = epoch_learning_rate(epoch)
            for group in optimizer.param_groups:
                group['lr'] = learning_rate
            absolute_epoch = 84+epoch
            train_loader.set_epoch(absolute_epoch)
            train_loader.sampler.set_epoch(absolute_epoch)
            set_head_training_mode(model)
            criterion.train()
            loss_sums = {}
            actual = skipped = 0
            gradient_norms = []
            nonfinite_gradient_attempts = 0
            before = weight.detach().clone()
            for step, (samples, targets) in enumerate(train_loader):
                samples = samples.to(device)
                targets = [{key:value.to(device) if isinstance(value, torch.Tensor) else value
                            for key,value in target.items()} for target in targets]
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast():
                    predictions = model(samples, targets=targets)
                with torch.cuda.amp.autocast(enabled=False):
                    losses = criterion(criterion_inputs(predictions), targets, epoch=absolute_epoch,
                        step=step, global_step=epoch*404+step, epoch_step=404)
                    require_finite(losses, 'criterion_loss')
                    loss = sum(losses.values())
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                norm = float(torch.nn.utils.clip_grad_norm_([weight], .1))
                if math.isfinite(norm):
                    gradient_norms.append(norm)
                else:
                    nonfinite_gradient_attempts += 1
                stepped = step_optimizer(scaler, optimizer, ema, model)
                actual += int(stepped)
                skipped += int(not stepped)
                updates += int(stepped)
                skips += int(not stepped)
                reduced = dist_utils.reduce_dict(losses)
                for name,value in reduced.items():
                    loss_sums[name] = loss_sums.get(name,0.)+float(value.detach())
                if dist_utils.is_main_process() and (step == 0 or (step+1)%100 == 0):
                    print(json.dumps(dict(epoch=epoch+1, data_epoch=absolute_epoch, step=step+1,
                        attempts_per_epoch=404, loss=float(loss.detach()), optimizer_updates=updates,
                        skipped_updates=skips, grad_norm=norm if math.isfinite(norm) else None,
                        amp_scale=scaler.get_scale())), flush=True)
            counts = dist_utils.all_gather((actual, skipped, ema.updates))
            if any(item != (actual, skipped, updates) for item in counts) or actual+skipped != 404:
                raise RuntimeError('Head optimizer/EMA update accounting differs between ranks')
            assert_base_unchanged(raw_model, frozen_reference)
            assert_base_unchanged(ema.module, frozen_reference)
            change = float((weight.detach()-before).abs().max())
            if actual == 0 or change == 0 or not math.isfinite(change):
                raise RuntimeError('Tangent-detail sampling head did not receive finite parameter updates')
            raw_metrics = validate(raw_model, absolute_epoch)
            off_metrics = validate(raw_model, absolute_epoch, enabled=False)
            off_deviations = reference_deviations(off_metrics, provenance['expected_metrics'])
            ema_metrics = validate(ema.module, absolute_epoch)
            assert_base_unchanged(raw_model, frozen_reference)
            assert_base_unchanged(ema.module, frozen_reference)
            raw_ap, ema_ap = metric_vector(raw_metrics)[0], metric_vector(ema_metrics)[0]
            improved_raw, improved_ema = raw_ap>best_raw, ema_ap>best_ema
            best_raw, best_ema = max(best_raw,raw_ap), max(best_ema,ema_ap)
            record = dict(epoch=epoch, completed_epochs=epoch+1, data_epoch=absolute_epoch,
                source_epoch=83, nominal_completed_epochs=85+epoch,
                raw_metrics=raw_metrics, metrics=ema_metrics, off_metrics=off_metrics,
                raw_on_minus_off_pp=[100*(a-b) for a,b in zip(metric_vector(raw_metrics),metric_vector(off_metrics))],
                ema_on_minus_off_pp=[100*(a-b) for a,b in zip(metric_vector(ema_metrics),metric_vector(off_metrics))],
                raw_off_matches_source=True, raw_off_metric_deviations=off_deviations,
                raw_off_max_deviation=max(off_deviations), metric_tolerance=METRIC_TOLERANCE,
                ema_off_policy='Not rerun: raw and EMA all old tensors are exact; tangent residual disabled gives identical sampling model',
                frozen_base_unchanged=True, bn_buffers_unchanged=True,
                best_raw_ap=best_raw, best_ema_ap=best_ema, actual_updates=actual,
                skipped_updates=skipped, optimizer_updates=updates, total_skipped_updates=skips,
                ema_updates=ema.updates, learning_rate=learning_rate, head_max_abs_weight_change=change,
                head_weight_norm=float(weight.detach().float().norm()),
                finite_grad_norm_mean=sum(gradient_norms)/len(gradient_norms) if gradient_norms else None,
                nonfinite_gradient_attempts=nonfinite_gradient_attempts,
                train={name:value/404 for name,value in loss_sums.items()},
                elapsed_seconds=time.monotonic()-started)
            if dist_utils.is_main_process():
                state = checkpoint_state(raw_model, ema, optimizer, scaler, epoch,
                                         raw_metrics, ema_metrics, provenance, updates, skips)
                torch.save(state, output/'last.pth')
                if improved_raw:
                    torch.save(state, output/'best_raw.pth')
                if improved_ema:
                    torch.save(state, output/'best_ema.pth')
                with (output/'metrics.jsonl').open('a') as stream:
                    stream.write(json.dumps(record,allow_nan=False)+'\n')
                write_json(output/'status.json', dict(record,status='completed' if epoch==39 else 'training'))
    except BaseException as error:
        failed = True
        if dist_utils.is_main_process() and output.exists():
            p=output/'status.json'
            status=json.loads(p.read_text()) if p.exists() else {}
            status.update(status='failed',error=f'{type(error).__name__}: {error}')
            write_json(p,status)
        raise
    finally:
        if failed and dist_utils.is_dist_available_and_initialized():
            torch.distributed.destroy_process_group()
        elif not failed:
            dist_utils.cleanup()


if __name__ == '__main__':
    main()
