#!/usr/bin/env python3
"""Three-epoch paired decoder/G5 adaptation with disposable two-step preflight."""
import argparse
import copy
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

ARMS = ('control', 'shared')
CACHE_MODES = dict(control='baseline', shared='shared_evidence')
DECODER_PREFIXES = ('decoder.decoder.layers.', 'decoder.decoder.lqe_layers.',
    'decoder.query_pos_head.', 'decoder.pre_bbox_head.', 'decoder.dec_bbox_head.',
    'decoder.dec_score_head.')
EPOCHS, BATCHES_PER_EPOCH, METRIC_TOLERANCE = 3, 404, 1e-6


def initial_metric_deviation(actual, expected):
    if any(len(values) != 12 or not all(map(math.isfinite, values)) for values in (actual, expected)):
        raise RuntimeError('Initial reproduction needs twelve finite metrics')
    deviation = max(abs(a-b) for a, b in zip(actual, expected))
    if deviation > METRIC_TOLERANCE:
        raise RuntimeError(f'Initial reproduction failed: {deviation}')
    return deviation


def capture_torch_rng():
    return dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def restore_torch_rng(state):
    torch.set_rng_state(state['cpu'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state(state['cuda'])


def same_torch_rng(first, second):
    return torch.equal(first['cpu'], second['cpu']) and (
        first['cuda'] is None and second['cuda'] is None
        or first['cuda'] is not None and second['cuda'] is not None
        and torch.equal(first['cuda'], second['cuda']))


def set_training_mode(model):
    model.train()
    for name in ('backbone', 'encoder', 'frontend', 'first_sampling_head', 'boundary_content'):
        module = getattr(model, name, None)
        if module is not None:
            module.eval()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def make_paired_models(model):
    models = dict(control=model, shared=copy.deepcopy(model))
    first, second = (models[arm].state_dict() for arm in ARMS)
    if first.keys() != second.keys() or any(not torch.equal(value, second[key]) for key, value in first.items()):
        raise ValueError('Both arms must have identical initial full state')
    scopes = {}
    for arm, current in models.items():
        current.requires_grad_(False)
        current.checkpoint_strips = False
        for name, parameter in current.named_parameters():
            enabled = name.startswith(DECODER_PREFIXES) or name.startswith('refiner.heads.')
            if arm == 'shared' and name.startswith('refiner.heads.'):
                _, _, layer, component, *_ = name.split('.')
                if int(layer) > 0 and component in ('projection', 'strip_encoder', 'edge_fusion'):
                    enabled = False
            parameter.requires_grad_(enabled)
        set_training_mode(current)
        named = list(current.named_parameters())
        scopes[arm] = dict(cache_mode=CACHE_MODES[arm],
            trainable_names=[name for name, parameter in named if parameter.requires_grad],
            frozen_names=[name for name, parameter in current.named_parameters(remove_duplicate=False)
                          if not parameter.requires_grad],
            trainable_parameters=sum(parameter.numel() for _, parameter in named if parameter.requires_grad),
            decoder_parameters=sum(parameter.numel() for name, parameter in named
                if parameter.requires_grad and name.startswith(DECODER_PREFIXES)),
            g5_parameters=sum(parameter.numel() for name, parameter in named
                if parameter.requires_grad and name.startswith('refiner.heads.')),
            all_batchnorm_statistics_frozen=True, checkpoint_strips=False, checkpoint_encoding=True)
    return models, scopes


def snapshot_frozen_state(model):
    frozen = {name for name, parameter in model.named_parameters(remove_duplicate=False)
              if not parameter.requires_grad}
    frozen.update(name for name, _ in model.named_buffers(remove_duplicate=False))
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items() if name in frozen}


def check_frozen_state(model, snapshot):
    current = model.state_dict()
    changed = [name for name, value in snapshot.items() if not torch.equal(value, current[name].detach().cpu())]
    if changed:
        raise RuntimeError(f'Frozen parameters or buffers changed: {changed[:8]}')


def make_optimizer(model, settings):
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        component = 'decoder' if name.startswith(DECODER_PREFIXES) else 'g5'
        decay = 0. if component == 'decoder' and ('norm' in name or 'bn' in name) else settings['weight_decay']
        groups.setdefault((component, decay), []).append(parameter)
    return torch.optim.AdamW([
        dict(params=parameters, component=component,
             lr=1e-5 if component == 'decoder' else 1e-4, weight_decay=decay)
        for (component, decay), parameters in groups.items()], betas=tuple(settings['betas']))


def paired_optimizer_step(optimizers, scalers, globally_finite):
    """Call only after BOTH backward/unscale operations and the rank-wide check."""
    scales = [scalers[arm].get_scale() for arm in ARMS]
    if scales[0] != scales[1]:
        raise RuntimeError('Paired AMP scales diverged before the update')
    for arm in ARMS:
        scaler = scalers[arm]
        if globally_finite:
            scaler.step(optimizers[arm])
            scaler.update()
        else:
            # Public APIs clear unscale bookkeeping and reset both growth histories.
            scaler.update(new_scale=scales[0] * scaler.get_backoff_factor())
            state = scaler.state_dict()
            state['_growth_tracker'] = 0
            scaler.load_state_dict(state)
    if scalers['control'].state_dict() != scalers['shared'].state_dict():
        raise RuntimeError('Paired AMP histories diverged')
    return bool(globally_finite)


def checkpoint_payload(arm, model, optimizer, scaler, scope, initialization, row):
    return dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
        arm=arm, cache_mode=CACHE_MODES[arm], training_scope=scope, initialization=initialization,
        initialization_component='ema', evaluation_component='model', new_ema=False,
        source_checkpoint=initialization['source_checkpoint'], seed=0,
        load_instructions='Install the original boundary_content bridge, strictly load model, and '
            f'run inside G5CacheDiagnostic(model, {CACHE_MODES[arm]!r}); '
            'for training set checkpoint_strips=False and checkpoint_encoding=True.', **row)


def gradient_evidence(model, norms):
    if any(parameter.grad is not None for parameter in model.parameters() if not parameter.requires_grad):
        raise RuntimeError('Frozen parameters unexpectedly received gradients')
    projection = [parameter.grad for parameter in model.refiner.heads[0].projection.parameters()]
    if not projection or any(value is None or not bool(torch.isfinite(value).all()) for value in projection):
        raise RuntimeError('Missing/nonfinite first G5 evidence-projection gradients')
    magnitude = float(sum(value.float().square().sum() for value in projection).sqrt())
    if magnitude <= 0 or any(not math.isfinite(value) or value <= 0 for value in norms.values()):
        raise RuntimeError('Expected nonzero finite decoder/G5 and first-projection gradients')
    return dict(first_g5_projection_gradient_norm=magnitude, preclip_group_norms=norms,
                frozen_gradients_absent=True)


def train_batch(models, parallel, criteria, optimizers, scalers, images, targets,
                data_epoch, batch, inspect_gradients=False):
    from tools.g5_cache_diagnostic import G5CacheDiagnostic
    rng_before = capture_torch_rng()
    rows, finite = {}, True
    for arm in ARMS:
        if arm == 'shared':
            restore_torch_rng(rng_before)
        optimizer, scaler = optimizers[arm], scalers[arm]
        optimizer.zero_grad(set_to_none=True)
        with G5CacheDiagnostic(models[arm], CACHE_MODES[arm], checkpoint_encoding=True) as diagnostic:
            with torch.autocast(device_type='cuda'):
                predictions = parallel[arm](images, targets=targets)
            stats = models[arm].boundary_content.last_stats
            if not stats.get('dn_exact') or stats.get('dn_queries', 0) <= 0 or not stats.get('enabled'):
                raise RuntimeError('Expected the original enabled content bridge and exact nonempty DN prefix')
            with torch.autocast(device_type='cuda', enabled=False):
                losses = criteria[arm](predictions, targets, epoch=data_epoch, step=batch,
                    global_step=data_epoch*BATCHES_PER_EPOCH+batch, epoch_step=BATCHES_PER_EPOCH)
            if not any('aux' in key for key in losses) or not any('dn' in key for key in losses):
                raise RuntimeError('Original auxiliary and DN supervision must both remain present')
            loss = sum(losses.values())
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('Nonfinite full criterion; neither arm has updated this batch')
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norms = {}
        for component in ('decoder', 'g5'):
            parameters = [parameter for group in optimizer.param_groups if group['component'] == component
                          for parameter in group['params']]
            norms[component] = float(torch.nn.utils.clip_grad_norm_(parameters, .1))
        finite = finite and all(math.isfinite(value) for value in norms.values())
        rows[arm] = dict(loss=float(loss.detach()), dn_queries=stats['dn_queries'], dn_prefix_exact=True)
        if inspect_gradients:
            rows[arm].update(gradient_evidence(models[arm], norms), execution=diagnostic.report(),
                             loss_keys=sorted(losses))
        if arm == 'control':
            rng_after = capture_torch_rng()
        elif not same_torch_rng(rng_after, capture_torch_rng()):
            raise RuntimeError('Control/shared consumed different CPU/CUDA random trajectories')
        del predictions, losses, loss
    flag = torch.tensor(int(finite), dtype=torch.int32, device=images.device)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
    stepped = paired_optimizer_step(optimizers, scalers, bool(flag.item()))
    return rows, stepped


def run(args):
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate
    from tools.g5_cache_diagnostic import G5CacheDiagnostic
    from tools.query_boundary_content_live import install_boundary_content
    from tools.train_boundary_query import guard_raw_losses, write_json
    from tools.train_query_full80 import criterion_fp32_inputs, validate_protocol

    dist_utils.setup_distributed(seed=0)
    output, failed = Path(args.output_dir), False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Expected one complete eight-GPU node')
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=True)
            if args.phase == 'train':
                preflight = json.loads((output/'preflight.json').read_text())
                if not preflight['passed'] or preflight['initialization']['source_checkpoint'] != str(Path(args.checkpoint).resolve()):
                    raise ValueError('Train requires the successful disposable preflight on this source checkpoint')
                if (output/'provenance.json').exists():
                    raise ValueError('Refusing to overwrite an existing paired training run')
                for arm in ARMS:
                    (output/arm).mkdir(exist_ok=False)
        torch.distributed.barrier()
        cfg = YAMLConfig(args.config)
        validate_protocol(cfg, 'sampling')
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            raw = cfg.model
            install_boundary_content(raw)
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        weights = checkpoint.get('ema', {}).get('module')
        source_metrics = checkpoint.get('metrics', {}).get('coco_eval_bbox')
        if (checkpoint.get('epoch') != 87 or checkpoint.get('completed_epochs') != 88
                or not isinstance(weights, dict) or len(weights) != 1284
                or sum(name.startswith('boundary_content.head.') for name in weights) != 12
                or any(name.startswith('boundary_content_second.') for name in weights)
                or not isinstance(source_metrics, list) or len(source_metrics) != 12
                or not all(map(math.isfinite, source_metrics))):
            raise ValueError('Expected the single-content epoch88 best EMA and twelve finite metrics')
        initialization = dict(initialization_component='ema', source_epoch=87,
            source_completed_epochs=88, state_tensors=len(weights), reference_metrics=source_metrics,
            source_optimizer_loaded=False, full_state_resume=False)
        raw.load_state_dict(weights, strict=True)
        if any(not torch.equal(value, weights[name]) for name, value in raw.state_dict().items()):
            raise ValueError('Source EMA tensors were not loaded exactly')
        if sum(parameter.numel() for parameter in raw.boundary_content.head.parameters()) != 75936:
            raise ValueError('Expected the retained 75936-parameter content head')
        initialization.update(source_checkpoint=str(Path(args.checkpoint).resolve()), strict_load=True)
        del checkpoint, weights
        models, scopes = make_paired_models(raw)
        frozen = {arm: snapshot_frozen_state(model) for arm, model in models.items()}
        device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
        for model in models.values():
            model.float().to(device)
        criteria = dict(control=cfg.criterion, shared=copy.deepcopy(cfg.criterion))
        for criterion in criteria.values():
            criterion.to(device)
            criterion.register_forward_pre_hook(criterion_fp32_inputs, with_kwargs=True)
            guard_raw_losses(getattr(criterion, 'base_criterion', criterion))
        reference = json.loads(Path(args.reference_accuracy).read_text())
        expected = {arm: reference['modes'][CACHE_MODES[arm]]['metrics'] for arm in ARMS}
        if (not reference.get('passed') or any(len(values) != 12 or not all(map(math.isfinite, values))
                                              for values in expected.values())):
            raise ValueError('Expected all twelve previously validated metrics for both cache modes')
        if max(abs(a-b) for a, b in zip(expected['control'], initialization['reference_metrics'])) > METRIC_TOLERANCE:
            raise ValueError('Control reference differs from source checkpoint metrics')
        postprocessor = cfg.postprocessor.to(device).eval()
        val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
        if len(val_loader.dataset) != 548:
            raise ValueError('Expected all548 validation images')

        def evaluate_arm(arm, data_epoch):
            with torch.no_grad(), G5CacheDiagnostic(models[arm], CACHE_MODES[arm]), torch.autocast('cuda', enabled=False):
                result, _ = evaluate(models[arm], criteria[arm], postprocessor, val_loader,
                    cfg.evaluator, device, epoch=data_epoch, use_wandb=False)
            values = [float(value) for value in result['coco_eval_bbox']]
            if len(values) != 12 or not all(map(math.isfinite, values)):
                raise RuntimeError('Expected all twelve finite raw validation metrics')
            return values

        initial = {}
        if args.phase == 'train':
            for arm in ARMS:
                values = evaluate_arm(arm, 87)
                deviation = max(abs(a-b) for a, b in zip(values, expected[arm]))
                initial[arm] = dict(metrics=values, expected_metrics=expected[arm], max_metric_deviation=deviation)
                if dist_utils.is_main_process():
                    write_json(output/f'initial_{arm}.json', initial[arm])
                initial_metric_deviation(values, expected[arm])
            if dist_utils.is_main_process():
                write_json(output/'initial_validation.json', dict(passed=True, arms=initial,
                    precision='FP32_no_autocast', images=548, metric_tolerance=METRIC_TOLERANCE))
        optimizers, scalers, parallel = {}, {}, {}
        successful, skipped = {arm: 0 for arm in ARMS}, {arm: 0 for arm in ARMS}
        for arm, model in models.items():
            set_training_mode(model)
            parallel[arm] = dist_utils.warp_model(model, sync_bn=False, find_unused_parameters=True)
            optimizers[arm] = make_optimizer(model, cfg.yaml_cfg['optimizer'])
            scalers[arm] = copy.deepcopy(cfg.scaler)
            if optimizers[arm].state or scalers[arm].get_scale() != 256.:
                raise ValueError('Expected fresh AdamW and independent scale256 AMP state')
            def count_update(_optimizer, _args, _kwargs, name=arm):
                successful[name] += 1
            optimizers[arm].register_step_post_hook(count_update)
        loader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
        if (len(loader.dataset) != 6471 or len(loader) != BATCHES_PER_EPOCH
                or loader.collate_fn.stop_epoch != 72 or loader.collate_fn.base_size != 640):
            raise ValueError('Expected6471 images,404 batches and original late-stage640 augmentation')
        loader.generator = torch.Generator().manual_seed(dist_utils.get_rank())
        dist_utils.setup_seed(0)
        protocol = dict(initialization=initialization, source=str(ROOT), config=str(Path(args.config).resolve()),
            reference_accuracy=str(Path(args.reference_accuracy).resolve()), initialization_component='ema',
            evaluation_component='model', epochs=EPOCHS, data_epochs=[88, 89, 90], seed=0,
            world_size=8, total_batch_size=16, train_images=6471, val_images=548, resolution=640,
            attempted_updates_per_epoch=BATCHES_PER_EPOCH, attempted_updates_per_arm=EPOCHS*BATCHES_PER_EPOCH,
            cache_modes=CACHE_MODES, initial_states_identical=True, training_scopes=scopes,
            frozen_state_tensors={arm: len(snapshot) for arm, snapshot in frozen.items()},
            optimizer=dict(type='AdamW', decoder_lr=1e-5, g5_lr=1e-4,
                betas=cfg.yaml_cfg['optimizer']['betas'], weight_decay=cfg.yaml_cfg['optimizer']['weight_decay'],
                decoder_norm_bn_weight_decay=0., clip_decoder=.1, clip_g5=.1, fresh_state=True),
            scaler_initial_scale=256., scheduler=None, new_ema=False, ddf_weight=0.,
            loss='Original complete weighted criterion with auxiliary and DN supervision',
            same_batch_single_loader=True, rng='Restore CPU/current-CUDA state before shared; verify identical ending states',
            update_policy='Both backward/unscale/clip operations and global finite check precede either optimizer step',
            preflight_updates_discarded=True, unchanged_native_detach=True,
            scope='Three-epoch decoder/G5 adaptation; no claim about full-training potential')
        if dist_utils.is_main_process() and args.phase == 'train':
            write_json(output/'provenance.json', protocol)
        history, preflight_rows = [], []
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(1 if args.phase == 'preflight' else EPOCHS):
            data_epoch = 88+epoch
            loader.set_epoch(data_epoch)
            loader.sampler.set_epoch(data_epoch)
            for arm in ARMS:
                set_training_mode(models[arm])
                criteria[arm].train()
            totals = {arm: 0. for arm in ARMS}
            before_epoch, skips_before = dict(successful), dict(skipped)
            for batch, (images, targets) in enumerate(loader):
                images = images.to(device)
                if images.shape[0] != 2 or tuple(images.shape[-2:]) != (640, 640):
                    raise ValueError('Expected two weak-augmentation640 images per rank')
                targets = [{name: value.to(device) if isinstance(value, torch.Tensor) else value
                            for name, value in target.items()} for target in targets]
                before = dict(successful)
                rows, stepped = train_batch(models, parallel, criteria, optimizers, scalers,
                    images, targets, data_epoch, batch, inspect_gradients=args.phase == 'preflight')
                if any(successful[arm] != before[arm]+int(stepped) for arm in ARMS):
                    raise RuntimeError('AMP actual optimizer updates violated the shared decision')
                for arm in ARMS:
                    totals[arm] += rows[arm]['loss']
                    skipped[arm] += int(not stepped)
                if args.phase == 'preflight':
                    if not stepped:
                        raise RuntimeError('Preflight requires two successful disposable updates')
                    preflight_rows.append(dict(batch=batch, arms=rows))
                    if batch == 1:
                        break
                if dist_utils.is_main_process() and ((batch+1) % 50 == 0 or batch+1 == len(loader)):
                    status = dict(status='training', completed_epochs=epoch, epoch=epoch+1, batch=batch+1,
                        batches=len(loader), optimizer_updates=successful, skipped_updates=skipped,
                        rank0_mean_loss={arm: totals[arm]/(batch+1) for arm in ARMS},
                        elapsed_seconds=time.monotonic()-started)
                    write_json(output/'status.json', status)
                    print(json.dumps(status), flush=True)
            for arm in ARMS:
                check_frozen_state(models[arm], frozen[arm])
            if args.phase == 'preflight':
                if any(count != 2 for count in successful.values()):
                    raise RuntimeError('Expected exactly two successful preflight updates per arm')
                reports = dist_utils.all_gather(dict(rank=dist_utils.get_rank(), updates=successful,
                    skipped=skipped, batches=preflight_rows, frozen_state_exact=True,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device)))
                if dist_utils.is_main_process():
                    write_json(output/'preflight.json', dict(passed=True, initialization=initialization,
                        updates_discarded=True, ranks=reports, protocol=protocol))
                break
            epoch_rows = {}
            for arm in ARMS:
                total = torch.tensor(totals[arm], device=device, dtype=torch.float64)
                torch.distributed.all_reduce(total)
                values = evaluate_arm(arm, data_epoch)
                row = dict(epoch=epoch, completed_epochs=epoch+1, data_epoch=data_epoch, metrics=values,
                    loss_mean=float(total)/(len(loader)*dist_utils.get_world_size()),
                    optimizer_updates=successful[arm]-before_epoch[arm], skipped_updates=skipped[arm]-skips_before[arm],
                    total_optimizer_updates=successful[arm], total_skipped_updates=skipped[arm],
                    attempted_updates=BATCHES_PER_EPOCH, frozen_state_exact=True, dn_prefix_exact=True,
                    minus_own_initial_metric_points=[100*(a-b) for a, b in zip(values, expected[arm])],
                    minus_original_baseline_metric_points=[100*(a-b) for a, b in zip(values, expected['control'])],
                    elapsed_seconds=time.monotonic()-started)
                if row['optimizer_updates']+row['skipped_updates'] != BATCHES_PER_EPOCH:
                    raise RuntimeError('Unexpected paired epoch update budget')
                epoch_rows[arm] = row
                history.append(dict(arm=arm, cache_mode=CACHE_MODES[arm], **row))
                if dist_utils.is_main_process():
                    payload = checkpoint_payload(arm, models[arm], optimizers[arm], scalers[arm], scopes[arm], initialization, row)
                    if len(payload['model']) != 1284:
                        raise RuntimeError('Expected the complete1284-tensor model checkpoint')
                    torch.save(payload, output/arm/f'epoch_{epoch+1:02d}.pth')
                    with (output/'metrics.jsonl').open('a') as stream:
                        stream.write(json.dumps(history[-1], allow_nan=False)+'\n')
            if dist_utils.is_main_process():
                write_json(output/'status.json', dict(status='evaluated', completed_epochs=epoch+1,
                    epochs=EPOCHS, final=epoch_rows, fairness_preserved=True))
        if args.phase == 'train' and dist_utils.is_main_process():
            write_json(output/'summary.json', dict(passed=True, completed_epochs=EPOCHS, epochs=EPOCHS,
                fairness_preserved=True, frozen_state_exact=True, cpu_cuda_rng_trajectories_identical=True,
                cache_modes=CACHE_MODES, evaluation_component='model', initial=initial, final=epoch_rows,
                epoch_records=history, initial_shared_minus_control_metric_points=[100*(a-b)
                    for a, b in zip(expected['shared'], expected['control'])],
                final_shared_minus_control_metric_points=[100*(a-b)
                    for a, b in zip(epoch_rows['shared']['metrics'], epoch_rows['control']['metrics'])],
                elapsed_seconds=time.monotonic()-started, scope=protocol['scope']))
            write_json(output/'status.json', dict(status='completed', completed_epochs=EPOCHS,
                epochs=EPOCHS, final=epoch_rows, fairness_preserved=True))
        torch.distributed.barrier()
    except BaseException as error:
        failed = True
        output.mkdir(parents=True, exist_ok=True)
        write_json(output/f'{args.phase}_failure_rank{dist_utils.get_rank()}.json', dict(passed=False, error=repr(error)))
        raise
    finally:
        if failed and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        else:
            dist_utils.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', required=True, choices=('preflight', 'train'))
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--reference-accuracy', required=True)
    parser.add_argument('--output-dir', required=True)
    run(parser.parse_args())
