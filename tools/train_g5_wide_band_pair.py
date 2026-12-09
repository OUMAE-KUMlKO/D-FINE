#!/usr/bin/env python3
"""Paired shared-G5 decoder/evidence adaptation with a disposable two-step preflight."""
import argparse
import copy
from contextlib import contextmanager, nullcontext
import json
import math
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.g5_cache_diagnostic import G5CacheDiagnostic
from tools.g5_wide_band import WideBandEvidence
from tools.train_g5_cache_adaptation_pair import (
    BATCHES_PER_EPOCH, DECODER_PREFIXES, METRIC_TOLERANCE, capture_torch_rng,
    check_frozen_state, gradient_evidence, initial_metric_deviation,
    make_optimizer as shared_optimizer, paired_optimizer_step, restore_torch_rng,
    same_torch_rng, set_training_mode, snapshot_frozen_state,
)

ARMS = ('control', 'wide')
CACHE_MODE = 'shared_evidence'
SOURCE_EPOCH, SOURCE_COMPLETED_EPOCHS = 86, 87
DEFAULT_EPOCHS, DECODER_LR, G5_LR = 2, 5e-6, 5e-5
WIDE_STEP_PX, WIDE_CHUNK_SIZE = 2., 128


def evidence_spec(arm):
    return dict(cache_mode=CACHE_MODE, evidence_mode='wide_band' if arm == 'wide' else 'original',
                wide_band_step_px=WIDE_STEP_PX if arm == 'wide' else None,
                wide_chunk_size=WIDE_CHUNK_SIZE if arm == 'wide' else None)


@contextmanager
def evidence_context(model, arm, checkpoint_encoding=False):
    wide = (WideBandEvidence(model, WIDE_STEP_PX, collect_stats=False, wide_chunk_size=WIDE_CHUNK_SIZE)
            if arm == 'wide' else nullcontext())
    with wide as band, G5CacheDiagnostic(model, CACHE_MODE, checkpoint_encoding=checkpoint_encoding) as cache:
        yield cache, band


def reference_metrics(reference):
    if reference.get('passed') is not True:
        raise ValueError('Expected a passed control/wide zero-step accuracy reference')
    try:
        metrics = {arm: reference['arms'][arm]['metrics'] for arm in ARMS}
    except (KeyError, TypeError) as error:
        raise ValueError('Expected control/wide metrics in the zero-step accuracy reference') from error
    if any(not isinstance(values, list) or len(values) != 12 or not all(
        isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        for value in values
    ) for values in metrics.values()):
        raise ValueError('Expected all twelve finite previously validated metrics for each arm')
    return metrics


def make_paired_models(model):
    models = dict(control=model, wide=copy.deepcopy(model))
    first, second = (models[arm].state_dict() for arm in ARMS)
    if first.keys() != second.keys() or any(not torch.equal(value, second[key]) for key, value in first.items()):
        raise ValueError('Both arms must have identical initial full state')
    scopes = {}
    for arm, current in models.items():
        current.requires_grad_(False)
        current.checkpoint_strips = False
        for name, parameter in current.named_parameters():
            enabled = name.startswith(DECODER_PREFIXES) or name.startswith('refiner.heads.')
            if name.startswith('refiner.heads.'):
                _, _, layer, component, *_ = name.split('.')
                if int(layer) > 0 and component in ('projection', 'strip_encoder', 'edge_fusion'):
                    enabled = False
            parameter.requires_grad_(enabled)
        set_training_mode(current)
        named = list(current.named_parameters())
        scopes[arm] = dict(**evidence_spec(arm),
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


def make_optimizer(model, settings, decoder_lr, g5_lr):
    optimizer = shared_optimizer(model, settings)
    for group in optimizer.param_groups:
        group['lr'] = decoder_lr if group['component'] == 'decoder' else g5_lr
    return optimizer


def seed_training_loader(loader, seed, rank):
    loader.generator = torch.Generator().manual_seed(seed + rank)
    loader.sampler.seed = seed


def checkpoint_payload(arm, model, optimizer, scaler, scope, initialization, row, *, seed=0):
    wide_instructions = (
        f'Enter WideBandEvidence(model, {WIDE_STEP_PX}, wide_chunk_size={WIDE_CHUNK_SIZE}, '
        'collect_stats=False) before the cache context. ' if arm == 'wide' else ''
    )
    return dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
        arm=arm, **evidence_spec(arm), training_scope=scope, initialization=initialization,
        learning_rates={group['component']: group['lr'] for group in optimizer.param_groups},
        initialization_component='ema', evaluation_component='model', new_ema=False,
        source_checkpoint=initialization['source_checkpoint'], seed=seed,
        load_instructions='Install the original boundary_content bridge and strictly load model. '
            + wide_instructions + f'Run inside G5CacheDiagnostic(model, {CACHE_MODE!r}). '
            'For training set checkpoint_strips=False and checkpoint_encoding=True.', **row)


def train_batch(models, parallel, criteria, optimizers, scalers, images, targets,
                data_epoch, batch, inspect_gradients=False):
    rng_before = capture_torch_rng()
    rows, finite = {}, True
    for arm in ARMS:
        if arm == 'wide':
            restore_torch_rng(rng_before)
        optimizer, scaler = optimizers[arm], scalers[arm]
        optimizer.zero_grad(set_to_none=True)
        with evidence_context(models[arm], arm, checkpoint_encoding=True) as (cache, band):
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
            execution = dict(cache=cache.report(), cache_count_scope='forward only')
            if band is not None:
                execution.update(wide_band=band.report(), wide_band_count_scope='forward and backward recompute')
                if execution['wide_band']['encode_calls'] <= execution['wide_band']['forwards']:
                    raise RuntimeError('Expected wide-band encoding during backward recomputation')
            rows[arm].update(gradient_evidence(models[arm], norms), execution=execution,
                             loss_keys=sorted(losses))
        if arm == 'control':
            rng_after = capture_torch_rng()
        elif not same_torch_rng(rng_after, capture_torch_rng()):
            raise RuntimeError('Control/wide consumed different CPU/CUDA random trajectories')
        del predictions, losses, loss
    flag = torch.tensor(int(finite), dtype=torch.int32, device=images.device)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
    # The shared update helper expects its original second-arm key.
    stepped = paired_optimizer_step(
        dict(control=optimizers['control'], shared=optimizers['wide']),
        dict(control=scalers['control'], shared=scalers['wide']), bool(flag.item()))
    return rows, stepped


def run(args):
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate
    from tools.query_boundary_content_live import install_boundary_content
    from tools.train_boundary_query import guard_raw_losses, write_json
    from tools.train_g5_shared_evidence_full120 import evaluation_parameters
    from tools.train_query_full80 import criterion_fp32_inputs, validate_protocol

    dist_utils.setup_distributed(seed=args.seed)
    # Match the validated wide-band FP32 evaluation/benchmark backend.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False
    output, failed = Path(args.output_dir), False
    data_epochs = list(range(SOURCE_COMPLETED_EPOCHS, SOURCE_COMPLETED_EPOCHS + args.epochs))
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Expected one complete eight-GPU node')
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=True)
            if args.phase == 'train':
                preflight = json.loads((output/'preflight.json').read_text())
                if (not preflight['passed']
                        or preflight['initialization']['source_checkpoint'] != str(Path(args.checkpoint).resolve())
                        or preflight['protocol']['seed'] != args.seed):
                    raise ValueError('Train requires the successful disposable preflight on this checkpoint and seed')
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
        if (checkpoint.get('epoch') != SOURCE_EPOCH
                or checkpoint.get('completed_epochs') != SOURCE_COMPLETED_EPOCHS
                or checkpoint.get('cache_mode') != CACHE_MODE
                or not isinstance(weights, dict) or len(weights) != 1284
                or sum(name.startswith('boundary_content.head.') for name in weights) != 12
                or any(name.startswith('boundary_content_second.') for name in weights)):
            raise ValueError('Expected the retained single-content shared-G5 epoch87 best EMA')
        reference = json.loads(Path(args.reference_accuracy).read_text())
        expected = reference_metrics(reference)
        initialization = dict(initialization_component='ema', source_epoch=SOURCE_EPOCH,
            source_completed_epochs=SOURCE_COMPLETED_EPOCHS, state_tensors=len(weights),
            source_cache_mode=CACHE_MODE, reference_metrics_by_arm=expected,
            reference_model_spec=reference.get('model_spec'), source_optimizer_loaded=False, full_state_resume=False)
        raw.load_state_dict(weights, strict=True)
        if any(not torch.equal(value, weights[name]) for name, value in raw.state_dict().items()):
            raise ValueError('Source EMA tensors were not loaded exactly')
        if sum(parameter.numel() for parameter in raw.boundary_content.head.parameters()) != 75936:
            raise ValueError('Expected the retained 75936-parameter content head')
        initialization.update(source_checkpoint=str(Path(args.checkpoint).resolve()), strict_load=True)
        del checkpoint, weights
        models, scopes = make_paired_models(raw)
        for scope in scopes.values():
            if (scope['decoder_parameters'], scope['g5_parameters']) != (8045086, 177670):
                raise ValueError('Expected 8,045,086 decoder and 177,670 shared G5 trainable parameters')
        frozen = {arm: snapshot_frozen_state(model) for arm, model in models.items()}
        device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
        for model in models.values():
            model.float().to(device)
        criteria = dict(control=cfg.criterion, wide=copy.deepcopy(cfg.criterion))
        for criterion in criteria.values():
            criterion.to(device)
            criterion.register_forward_pre_hook(criterion_fp32_inputs, with_kwargs=True)
            guard_raw_losses(getattr(criterion, 'base_criterion', criterion))
        postprocessor = cfg.postprocessor.to(device).eval()
        val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
        if len(val_loader.dataset) != 548:
            raise ValueError('Expected all 548 validation images')

        def evaluate_arm(arm, data_epoch):
            with evaluation_parameters(models[arm]), evidence_context(models[arm], arm), \
                    torch.no_grad(), torch.autocast('cuda', enabled=False):
                result, _ = evaluate(models[arm], criteria[arm], postprocessor, val_loader,
                    cfg.evaluator, device, epoch=data_epoch, use_wandb=False)
            values = [float(value) for value in result['coco_eval_bbox']]
            if len(values) != 12 or not all(map(math.isfinite, values)):
                raise RuntimeError('Expected all twelve finite raw validation metrics')
            return values

        initial = {}
        if args.phase == 'train':
            for arm in ARMS:
                values = evaluate_arm(arm, SOURCE_EPOCH)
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
            optimizers[arm] = make_optimizer(model, cfg.yaml_cfg['optimizer'], args.decoder_lr, args.g5_lr)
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
        seed_training_loader(loader, args.seed, dist_utils.get_rank())
        dist_utils.setup_seed(args.seed)
        protocol = dict(initialization=initialization, source=str(ROOT), config=str(Path(args.config).resolve()),
            reference_accuracy=str(Path(args.reference_accuracy).resolve()), initialization_component='ema',
            evaluation_component='model', epochs=args.epochs, data_epochs=data_epochs, seed=args.seed,
            world_size=8, total_batch_size=16, train_images=6471, val_images=548, resolution=640,
            attempted_updates_per_epoch=BATCHES_PER_EPOCH, attempted_updates_per_arm=args.epochs*BATCHES_PER_EPOCH,
            evidence_by_arm={arm: evidence_spec(arm) for arm in ARMS}, initial_states_identical=True, training_scopes=scopes,
            frozen_state_tensors={arm: len(snapshot) for arm, snapshot in frozen.items()},
            optimizer=dict(type='AdamW', decoder_lr=args.decoder_lr, g5_lr=args.g5_lr,
                betas=cfg.yaml_cfg['optimizer']['betas'], weight_decay=cfg.yaml_cfg['optimizer']['weight_decay'],
                decoder_norm_bn_weight_decay=0., clip_decoder=.1, clip_g5=.1, fresh_state=True),
            scaler_initial_scale=256., scheduler=None, new_ema=False, ddf_weight=0.,
            numerical_backend=dict(tf32_matmul=False, tf32_cudnn=False,
                                   cudnn_benchmark=True, cudnn_deterministic=False),
            loss='Original complete weighted criterion with auxiliary and DN supervision',
            same_batch_single_loader=True, rng='Restore CPU/current-CUDA state before wide; verify identical ending states',
            update_policy='Both backward/unscale/clip operations and global finite check precede either optimizer step',
            preflight_updates_discarded=True, unchanged_native_detach=True,
            scope='Paired decoder/G5 adaptation from the retained shared-G5 EMA',
            wide_band_preflight_counter_scope='forward and backward recompute')
        if dist_utils.is_main_process() and args.phase == 'train':
            write_json(output/'provenance.json', protocol)
        history, preflight_rows = [], []
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats(device)
        for epoch, data_epoch in enumerate(data_epochs[:1] if args.phase == 'preflight' else data_epochs):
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
                    minus_initial_control_metric_points=[100*(a-b) for a, b in zip(values, expected['control'])],
                    elapsed_seconds=time.monotonic()-started)
                if row['optimizer_updates']+row['skipped_updates'] != BATCHES_PER_EPOCH:
                    raise RuntimeError('Unexpected paired epoch update budget')
                epoch_rows[arm] = row
                history.append(dict(arm=arm, **evidence_spec(arm), **row))
                if dist_utils.is_main_process():
                    payload = checkpoint_payload(arm, models[arm], optimizers[arm], scalers[arm], scopes[arm],
                                                 initialization, row, seed=args.seed)
                    if len(payload['model']) != 1284:
                        raise RuntimeError('Expected the complete1284-tensor model checkpoint')
                    torch.save(payload, output/arm/f'epoch_{epoch+1:02d}.pth')
                    with (output/'metrics.jsonl').open('a') as stream:
                        stream.write(json.dumps(history[-1], allow_nan=False)+'\n')
            if dist_utils.is_main_process():
                write_json(output/'status.json', dict(status='evaluated', completed_epochs=epoch+1,
                    epochs=args.epochs, final=epoch_rows, fairness_preserved=True))
        if args.phase == 'train' and dist_utils.is_main_process():
            write_json(output/'summary.json', dict(passed=True, completed_epochs=args.epochs, epochs=args.epochs,
                seed=args.seed,
                fairness_preserved=True, frozen_state_exact=True, cpu_cuda_rng_trajectories_identical=True,
                evidence_by_arm={arm: evidence_spec(arm) for arm in ARMS}, evaluation_component='model', initial=initial, final=epoch_rows,
                epoch_records=history, initial_wide_minus_control_metric_points=[100*(a-b)
                    for a, b in zip(expected['wide'], expected['control'])],
                final_wide_minus_control_metric_points=[100*(a-b)
                    for a, b in zip(epoch_rows['wide']['metrics'], epoch_rows['control']['metrics'])],
                elapsed_seconds=time.monotonic()-started, scope=protocol['scope']))
            write_json(output/'status.json', dict(status='completed', completed_epochs=args.epochs,
                epochs=args.epochs, final=epoch_rows, fairness_preserved=True))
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


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', required=True, choices=('preflight', 'train'))
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--reference-accuracy', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--epochs', type=int, default=DEFAULT_EPOCHS)
    parser.add_argument('--decoder-lr', type=float, default=DECODER_LR)
    parser.add_argument('--g5-lr', type=float, default=G5_LR)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args(argv)
    if args.epochs < 1 or any(not math.isfinite(lr) or lr <= 0 for lr in (args.decoder_lr, args.g5_lr)):
        parser.error('epochs and learning rates must be finite and positive')
    if not 0 <= args.seed <= 2**32 - 8:
        parser.error('seed must fit in a NumPy uint32 after adding the rank')
    return args


if __name__ == '__main__':
    run(parse_args())
