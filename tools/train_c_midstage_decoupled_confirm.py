#!/usr/bin/env python3
"""Seed1, 400-step midstage C-decoupling confirmation with restored original EMA."""
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.optim.ema import ModelEMA
from tools import train_c_native_anchor_pair as pair
from tools import train_c_midstage_decoupled_pair as midstage

METHOD = 'midstage_raw_optimizer_live_boundary_decoupling_seed1_400_original_ema'
SEED, STEPS = 1, 400
EVALUATION_STEPS = [200, 400]
_run = pair.run
_train_batch = pair.train_batch
_compare_initial_predictions = pair.compare_initial_predictions
_save_pair_evaluation = pair.save_pair_evaluation
_state = {}


def check_independent_models(models, emas):
    """Deep-copied Q bound methods must refer to their own registered bridge."""
    copies = [*models.values(), *(ema.module for ema in emas.values())]
    seen_storage, seen_bridges = set(), set()
    for model in copies:
        bridge = model.boundary_content
        if id(bridge) in seen_bridges or 'forward' in vars(model) or model.checkpoint_strips:
            raise RuntimeError('Raw/EMA copies must own independent Q bridges without execution closures')
        seen_bridges.add(id(bridge))
        layer = model.decoder.decoder.layers[0]
        for hooks, name in ((model.frontend._forward_hooks, 'capture_evidence'),
                            (layer._forward_hooks, 'reconstruct')):
            method = getattr(bridge, name)
            matching = [hook for hook in hooks.values()
                        if getattr(hook, '__func__', None) is method.__func__]
            if len(matching) != 1 or matching[0].__self__ is not bridge:
                raise RuntimeError(f'A copied Q {name} hook points at another model')
        if getattr(layer.cross_attn.ms_deformable_attn_core, '__self__', None) is not bridge:
            raise RuntimeError('The copied first attention core does not belong to its Q bridge')
        storage = {tensor.data_ptr() for tensor in model.state_dict().values() if tensor.numel()}
        if seen_storage.intersection(storage):
            raise RuntimeError('Raw/EMA models share parameter or buffer storage')
        seen_storage.update(storage)
    if any(parameter.requires_grad for ema in emas.values() for parameter in ema.module.parameters()):
        raise RuntimeError('Restored EMA parameters must remain frozen')


def build_pair(args, device):
    if getattr(args, 'seed', SEED) != SEED:
        raise ValueError('This independent confirmation requires seed1')
    cfg, models, criteria, frozen, optimizers, metadata = midstage.build_pair(args, device)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    settings = dict(cfg.yaml_cfg['ema'])
    if (not cfg.yaml_cfg['use_ema'] or settings.pop('type') != 'ModelEMA'
            or settings != dict(decay=.9999, warmups=1000, start=0)):
        raise ValueError('Expected the original full120 EMA decay/warmup/start protocol')
    saved = checkpoint['ema']
    updates = int(saved['updates'])
    if updates != (midstage.SOURCE_EPOCH + 1) * 404 or len(saved['module']) != 1284:
        raise ValueError('Expected the original epoch59 EMA weights and attempted-update count')
    expected = list(map(float, checkpoint['metrics']['coco_eval_bbox']))
    if len(expected) != 12 or not all(math.isfinite(value) for value in expected):
        raise ValueError('Expected twelve finite original EMA metrics')
    emas = {}
    for arm, model in models.items():
        ema = ModelEMA(model, **settings)
        ema.load_state_dict(saved, strict=True)
        if ema.updates != updates or any(not torch.equal(value.detach().cpu(), saved['module'][key])
                for key, value in ema.module.state_dict().items()):
            raise RuntimeError('Original EMA weights/update counter were not restored exactly')
        emas[arm] = ema
    check_independent_models(models, emas)
    metadata.update(method=METHOD, seed=SEED, attempted_steps=STEPS,
        evaluation_steps=list(EVALUATION_STEPS), evaluation_components=['model', 'ema.module'],
        ema_state_loaded=True, ema_initial_updates=updates, expected_ema_metrics=expected,
        ema_settings=settings, ema_updates_per_attempt=True, new_ema=False,
        raw_ema_storage_independent=True, raw_ema_q_hooks_independent=True,
        data_trajectory='new seed1 paired data/augmentation trajectory at data_epoch59; not historical worker/RNG replay',
        schedule='400 of 404 epoch59 attempts; restored learning rates remain constant, no epoch scheduler step',
        final_checkpoint_includes=['model', 'ema', 'optimizer', 'scaler', 'criterion'],
        source_attempted_updates=updates)
    _state.clear()
    _state.update(cfg=cfg, models=models, criteria=criteria, emas=emas, optimizers=optimizers,
        metadata=metadata, output=args.output.resolve(), successful=0)
    return cfg, models, criteria, frozen, optimizers, metadata


def compare_initial_predictions(models, loader, device):
    _compare_initial_predictions(models, loader, device)
    ema_models = {arm: ema.module for arm, ema in _state['emas'].items()}
    _compare_initial_predictions(ema_models, loader, device)
    check_independent_models(models, _state['emas'])
    initial = pair.evaluate_model(_state['cfg'], ema_models['control'], _state['criteria']['control'],
                                  loader, device, midstage.DATA_EPOCH)
    deviation = max(abs(a-b) for a, b in zip(initial['metrics12'],
                                           _state['metadata']['expected_ema_metrics']))
    if deviation > 1e-8:
        raise RuntimeError(f'Initial restored EMA metrics failed reproduction: {deviation}')
    if pair.dist_utils.is_main_process():
        pair.write_json(_state['output'] / 'initial_ema_evaluation.json',
            dict(initial, max_abs_deviation=deviation, pair_initial_predictions_exact=True,
                 evaluation_component='ema.module', raw_ema_q_hooks_independent=True,
                 ema_updates=_state['metadata']['ema_initial_updates']))


def train_batch(models, parallel, criteria, optimizers, scalers, routes, anchors,
                images, targets, step, inspect=False):
    rows, stepped = _train_batch(models, parallel, criteria, optimizers, scalers, routes,
                                anchors, images, targets, step, inspect=inspect)
    _state['scalers'] = scalers
    _state['successful'] += int(stepped)
    for arm in pair.ARMS:
        # Original det_engine updates EMA after every attempted batch, including AMP skips.
        ema = _state['emas'][arm]
        ema.update(models[arm])
        if ema.updates != _state['metadata']['ema_initial_updates'] + step + 1:
            raise RuntimeError('Restored EMA update count departed from the original rule')
        rows[arm]['ema_updates'] = ema.updates
    return rows, stepped


def save_pair_evaluation(cfg, models, criteria, loader, device, output, step, metadata):
    _save_pair_evaluation(cfg, models, criteria, loader, device, output, step, metadata)
    results = {arm: pair.evaluate_model(cfg, _state['emas'][arm].module, criteria[arm],
                                       loader, device, midstage.DATA_EPOCH) for arm in pair.ARMS}
    if pair.dist_utils.is_main_process():
        comparison = dict(step=step, cases=results, evaluation_component='ema.module',
            ema_updates={arm: _state['emas'][arm].updates for arm in pair.ARMS},
            anchored_minus_control_points=[100*(a-b) for a, b in zip(
                results['anchored']['metrics12'], results['control']['metrics12'])],
            delta_initial_points={arm: [100*(a-b) for a, b in zip(
                results[arm]['metrics12'], metadata['expected_ema_metrics'])] for arm in pair.ARMS})
        pair.write_json(output / f'ema_comparison_step_{step:03d}.json', comparison)
        if step == STEPS:
            raw = json.loads((output / f'comparison_step_{step:03d}.json').read_text())['cases']
            for arm in pair.ARMS:
                torch.save(dict(model=models[arm].state_dict(), ema=_state['emas'][arm].state_dict(),
                    optimizer=_state['optimizers'][arm].state_dict(), scaler=_state['scalers'][arm].state_dict(),
                    criterion=criteria[arm].state_dict(), arm=arm, seed=SEED, attempted_steps=step,
                    successful_updates=_state['successful'], skipped_updates=step-_state['successful'],
                    epoch=midstage.SOURCE_EPOCH, completed_epochs=midstage.SOURCE_EPOCH+1,
                    data_epoch=midstage.DATA_EPOCH, epoch_step=step, epoch_steps=404,
                    ema_updates=_state['emas'][arm].updates,
                    metrics=dict(coco_eval_bbox=results[arm]['metrics12']),
                    raw_metrics=dict(coco_eval_bbox=raw[arm]['metrics12']),
                    decoupling_weight=midstage.WEIGHTS[arm], initialization=metadata,
                    evaluation_components=['model', 'ema.module'], new_ema=False,
                    resume_note='Partial epoch checkpoint for tracing; historical worker/RNG state is not restored.'),
                    output / f'{arm}_step_{step:03d}_full.pth')
        print(json.dumps(dict(step=step, evaluation_component='ema.module',
            AP={arm: 100*results[arm]['metrics12'][0] for arm in pair.ARMS},
            APs={arm: 100*results[arm]['metrics12'][3] for arm in pair.ARMS})), flush=True)
    torch.distributed.barrier()


def run(args):
    if args.checkpoint.resolve() != midstage.CHECKPOINT.resolve():
        raise ValueError('The specified epoch_059 checkpoint is required')
    if getattr(args, 'seed', 0) != SEED:
        raise ValueError('Pass --seed 1 for this independent confirmation')
    if args.phase == 'train':
        report = json.loads((args.output / 'preflight.json').read_text())
        metadata = report['initialization']
        if (not report.get('passed') or metadata.get('method') != METHOD
                or metadata.get('seed') != SEED or metadata.get('attempted_steps') != STEPS
                or metadata.get('evaluation_steps') != EVALUATION_STEPS
                or metadata.get('initialization_component') != 'model'
                or metadata.get('source_epoch') != midstage.SOURCE_EPOCH
                or metadata.get('data_epoch') != midstage.DATA_EPOCH
                or not metadata.get('optimizer_state_loaded') or not metadata.get('ema_state_loaded')
                or metadata.get('batch_norm_statistics_frozen') is not False
                or metadata.get('sync_batchnorm') is not True
                or metadata.get('decoupling_weights') != midstage.WEIGHTS
                or Path(metadata['checkpoint']).resolve() != midstage.CHECKPOINT.resolve()):
            raise ValueError('Training requires this seed1/400-step/restored-EMA confirmation preflight')
        initial = json.loads((args.output / 'initial_ema_evaluation.json').read_text())
        if (initial['max_abs_deviation'] > 1e-8 or not initial['raw_ema_q_hooks_independent']
                or initial['ema_updates'] != metadata['ema_initial_updates']):
            raise ValueError('The original EMA must pass its initial metric and independence checks')
    return _run(args)


def main():
    names = ('CNativeScoreAnchor', 'WEIGHTS', 'DATA_EPOCH', 'STEPS', 'build_pair', 'training_mode',
             'compare_initial_predictions', 'train_batch', 'save_pair_evaluation', 'run', '__doc__')
    replacements = (midstage.LiveBoundaryDecoupling, dict(midstage.WEIGHTS), midstage.DATA_EPOCH,
        STEPS, build_pair, midstage.training_mode, compare_initial_predictions, train_batch,
        save_pair_evaluation, run, __doc__)
    original = {name: getattr(pair, name) for name in names}
    for name, replacement in zip(names, replacements):
        setattr(pair, name, replacement)
    try:
        pair.main()
    finally:
        for name, value in original.items():
            setattr(pair, name, value)
        _state.clear()


if __name__ == '__main__':
    main()
