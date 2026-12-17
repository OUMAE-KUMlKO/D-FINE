#!/usr/bin/env python3
"""Mid-training raw/optimizer restart for a paired 200-step C decoupling test."""
import copy
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import train_c_native_anchor_pair as pair
from tools.c_decoupled_score import CDecoupledScoreContext

CHECKPOINT = Path('/cluster/home/zzy/D-FINE/output/g5_wide_evidence_full120_20261209/results/epoch_059.pth')
METHOD = 'midstage_raw_optimizer_native_c_decoupling_with_live_boundary_evidence'
WEIGHTS = dict(control=0., anchored=1.)
GROUP_LENGTHS = (75, 220, 345)
GROUP_LRS = (1.25e-5, 2.5e-4, 2.5e-4)
INITIAL_OPTIMIZER_STEP = 23829
SOURCE_EPOCH, DATA_EPOCH, STEPS = 58, 59, 200
_run = pair.run


class LiveBoundaryDecoupling(CDecoupledScoreContext):
    def __init__(self, model, criterion, weight=1.):
        super().__init__(model, criterion, weight=weight, detach_evidence=False)


def training_mode(model):
    # Restore the original full-training BatchNorm mode; SyncBN is installed below.
    model.train()


def bn_running_buffers(model):
    names = set()
    for prefix, module in model.named_modules(remove_duplicate=False):
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            for name in ('running_mean', 'running_var', 'num_batches_tracked'):
                if getattr(module, name, None) is not None:
                    names.add(f'{prefix}.{name}' if prefix else name)
    return names


def validate_saved_optimizer(state):
    groups = state['param_groups']
    if tuple(len(group['params']) for group in groups) != GROUP_LENGTHS:
        raise ValueError('Checkpoint optimizer group sizes do not match the original ordering')
    if tuple(float(group['lr']) for group in groups) != GROUP_LRS:
        raise ValueError('Checkpoint optimizer learning rates do not match epoch59 training')
    ids = [key for group in groups for key in group['params']]
    if len(ids) != len(set(ids)) or set(ids) != set(state['state']) or len(ids) != 640:
        raise ValueError('Expected 640 distinct initialized optimizer parameter states')
    steps = [float(state['state'][key]['step']) for key in ids]
    if any(not math.isfinite(step) or step != INITIAL_OPTIMIZER_STEP for step in steps):
        raise ValueError('Expected the original 23,829 successful optimizer updates')


def restore_optimizer(model, settings, saved):
    groups = pair.YAMLConfig.get_optim_params(settings, model)
    optimizer = torch.optim.AdamW(groups, lr=settings['lr'],
        weight_decay=settings['weight_decay'], betas=tuple(settings['betas']))
    if tuple(len(group['params']) for group in optimizer.param_groups) != GROUP_LENGTHS:
        raise ValueError('Constructed optimizer parameter groups differ from the checkpoint')
    assigned = [id(p) for group in optimizer.param_groups for p in group['params']]
    active = {id(p) for p in model.parameters() if p.requires_grad}
    if len(assigned) != len(set(assigned)) or set(assigned) != active:
        raise RuntimeError('Every active parameter must enter the original optimizer once')
    optimizer.load_state_dict(copy.deepcopy(saved))
    if tuple(float(group['lr']) for group in optimizer.param_groups) != GROUP_LRS:
        raise RuntimeError('Loading optimizer state changed the required learning rates')
    for loaded_group, original_group in zip(optimizer.param_groups, saved['param_groups']):
        for parameter, original_id in zip(loaded_group['params'], original_group['params']):
            restored = optimizer.state[parameter]
            original = saved['state'][original_id]
            if float(restored['step']) != float(original['step']):
                raise RuntimeError('Optimizer update counter was not restored')
            for key in ('exp_avg', 'exp_avg_sq'):
                if tuple(restored[key].shape) != tuple(parameter.shape):
                    raise RuntimeError('Optimizer moments do not match parameter ordering/shapes')
                if not torch.equal(restored[key].detach().cpu(), original[key]):
                    raise RuntimeError('Optimizer moment values were not restored exactly')
    return optimizer


def build_pair(args, device):
    if args.checkpoint.resolve() != CHECKPOINT.resolve():
        raise ValueError('This experiment requires the specified epoch_059 raw checkpoint')
    cfg = pair.YAMLConfig(str(args.config))
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    torch.manual_seed(0)
    raw = cfg.model
    pair.install_boundary_content(raw)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if (checkpoint.get('epoch') != SOURCE_EPOCH or checkpoint.get('completed_epochs') != SOURCE_EPOCH + 1
            or len(checkpoint.get('model', {})) != 1284):
        raise ValueError('Expected epoch58/completed59, 1284-state raw model; EMA is not accepted')
    raw.load_state_dict(checkpoint['model'], strict=True)
    if pair.freeze_unused_encoders(raw) != 249920:
        raise ValueError('Unexpected inactive later G5 encoder parameters')
    raw.float()
    if not cfg.sync_bn:
        raise ValueError('The original full-training SyncBatchNorm protocol is required')
    raw = torch.nn.SyncBatchNorm.convert_sync_batchnorm(raw)
    models = dict(control=raw, anchored=copy.deepcopy(raw))
    if any(not torch.equal(value, models['anchored'].state_dict()[key])
           for key, value in raw.state_dict().items()):
        raise RuntimeError('Initial raw paired model states differ')
    if any(p is q for p, q in zip(raw.parameters(), models['anchored'].parameters())):
        raise RuntimeError('The paired models must own independent parameters')
    expected = list(map(float, checkpoint['raw_metrics']['coco_eval_bbox']))
    if len(expected) != 12 or not all(math.isfinite(value) for value in expected):
        raise ValueError('Expected twelve finite raw validation metrics')
    saved_optimizer = checkpoint['optimizer']
    validate_saved_optimizer(saved_optimizer)
    scaler_state = copy.deepcopy(checkpoint['scaler'])
    json.dumps(scaler_state, allow_nan=False)
    original_criterion = cfg.criterion
    original_criterion.load_state_dict(checkpoint['criterion'], strict=True)
    criteria = dict(control=original_criterion, anchored=copy.deepcopy(original_criterion))
    frozen, optimizers, allowed_bn = {}, {}, {}
    settings = cfg.yaml_cfg['optimizer']
    for arm, model in models.items():
        allowed_bn[arm] = sorted(bn_running_buffers(model))
        snapshot = pair.snapshot_frozen_state(model)
        frozen[arm] = {name: value for name, value in snapshot.items() if name not in allowed_bn[arm]}
        model.to(device)
        criteria[arm].to(device)
        criteria[arm].register_forward_pre_hook(pair.criterion_fp32_inputs, with_kwargs=True)
        pair.guard_raw_losses(criteria[arm])
        optimizers[arm] = restore_optimizer(model, settings, saved_optimizer)
    for first_group, second_group in zip(optimizers['control'].param_groups, optimizers['anchored'].param_groups):
        for first, second in zip(first_group['params'], second_group['params']):
            for key in ('exp_avg', 'exp_avg_sq'):
                a, b = optimizers['control'].state[first][key], optimizers['anchored'].state[second][key]
                if a.data_ptr() == b.data_ptr() or not torch.equal(a, b):
                    raise RuntimeError('Paired optimizer moments must be equal and independently owned')
    collate = cfg.train_dataloader.collate_fn
    if collate.scales is None or DATA_EPOCH >= collate.stop_epoch:
        raise ValueError('Midstage training must retain the original active multiscale pipeline')
    resolutions = [[int(scale), int(scale)] for scale in collate.scales]
    metadata = dict(method=METHOD, checkpoint=str(args.checkpoint.resolve()),
        initialization_component='model', source_epoch=SOURCE_EPOCH, source_completed_epochs=SOURCE_EPOCH + 1,
        expected_metrics=expected, state_tensors=1284, strict_load=True, initial_pair_state_exact=True,
        source=str(ROOT), seed=0, attempted_steps=STEPS, data_epoch=DATA_EPOCH,
        train_batch_size=16, val_batch_size=32, main_lr=GROUP_LRS[1], backbone_lr=GROUP_LRS[0],
        optimizer_state_loaded=True, optimizer_state_entries=640, optimizer_group_lengths=list(GROUP_LENGTHS),
        optimizer_group_lrs=list(GROUP_LRS), optimizer_initial_steps=INITIAL_OPTIMIZER_STEP,
        optimizer_moments_restored_exact=True, optimizer_pair_independent=True,
        criterion_state_loaded=True, resume_scaler_state=scaler_state,
        batch_norm_statistics_frozen=False, sync_batchnorm=True,
        allowed_bn_running_buffers=allowed_bn['control'], allowed_train_resolutions=resolutions,
        all_original_active_parameters_trainable=True,
        trainable_parameters=sum(p.numel() for p in raw.parameters() if p.requires_grad),
        new_ema=False, evaluation_component='model',
        decoupling_weights=dict(WEIGHTS), detach_evidence=False,
        native_score_anchor=False, additional_parameters=0, additional_image_sampling=False,
        inference_operations_unchanged=True,
        arm_meanings=dict(control='original C supervision with resumed raw/optimizer/scaler',
            anchored='native VFL plus corrected C VFL with live boundary-evidence gradient'),
        legacy_anchor_weight_field='decoupling switch 0/1; not native-score anchoring',
        data_trajectory='new seed0 paired data/augmentation trajectory at data_epoch59; not historical worker/RNG replay',
        schedule='200 attempted updates within one epoch; restored learning rates remain constant, no epoch scheduler step',
        preflight_updates_discarded=True)
    del checkpoint, saved_optimizer
    return cfg, models, criteria, frozen, optimizers, metadata


def run(args):
    if args.checkpoint.resolve() != CHECKPOINT.resolve():
        raise ValueError('Only the specified midstage raw checkpoint is valid')
    if args.phase == 'train':
        report = json.loads((args.output / 'preflight.json').read_text())
        metadata = report['initialization']
        if (not report.get('passed') or metadata.get('method') != METHOD
                or metadata.get('initialization_component') != 'model'
                or metadata.get('source_epoch') != SOURCE_EPOCH
                or metadata.get('data_epoch') != DATA_EPOCH
                or not metadata.get('optimizer_state_loaded')
                or metadata.get('batch_norm_statistics_frozen') is not False
                or metadata.get('sync_batchnorm') is not True
                or metadata.get('decoupling_weights') != WEIGHTS
                or Path(metadata['checkpoint']).resolve() != CHECKPOINT.resolve()):
            raise ValueError('Training requires this midstage experiment\'s own passed raw/optimizer preflight')
    return _run(args)


def main():
    original = (pair.CNativeScoreAnchor, pair.WEIGHTS, pair.DATA_EPOCH, pair.STEPS,
                pair.build_pair, pair.training_mode, pair.run, pair.__doc__)
    pair.CNativeScoreAnchor = LiveBoundaryDecoupling
    pair.WEIGHTS, pair.DATA_EPOCH, pair.STEPS = dict(WEIGHTS), DATA_EPOCH, STEPS
    pair.build_pair, pair.training_mode, pair.run, pair.__doc__ = build_pair, training_mode, run, __doc__
    try:
        pair.main()
    finally:
        (pair.CNativeScoreAnchor, pair.WEIGHTS, pair.DATA_EPOCH, pair.STEPS,
         pair.build_pair, pair.training_mode, pair.run, pair.__doc__) = original


if __name__ == '__main__':
    main()
