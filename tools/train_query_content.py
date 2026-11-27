#!/usr/bin/env python3
"""Query-content probes, frontend training, and full trained-EMA continuations."""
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
from src.optim.ema import ModelEMA

if __package__:
    from .train_boundary_query import (criterion_inputs, guard_raw_losses, require_finite,
                                       scaled_step, write_json)
else:
    from train_boundary_query import (criterion_inputs, guard_raw_losses, require_finite,
                                      scaled_step, write_json)

CONTENT_PREFIX = 'frontend.content_head.'
FIRST_SAMPLING_PREFIX = 'first_sampling_head.'
FRONTEND_PREFIX = 'frontend.'
EXPECTED_AP = 29.701146 / 100
METRIC_TOLERANCE = 1e-5


def load_c_checkpoint(model, path, new_prefix=CONTENT_PREFIX):
    """Load every original C tensor; only the explicitly selected new head may be absent."""
    if new_prefix not in (CONTENT_PREFIX, FIRST_SAMPLING_PREFIX):
        raise ValueError('Unsupported C initialization head prefix')
    checkpoint = torch.load(path, map_location='cpu')
    if not isinstance(checkpoint.get('ema'), dict) or 'module' not in checkpoint['ema']:
        raise ValueError('C initialization requires checkpoint[ema][module]')
    state, expected = checkpoint['ema']['module'], model.state_dict()
    new_keys = {key for key in expected if key.startswith(new_prefix)}
    old_frontend = {key for key in expected
                    if key.startswith('frontend.') and not key.startswith(CONTENT_PREFIX)}
    if not old_frontend or set(state) != set(expected) - new_keys:
        raise ValueError(f'C keys differ: missing={sorted(set(expected)-new_keys-set(state))}, '
                         f'unexpected={sorted(set(state)-(set(expected)-new_keys))}')
    for key, value in state.items():
        if value.shape != expected[key].shape:
            raise ValueError(f'C shape differs: {key}')
    loaded = model.load_state_dict(state, strict=not new_keys)
    if set(loaded.missing_keys) != new_keys or loaded.unexpected_keys:
        raise ValueError(f'Unexpected C checkpoint load result: {loaded}')
    return dict(initialized_new_keys=sorted(new_keys), original_tensors=len(state),
                source_epoch=checkpoint.get('last_epoch', checkpoint.get('epoch')))


def freeze_c_model(model):
    trainable = 0
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(CONTENT_PREFIX))
        trainable += int(parameter.requires_grad)
    if not trainable:
        raise ValueError('Frozen probe requires frontend.content_head parameters')


def load_g5_checkpoint(model, path):
    """Load the complete G5 EMA, leaving every freshly initialized frontend tensor intact."""
    checkpoint = torch.load(path, map_location='cpu')
    if (not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('ema'), dict)
            or not isinstance(checkpoint['ema'].get('module'), dict)):
        raise ValueError('G5 initialization requires checkpoint[ema][module]')
    state, expected = checkpoint['ema']['module'], model.state_dict()
    new_keys = {key for key in expected if key.startswith(FRONTEND_PREFIX)}
    g5_keys = set(expected) - new_keys
    if set(state) != g5_keys:
        raise ValueError(f'G5 keys differ: missing={sorted(g5_keys-set(state))}, '
                         f'unexpected={sorted(set(state)-g5_keys)}')
    for key, value in state.items():
        if not isinstance(value, torch.Tensor) or value.shape != expected[key].shape:
            raise ValueError(f'G5 shape differs: {key}')
    loaded = model.load_state_dict(state, strict=not new_keys)
    if set(loaded.missing_keys) != new_keys or loaded.unexpected_keys:
        raise ValueError(f'Unexpected G5 checkpoint load result: {loaded}')
    return dict(initialized_new_keys=sorted(new_keys), original_tensors=len(state),
                source_epoch=checkpoint.get('last_epoch', checkpoint.get('epoch')),
                checkpoint_component='ema.module', frontend_initialization='scratch',
                g5_source=str(Path(path).resolve()))


def load_joint_checkpoint(model, path):
    """Resume all trained EMA tensors without changing native trainability or initialization."""
    from tools.evaluate_query_content_ablation import load_trained_ema
    loaded = load_trained_ema(model, path)
    return dict(loaded, frontend_initialization='trained_ema', initialized_new_keys=[],
                detector_trainability='native_configuration', full_model_load=True)


def freeze_g5_model(model):
    """Train all frontend parameters; the control does not need a content head."""
    trainable = 0
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith(FRONTEND_PREFIX))
        trainable += int(parameter.requires_grad)
    if not trainable:
        raise ValueError('Frontend joint training requires frontend parameters')


def snapshot_frozen_g5(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            if not key.startswith((FRONTEND_PREFIX, FIRST_SAMPLING_PREFIX))}


def assert_frozen_g5_unchanged(model, ema, reference):
    """Check all original parameters and buffers in both the model and its EMA."""
    for label, module in (('model', model), ('ema', ema.module)):
        state = module.state_dict()
        for key, value in reference.items():
            if not torch.equal(state[key].detach().cpu(), value):
                raise RuntimeError(f'Frozen G5 {label} state changed: {key}')
    return True


class FrontendOnlyEMA:
    """EMA for the fresh frontend, retaining an exact copy of the frozen G5."""
    def __init__(self, model, decay=.999, warmups=0):
        if warmups != 0:
            raise ValueError('Frontend joint EMA requires warmups=0')
        self.module = deepcopy(self._unwrap(model)).eval()
        self.decay = decay
        self.warmups = warmups
        self.updates = 0
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    @staticmethod
    def _unwrap(model):
        return (model.module if isinstance(model, (nn.DataParallel,
                nn.parallel.DistributedDataParallel)) else model)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        state = self._unwrap(model).state_dict()
        for key, value in self.module.state_dict().items():
            if key.startswith(FRONTEND_PREFIX) and value.dtype.is_floating_point:
                value.mul_(self.decay).add_(state[key].detach(), alpha=1 - self.decay)

    def state_dict(self):
        return dict(module=self.module.state_dict(), updates=self.updates)


def set_training_mode(model, frozen):
    """Keep decoder training outputs and input gradients, while freezing BN buffers."""
    model.train()
    if frozen:
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()


def query_optimizer_groups(model):
    norms = (nn.LayerNorm, nn.GroupNorm, nn.modules.batchnorm._BatchNorm,
             nn.modules.instancenorm._InstanceNorm)
    norm_ids = {id(p) for module in model.modules() if isinstance(module, norms)
                for p in module.parameters(recurse=False)}
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        prefix = name.split('.')[0]
        if name.startswith(CONTENT_PREFIX):
            family, lr = 'content_head', 1e-3
        elif name.startswith(FIRST_SAMPLING_PREFIX):
            family, lr = 'first_sampling_head', 1e-3
        elif prefix == 'backbone':
            family, lr = prefix, 1e-5
        elif prefix in ('encoder', 'decoder', 'refiner'):
            family, lr = 'g5', 2.5e-5
        elif prefix == 'frontend':
            family, lr = prefix, 1e-3
        else:
            raise ValueError(f'Unexpected trainable parameter: {name}')
        decay = 0.0 if id(parameter) in norm_ids else 1.25e-4
        groups.setdefault((family, lr, decay), []).append(parameter)
    return [dict(params=params, lr=lr, weight_decay=decay, name=family)
            for (family, lr, decay), params in groups.items()]


def pair_optimizer_groups(model, g5_update):
    """Keep the same gradients/clip scope, intervening only on G5 parameter updates."""
    if g5_update not in ('frozen', 'trainable'):
        raise ValueError('G5 pair requires frozen or trainable update policy')
    groups = query_optimizer_groups(model)
    if g5_update == 'frozen':
        for group in groups:
            if group['name'] in ('backbone', 'g5'):
                group['lr'] = 0.
    return groups


class PairEMA(ModelEMA):
    """Use the original EMA formula while retaining inactive state exactly."""
    def __init__(self, model, optimizer):
        super().__init__(model, decay=.999, warmups=0)
        active_ids = {id(parameter) for group in optimizer.param_groups if group['lr'] != 0
                      for parameter in group['params']}
        active_names = {name for name, parameter in model.named_parameters()
                        if id(parameter) in active_ids}
        self.fixed_keys = tuple(key for key in model.state_dict() if key not in active_names)

    @torch.no_grad()
    def update(self, model):
        super().update(model)
        raw = FrontendOnlyEMA._unwrap(model).state_dict()
        state = self.module.state_dict()
        for key in self.fixed_keys:
            state[key].copy_(raw[key])


def snapshot_pair_state(model, ema):
    state = model.state_dict()
    return dict(g5=snapshot_frozen_g5(model),
                fixed={key: state[key].detach().cpu().clone() for key in ema.fixed_keys})


def check_pair_state(model, ema, reference, g5_update):
    """Verify both raw and EMA state, including native frozen parameters and BN buffers."""
    unchanged = {}
    for label, module in (('model', model), ('ema', ema.module)):
        state = module.state_dict()
        for key, expected in reference['fixed'].items():
            if not torch.equal(state[key].detach().cpu(), expected):
                raise RuntimeError(f'Pair fixed {label} state changed: {key}')
        unchanged[label] = all(torch.equal(state[key].detach().cpu(), value)
                               for key, value in reference['g5'].items())
    expected_unchanged = g5_update == 'frozen'
    if any(value != expected_unchanged for value in unchanged.values()):
        raise RuntimeError(f'G5 {g5_update} update policy violated: {unchanged}')
    return dict(fixed_state_unchanged=True, g5_state_unchanged=expected_unchanged)


def validate_g5_pair_options(mode, g5_update, seed, score_only_control=False,
                             multi_seed_repeat=False):
    if multi_seed_repeat and (mode not in ('g5_pair', 'g5_pair_capacity')
                              or g5_update != 'trainable'):
        raise ValueError('--multi-seed-repeat requires a G5 pair mode and --g5-update trainable')
    if score_only_control and (mode not in ('g5_pair', 'g5_pair_capacity')
                               or g5_update != 'trainable'):
        raise ValueError('--score-only-control requires a G5 pair mode and --g5-update trainable')
    if mode in ('g5_pair', 'g5_pair_capacity'):
        allowed_seeds = (0, 1, 2) if multi_seed_repeat else (2,)
        if g5_update not in ('frozen', 'trainable') or seed not in allowed_seeds:
            raise ValueError(f'G5 pair requires --g5-update frozen|trainable and seed in {allowed_seeds}')
    elif g5_update is not None:
        raise ValueError('--g5-update requires a G5 pair mode')


class _NoEMA:
    updates = 0

    def update(self, model):
        pass


def validate_total_batch_size(total_batch_size):
    if total_batch_size not in (8, 16, 32):
        raise ValueError('Expected total batch size 8, 16, or 32 for eight GPUs')


def validate_training_protocol(mode, supervision, epochs=None, total_batch_size=None,
                               multi_seed_repeat=False, multi_seed_epochs=3):
    if multi_seed_epochs not in (3, 10, 20, 24):
        raise ValueError('--multi-seed-epochs must be 3, 10, 20, or 24')
    if multi_seed_epochs != 3 and not multi_seed_repeat:
        raise ValueError(f'--multi-seed-epochs {multi_seed_epochs} requires --multi-seed-repeat')
    if multi_seed_repeat and mode not in ('g5_pair', 'g5_pair_capacity'):
        raise ValueError('--multi-seed-repeat requires a G5 pair mode')
    if supervision == 'normal_only' and mode != 'frozen':
        raise ValueError('normal_only content supervision requires mode=frozen')
    if total_batch_size is not None:
        validate_total_batch_size(total_batch_size)
    if mode == 'paired' and epochs is not None and epochs != 4:
        raise ValueError('Paired continuation requires exactly four epochs')
    if mode == 'frontend_joint':
        if epochs is not None and epochs != 5:
            raise ValueError('Frontend joint training requires exactly five epochs')
        if total_batch_size is not None and total_batch_size != 16:
            raise ValueError('Frontend joint training requires total batch size 16')
    if mode in ('joint_tune', 'joint_capacity', 'joint_probe'):
        if epochs is not None and epochs != 4:
            raise ValueError('Joint continuation requires exactly four additional epochs')
        if total_batch_size is not None and total_batch_size != 16:
            raise ValueError('Joint continuation requires total batch size 16')
    if mode in ('g5_pair', 'g5_pair_capacity'):
        expected_epochs = multi_seed_epochs if multi_seed_repeat else 1
        if epochs is not None and epochs != expected_epochs:
            raise ValueError(f'G5 pair requires exactly {expected_epochs} additional epochs')
        if total_batch_size is not None and total_batch_size != 16:
            raise ValueError('G5 pair requires total batch size 16')


def validate_amp_probe_options(mode, probe_steps, amp_init_scale, seed, multi_seed_repeat=False,
                               first_sampling_probe=False):
    """Keep the bounded diagnostic controls unavailable to normal training modes."""
    if first_sampling_probe:
        if (mode != 'joint_probe' or probe_steps not in (None, 120) or amp_init_scale != 256
                or seed != 0 or multi_seed_repeat):
            raise ValueError('First-sampling probe requires joint_probe, 120 attempts, seed0 and AMP256')
        return 120
    if multi_seed_repeat and mode not in ('g5_pair', 'g5_pair_capacity'):
        raise ValueError('--multi-seed-repeat requires a G5 pair mode')
    if mode in ('g5_pair', 'g5_pair_capacity'):
        allowed_seeds = (0, 1, 2) if multi_seed_repeat else (2,)
        if probe_steps is not None or amp_init_scale not in (256, 512) or seed not in allowed_seeds:
            raise ValueError(f'G5 pair requires scale 256 or 512, seed in {allowed_seeds} and no --probe-steps')
        return None
    if mode != 'joint_probe':
        if probe_steps is not None or amp_init_scale != 1024:
            raise ValueError('--probe-steps and nondefault --amp-init-scale require joint_probe')
        return None
    steps = 120 if probe_steps is None else probe_steps
    if not 1 <= steps <= 120:
        raise ValueError('Joint AMP probe requires between 1 and 120 attempted updates')
    if amp_init_scale not in (512, 1024):
        raise ValueError('Joint AMP probe init scale must be 512 or 1024')
    if seed != 2:
        raise ValueError('Joint AMP probe requires seed 2 to reproduce the original trajectory')
    return steps


def probe_scalar(value):
    """Represent nonfinite diagnostic scalars without invalid JSON numbers."""
    number = float(value.detach()) if isinstance(value, torch.Tensor) else float(value)
    return number if math.isfinite(number) else str(number)


@torch.no_grad()
def inspect_nonfinite_gradients(model):
    """Observe synchronized, unscaled gradients without modifying them or consuming RNG."""
    gradients = [(name, parameter.grad.detach()) for name, parameter in model.named_parameters()
                 if parameter.grad is not None]
    # One host transfer for all finite flags; no per-parameter GPU scalar reads on good steps.
    flags = (torch.stack([torch.isfinite(gradient).all() for _, gradient in gradients])
             .cpu().tolist() if gradients else [])
    bad = [(name, gradient) for (name, gradient), finite in zip(gradients, flags) if not finite]
    counts = (torch.stack([torch.stack((torch.isnan(gradient).sum(),
                                       torch.isposinf(gradient).sum(),
                                       torch.isneginf(gradient).sum()))
                           for _, gradient in bad]).cpu().tolist() if bad else [])
    entries = [dict(name=name, module=name.rpartition('.')[0], shape=list(gradient.shape),
                    nan_count=count[0], positive_inf_count=count[1], negative_inf_count=count[2])
               for (name, gradient), count in zip(bad, counts)]
    return dict(stage='after_unscale_after_ddp_before_clip',
                can_identify_first_source_or_rank=False,
                gradient_tensors=len(gradients), nonfinite_gradients=entries)


def initial_ap_matches_protocol(mode, ap):
    return mode == 'frontend_joint' or abs(ap - EXPECTED_AP) <= METRIC_TOLERANCE


def initial_metrics_match_checkpoint(actual, expected):
    from tools.evaluate_query_content_ablation import metric_vector
    return all(abs(left - right) <= METRIC_TOLERANCE
               for left, right in zip(metric_vector(actual), metric_vector(expected)))


def content_training_loss(losses, supervision):
    """Select the content-head objective without changing criterion losses or DN forward."""
    if supervision not in ('all', 'normal_only'):
        raise ValueError(f'Unsupported content supervision: {supervision}')
    return sum(value for key, value in losses.items()
               if supervision == 'all' or '_dn' not in key)


def capacity_train_steps(model, raw_model, criterion, train_loader, optimizer, scaler, ema, device,
                         diagnostics=False, g5_update=None):
    """Exercise both Adam-state creation and a subsequent update without retaining graphs."""
    set_training_mode(model, frozen=g5_update is not None)
    criterion.train()
    batches = iter(train_loader)
    module_diagnostics = []
    families = {}
    if diagnostics:
        for name, parameter in raw_model.named_parameters():
            if parameter.requires_grad:
                family = 'content_head' if name.startswith(CONTENT_PREFIX) else name.split('.')[0]
                families.setdefault(family, {})[name] = parameter
        required = {'backbone', 'encoder', 'decoder', 'refiner', 'frontend'}
        if getattr(raw_model.frontend, 'content_head', None) is not None:
            required.add('content_head')
        if getattr(raw_model, 'first_sampling_head', None) is not None:
            required.add('first_sampling_head')
        if set(families) != required:
            raise RuntimeError(f'Capacity requires native trainable modules: {sorted(required)}; '
                               f'found {sorted(families)}')
    for step in range(2):
        samples, targets = next(batches)
        samples = samples.to(device)
        targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                    for key, value in target.items()} for target in targets]
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=device.type == 'cuda'):
            outputs = model(samples, targets=targets)
        with torch.cuda.amp.autocast(enabled=False):
            losses = criterion(criterion_inputs(outputs), targets, epoch=0,
                               step=step, global_step=step)
            loss = sum(losses.values())
            require_finite(losses, 'capacity_losses')
            require_finite(loss, 'capacity_total_loss')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), .1)
        require_finite(grad_norm, 'capacity_grad_norm')
        if diagnostics:
            before, evidence = {}, {}
            ema_state = ema.module.state_dict()
            for family, parameters in families.items():
                gradients = [parameter.grad.detach().abs().max() for parameter in parameters.values()
                             if parameter.grad is not None]
                gradient_max = float(torch.stack(gradients).max()) if gradients else 0.
                if gradient_max <= 0:
                    raise RuntimeError(f'Capacity {family} has no nonzero real gradient')
                evidence[family] = dict(gradient_max_abs=gradient_max,
                                        gradient_tensors=len(gradients),
                                        trainable_tensors=len(parameters))
                before[family] = {
                    name: (parameter.detach().cpu().clone(), ema_state[name].detach().cpu().clone())
                    for name, parameter in parameters.items()}
            ema_updates_before = ema.updates
        stepped = scaled_step(scaler, optimizer, ema, model)
        del outputs, losses, loss, samples, targets
        if not stepped:
            raise RuntimeError(f'Capacity AMP skipped optimizer update {step + 1}')
        if diagnostics:
            if ema.updates != ema_updates_before + 1:
                raise RuntimeError('Capacity requires an EMA update on each optimizer update')
            for family, parameters in families.items():
                parameter_delta = ema_delta = 0.
                for name, parameter in parameters.items():
                    current = parameter.detach().cpu()
                    current_ema = ema_state[name].detach().cpu()
                    require_finite((current, current_ema), f'capacity_state.{name}')
                    previous, previous_ema = before[family][name]
                    parameter_delta = max(parameter_delta, float((current - previous).abs().max()))
                    ema_delta = max(ema_delta, float((current_ema - previous_ema).abs().max()))
                fixed = g5_update == 'frozen' and family not in ('frontend', 'content_head')
                if fixed:
                    if parameter_delta != 0 or ema_delta != 0:
                        raise RuntimeError(f'Capacity frozen {family} parameter or EMA changed')
                else:
                    if parameter_delta <= 0:
                        raise RuntimeError(f'Capacity {family} has no real parameter update')
                    if ema_delta <= 0:
                        raise RuntimeError(f'Capacity {family} has no real EMA update')
                evidence[family].update(parameter_max_abs_change=parameter_delta,
                                        ema_max_abs_change=ema_delta)
            del before
            module_diagnostics.append(evidence)
    result = dict(capacity_steps=2, optimizer_updates=2, skipped_updates=0, ema_updates=ema.updates)
    if diagnostics:
        result.update(diagnostics_passed=True, module_diagnostics=module_diagnostics)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--mode', choices=('frozen', 'paired', 'capacity', 'frontend_joint',
                                          'joint_tune', 'joint_capacity', 'joint_probe',
                                          'g5_pair', 'g5_pair_capacity'),
                        required=True)
    parser.add_argument('--g5-update', choices=('frozen', 'trainable'), default=None)
    parser.add_argument('--score-only-control', action='store_true',
                        help='train the score-only C control without a content head in G5 pair modes')
    parser.add_argument('--multi-seed-repeat', action='store_true',
                        help='run the trainable G5 repeat protocol for seed 0, 1, or 2')
    parser.add_argument('--multi-seed-epochs', type=int, choices=(3, 10, 20, 24), default=3,
                        help='fixed epoch budget for --multi-seed-repeat (default: 3)')
    parser.add_argument('--max-updates', type=int, default=300)
    parser.add_argument('--probe-steps', type=int, default=None,
                        help='joint_probe attempted updates, including skips (default: 120; max: 120)')
    parser.add_argument('--first-sampling-probe', action='store_true',
                        help='joint_probe: train only 120 attempts, preserve BN eval, evaluate/save the sampling model')
    parser.add_argument('--first-sampling-training', action='store_true',
                        help='train the sampling model with the fixed seed0/AMP256 24-epoch G5 pair protocol')
    parser.add_argument('--amp-init-scale', type=int, choices=(256, 512, 1024), default=1024,
                        help='512 is allowed for joint_probe; g5_pair modes require 256 or 512')
    parser.add_argument('--content-supervision', choices=('all', 'normal_only'), default='all')
    args = parser.parse_args()
    if args.first_sampling_training and (
            args.mode not in ('g5_pair', 'g5_pair_capacity') or args.g5_update != 'trainable'
            or not args.multi_seed_repeat or args.multi_seed_epochs != 24
            or args.seed != 0 or args.amp_init_scale != 256
            or args.score_only_control or args.first_sampling_probe):
        raise ValueError('First-sampling training requires trainable G5 pair, --multi-seed-repeat, '
                         '24 epochs, seed0 and AMP256, without score-only-control or first-sampling-probe')
    validate_training_protocol(args.mode, args.content_supervision,
                               multi_seed_repeat=args.multi_seed_repeat,
                               multi_seed_epochs=args.multi_seed_epochs)
    validate_g5_pair_options(args.mode, args.g5_update, args.seed, args.score_only_control,
                             args.multi_seed_repeat)
    args.probe_steps = validate_amp_probe_options(args.mode, args.probe_steps,
                                                 args.amp_init_scale, args.seed,
                                                 args.multi_seed_repeat, args.first_sampling_probe)
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.optim.ema import ModelEMA
    from src.solver.det_engine import evaluate
    import yaml

    if args.max_updates <= 0 or args.max_updates > 300:
        raise ValueError('Frozen probe budget must be between 1 and 300 updates')
    dist_utils.setup_distributed(seed=args.seed)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Query-content protocol requires exactly 8 GPU processes')
    rank = dist_utils.get_rank()
    device = torch.device('cuda', int(os.environ.get('LOCAL_RANK', rank)))
    frozen = args.mode == 'frozen'
    capacity = args.mode in ('capacity', 'joint_capacity', 'g5_pair_capacity')
    frontend_joint = args.mode == 'frontend_joint'
    probe = args.mode == 'joint_probe'
    pair = args.mode in ('g5_pair', 'g5_pair_capacity')
    joint = args.mode in ('joint_tune', 'joint_capacity', 'joint_probe') or pair
    pair_info = (dict(g5_update=args.g5_update, bn_policy='eval_both',
                      gradient_scope='native_all_parameters') if pair else {})
    if args.score_only_control:
        pair_info.update(score_only_control=True, content_head_lr=None)
    if args.multi_seed_repeat:
        pair_info.update(multi_seed_repeat=True, training_seed=args.seed,
                         planned_epochs=args.multi_seed_epochs)
        if args.multi_seed_epochs in (10, 20, 24):
            # Avoid scale growth within this budget; overflow can still require backoff.
            pair_info['amp_growth_interval'] = 404 * args.multi_seed_epochs + 1
    model_init_seed = args.seed if frontend_joint or joint else 0
    output = Path(args.output_dir)
    main_process = dist_utils.is_main_process()
    if main_process:
        output.mkdir(parents=True, exist_ok=False)
    torch.distributed.barrier()
    cfg = YAMLConfig(args.config)
    epochs = cfg.yaml_cfg['epochs']
    total_batch_size = cfg.yaml_cfg['train_dataloader']['total_batch_size']
    validate_training_protocol(args.mode, args.content_supervision, epochs, total_batch_size,
                               args.multi_seed_repeat, args.multi_seed_epochs)
    if cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] != 0:
        raise ValueError('DDF must remain off')
    if cfg.yaml_cfg['clip_max_norm'] != 0.1:
        raise ValueError('Expected gradient clipping at 0.1')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(model_init_seed)
        raw_model = cfg.model
    if args.first_sampling_probe or args.first_sampling_training:
        if (getattr(raw_model, 'first_sampling_head', None) is None
                or not getattr(raw_model, 'first_sampling_enabled', False)
                or raw_model.first_sampling_head.max_pixels != 2.
                or getattr(raw_model.frontend, 'content_head', None) is not None):
            raise ValueError('First-sampling requires enabled sampling head with max_pixels=2 and no content head')
        pair_info.update(first_sampling=True, first_sampling_max_pixels=2.,
                         gradient_scope='native_all_parameters',
                         content_head_lr=None, first_sampling_head_lr=1e-3)
        if args.first_sampling_probe:
            pair_info.update(first_sampling_probe=True, bn_policy='eval')
        else:
            pair_info.update(first_sampling_training=True, metrics_component='ema.module',
                             saved_components=['model', 'ema.module'])
    if pair:
        pair_info['content_attention'] = bool(getattr(raw_model.frontend, 'content_attention', False))
        pair_info['content_attention_value_source'] = getattr(raw_model.frontend, 'content_attention_value_source', 'evidence')
        pair_info['content_attention_fixed_mass'] = getattr(raw_model.frontend, 'content_attention_fixed_mass', None)
        pair_info['content_spatial_mode'] = getattr(raw_model.frontend, 'content_spatial_mode', 'none')
        pair_info['content_spatial_residual'] = getattr(raw_model.frontend, 'content_spatial_residual', False)
    if joint:
        provenance = load_joint_checkpoint(raw_model, args.checkpoint)
    else:
        provenance = (load_g5_checkpoint(raw_model, args.checkpoint) if frontend_joint
                      else load_c_checkpoint(raw_model, args.checkpoint))
    raw_model.to(device)
    if cfg.yaml_cfg.get('sync_bn', False):
        raw_model = nn.SyncBatchNorm.convert_sync_batchnorm(raw_model)
    if frozen:
        freeze_c_model(raw_model)
    elif frontend_joint:
        freeze_g5_model(raw_model)
    frozen_state = ({key: value.detach().cpu().clone()
                     for key, value in raw_model.state_dict().items()
                     if not key.startswith(CONTENT_PREFIX)} if frozen and main_process else {})
    frozen_g5_state = snapshot_frozen_g5(raw_model) if frontend_joint and main_process else {}
    criterion = cfg.criterion.to(device)
    guard_raw_losses(getattr(criterion, 'base_criterion', criterion))
    postprocessor = cfg.postprocessor.to(device)
    train_loader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
    val_loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    training_scale = None
    if capacity:
        scales = train_loader.collate_fn.scales
        if not scales or max(scales) != 800:
            raise ValueError('Capacity check requires a configured maximum training scale of 800')
        training_scale = max(scales)
        train_loader.collate_fn.scales = [training_scale]
    for loader, offset in ((train_loader, 0), (val_loader, 100000)):
        loader.generator = torch.Generator().manual_seed(args.seed + offset + rank)
        if isinstance(loader.sampler, torch.utils.data.RandomSampler):
            loader.sampler.generator = loader.generator
        if isinstance(loader.sampler, torch.utils.data.DistributedSampler):
            loader.sampler.seed = args.seed + offset
    if len(train_loader.dataset) != 6471 or len(val_loader.dataset) != 548:
        raise ValueError('Expected fixed 6471 train / 548 val split')
    if pair and len(train_loader) != 404:
        raise ValueError('G5 pair requires exactly 404 batches per epoch')
    if pair:
        has_content_head = getattr(raw_model.frontend, 'content_head', None) is not None
        if args.score_only_control and (has_content_head or
                                       getattr(raw_model, 'first_sampling_head', None) is not None):
            raise ValueError('Score-only C control requires a model without a content or first-sampling head')
        if not (args.score_only_control or args.first_sampling_training) and not has_content_head:
            raise ValueError('G5 pair requires the trained content model in both groups')
    groups = (pair_optimizer_groups(raw_model, args.g5_update) if pair
              else query_optimizer_groups(raw_model))
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.999))
    scaler_options = ({'growth_interval': pair_info['amp_growth_interval']}
                      if 'amp_growth_interval' in pair_info else {})
    scaler = torch.cuda.amp.GradScaler(init_scale=args.amp_init_scale, **scaler_options)
    ema = (_NoEMA() if frozen else FrontendOnlyEMA(raw_model, decay=.999, warmups=0)
           if frontend_joint else PairEMA(raw_model, optimizer) if pair
           else ModelEMA(raw_model, decay=0.999, warmups=0))
    pair_reference = snapshot_pair_state(raw_model, ema) if pair else None
    model = dist_utils.warp_model(raw_model, find_unused_parameters=True)
    if main_process:
        if not capacity:
            (output / 'effective_config.yml').write_text(yaml.safe_dump(cfg.yaml_cfg, sort_keys=False))
        write_json(output / 'provenance.json', dict(checkpoint=str(Path(args.checkpoint).resolve()),
                   checkpoint_load=provenance, seed=args.seed, mode=args.mode, world_size=8,
                   content_supervision=args.content_supervision,
                   total_batch_size=total_batch_size, per_gpu_batch_size=total_batch_size // 8,
                   training_scale=training_scale, capacity_steps=2 if capacity else None,
                   source=str(ROOT), model_init_seed=model_init_seed, epochs=None if frozen else epochs,
                   max_updates=args.max_updates if frozen else None, ema_decay=None if frozen else .999,
                   ema_warmups=0,
                   backbone_lr=0 if frontend_joint or (pair and args.g5_update == 'frozen') else 1e-5,
                   g5_lr=0 if frontend_joint or (pair and args.g5_update == 'frozen') else 2.5e-5,
                   frontend_lr=1e-3,
                   weight_decay=1.25e-4, norm_weight_decay=0,
                   amp_init_scale=args.amp_init_scale, fixed_lr=True, criterion_fp32=True,
                   expected_initial_ap=(provenance['expected_metrics']['coco_eval_bbox'][0]
                                        if joint else None if frontend_joint else EXPECTED_AP),
                   expected_initial_metrics=provenance['expected_metrics'] if joint else None,
                   initial_metric_tolerance=METRIC_TOLERANCE if joint else None,
                   initial_ap_tolerance=None if frontend_joint else METRIC_TOLERANCE,
                   frozen_g5=frontend_joint or (pair and args.g5_update == 'frozen'),
                   detector_trainable=not (frozen or frontend_joint or
                                            (pair and args.g5_update == 'frozen')),
                   detector_trainability='native_configuration' if joint else None,
                   frontend_initialization=('trained_ema' if joint else 'scratch'
                                            if frontend_joint else 'C_checkpoint'),
                   ema_scope='frontend' if frontend_joint else 'none' if frozen else 'full_model',
                   **{'content_head_lr': 1e-3, **pair_info},
                   **(dict(diagnostic_only=True, comparison_variable='first_stride8_sampling'
                           if args.first_sampling_probe else 'amp_init_scale',
                           reference_training_mode='joint_tune', probe_steps=args.probe_steps,
                           probe_budget='attempted_updates_in_epoch_0',
                           save_trained_checkpoint=args.first_sampling_probe,
                           validate_after_probe=args.first_sampling_probe,
                           gradient_observation='after_unscale_after_ddp_before_clip',
                           can_identify_first_source_or_rank=False) if probe else {})))
    if capacity:
        capacity_info = dict(mode=args.mode, world_size=8, total_batch_size=total_batch_size,
                             content_supervision=args.content_supervision,
                             per_gpu_batch_size=total_batch_size // 8, training_scale=training_scale,
                             **(dict(amp_init_scale=args.amp_init_scale, **pair_info) if pair else {}))
        if main_process:
            write_json(output / 'status.json', dict(status='running', **capacity_info))
        train_loader.set_epoch(0)
        if hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(0)
        torch.cuda.reset_peak_memory_stats(device)
        try:
            result = capacity_train_steps(model, raw_model, criterion, train_loader,
                                          optimizer, scaler, ema, device, diagnostics=joint,
                                          **(dict(g5_update=args.g5_update) if pair else {}))
            if pair:
                result.update(check_pair_state(raw_model, ema, pair_reference, args.g5_update))
            torch.cuda.synchronize(device)
            rank_results = dist_utils.all_gather(result)
            counts = ('capacity_steps', 'optimizer_updates', 'skipped_updates', 'ema_updates')
            if any(any(value[key] != result[key] for key in counts) for value in rank_results):
                raise RuntimeError(f'Capacity update counts differ across ranks: {rank_results}')
            if joint:
                if not all(value.get('diagnostics_passed') for value in rank_results):
                    raise RuntimeError('Joint capacity module diagnostics failed on a rank')
                result['module_diagnostics_by_rank'] = [value['module_diagnostics']
                                                        for value in rank_results]
            peaks = dist_utils.all_gather(torch.cuda.max_memory_allocated(device) / 1024**2)
            if main_process:
                write_json(output / 'status.json', dict(status='completed', **capacity_info,
                           **result, peak_allocated_mib=max(peaks), peak_allocated_mib_by_rank=peaks))
        except Exception as error:
            if main_process:
                write_json(output / 'status.json', dict(status='failed', **capacity_info,
                           reason=f'{type(error).__name__}: {error}'))
            # Failed ranks must not wait at cleanup's barrier while peers are in backward.
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()
            raise
        dist_utils.cleanup()
        return
    evaluator = cfg.evaluator

    def validate(epoch):
        stats, _ = evaluate(raw_model if frozen else ema.module, criterion, postprocessor,
                            val_loader, evaluator, device, epoch=epoch, use_wandb=False)
        return stats

    initial = validate(-1)
    initial_ap = initial['coco_eval_bbox'][0]
    initial_matches = (initial_metrics_match_checkpoint(initial, provenance['expected_metrics'])
                       if joint else initial_ap_matches_protocol(args.mode, initial_ap))
    mismatch_reason = 'initial_metrics_mismatch' if joint else 'initial_ap_mismatch'
    if main_process:
        write_json(output / 'initial_metrics.json', initial)
        write_json(output / 'status.json', dict(status='training' if initial_matches else 'failed',
                   mode=args.mode, completed_epochs=0, optimizer_updates=0, initial_ap=initial_ap,
                   content_supervision=args.content_supervision,
                   total_batch_size=total_batch_size, per_gpu_batch_size=total_batch_size // 8,
                   **(dict(amp_init_scale=args.amp_init_scale, **pair_info) if pair or args.first_sampling_probe else {}),
                   reason=None if initial_matches else mismatch_reason))
    if not initial_matches:
        if joint:
            raise RuntimeError('Initial twelve COCO metrics differ from the own trained checkpoint '
                               f'by more than {METRIC_TOLERANCE}')
        raise RuntimeError(f'Initial AP {initial_ap} differs from archived C {EXPECTED_AP}')
    total_actual = total_skipped = attempts = 0
    probe_skips = []
    training_start = time.monotonic()
    best_ap = float('-inf')
    epoch = 0
    while frozen or epoch < epochs:
        start = time.monotonic()
        train_loader.set_epoch(epoch)
        if hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)
        set_training_mode(model, frozen or frontend_joint or pair or args.first_sampling_probe)
        criterion.train()
        actual = skipped = batches = 0
        loss_sums = {}
        for step, (samples, targets) in enumerate(train_loader):
            if frozen and (total_actual >= args.max_updates or attempts >= 600):
                break
            if probe or pair:
                # Record IDs while targets are still on the CPU, before the original transfers.
                image_ids = [int(target['image_id']) for target in targets]
                scale_before = scaler.get_scale()
            samples = samples.to(device)
            targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                        for key, value in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                outputs = model(samples, targets=targets)
            with torch.cuda.amp.autocast(enabled=False):
                losses = criterion(criterion_inputs(outputs), targets, epoch=epoch,
                                   step=step, global_step=attempts)
                original_total_loss = sum(losses.values()).detach()
                loss = content_training_loss(losses, args.content_supervision)
                require_finite(loss, 'total_loss')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if probe or pair:
                gradient_diagnostic = inspect_nonfinite_gradients(raw_model)
            grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), .1)
            stepped = scaled_step(scaler, optimizer, ema, model)
            actual += int(stepped)
            skipped += int(not stepped)
            total_actual += int(stepped)
            total_skipped += int(not stepped)
            attempts += 1
            batches += 1
            for key, value in losses.items():
                loss_sums[key] = loss_sums.get(key, 0.0) + value.detach()
            if probe or pair:
                record = dict(rank=rank, epoch=epoch, step=step, attempt=attempts,
                              image_ids=image_ids, input_hw=list(samples.shape[-2:]),
                              loss=probe_scalar(loss), original_total_loss=probe_scalar(original_total_loss),
                              grad_norm=probe_scalar(grad_norm), amp_scale_before=scale_before,
                              amp_scale_after=scaler.get_scale(), optimizer_updated=stepped,
                              optimizer_updates=total_actual, skipped_updates=total_skipped,
                              ema_updates=ema.updates, **gradient_diagnostic)
                trace_name = f'pair_trace_rank{rank}.jsonl' if pair else f'amp_probe_rank{rank}.jsonl'
                with (output / trace_name).open('a') as handle:
                    handle.write(json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n')
                if not stepped:
                    probe_skips.append(record)
                if (main_process and (probe or step % 50 == 0)) or gradient_diagnostic['nonfinite_gradients']:
                    print(json.dumps(record, allow_nan=False, separators=(',', ':')), flush=True)
            elif step % 50 == 0 and main_process:
                print(json.dumps(dict(epoch=epoch, step=step, loss=float(loss.detach()),
                      original_total_loss=float(original_total_loss),
                      content_supervision=args.content_supervision,
                      grad_norm=float(grad_norm), amp_scale=scaler.get_scale(),
                      optimizer_updated=stepped, optimizer_updates=total_actual)), flush=True)
            del outputs, losses, loss, original_total_loss
            if probe and attempts >= args.probe_steps:
                break
        counts = dist_utils.all_gather((total_actual, total_skipped, attempts))
        if len(set(counts)) != 1:
            raise RuntimeError(f'Optimizer update counts differ across ranks: {counts}')
        if pair and (batches != 404 or attempts != 404 * (epoch + 1) or ema.updates != total_actual):
            raise RuntimeError('G5 pair requires 404 attempts per epoch and one EMA update per optimizer update')
        if probe:
            if attempts != args.probe_steps or epoch != 0:
                raise RuntimeError('AMP probe did not complete its attempted-update budget in epoch 0')
            summary = dict(rank=rank, attempted_updates=attempts, optimizer_updates=total_actual,
                           skipped_updates=total_skipped, ema_updates=ema.updates,
                           amp_init_scale=args.amp_init_scale, amp_final_scale=scaler.get_scale(),
                           skipped_step_events=probe_skips)
            rank_summaries = dist_utils.all_gather(summary)
            if any(value['ema_updates'] != total_actual for value in rank_summaries):
                raise RuntimeError('AMP probe EMA updates differ from actual optimizer updates')
            final_metrics = validate(epoch) if args.first_sampling_probe else None
            if main_process:
                if args.first_sampling_probe:
                    state = dict(model=raw_model.state_dict(), ema=ema.state_dict(),
                                 optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                                 epoch=epoch, last_epoch=epoch, completed_epochs=0, args=vars(args),
                                 attempted_updates=attempts, optimizer_updates=total_actual,
                                 skipped_updates=total_skipped, ema_updates=ema.updates,
                                 initial_metrics=initial, metrics=final_metrics,
                                 metrics_component='ema.module', saved_components=['model', 'ema.module'],
                                 **pair_info)
                    torch.save(state, output / 'last.pth')
                    with (output / 'metrics.jsonl').open('a') as handle:
                        handle.write(json.dumps(dict(mode=args.mode, epoch=epoch, completed_epochs=0,
                            attempted_updates=attempts, optimizer_updates=total_actual,
                            skipped_updates=total_skipped, ema_updates=ema.updates,
                            metrics=final_metrics, metrics_component='ema.module', **pair_info),
                            allow_nan=False) + '\n')
                write_json(output / 'status.json', dict(
                    status='completed', mode=args.mode, diagnostic_only=True, completed_epochs=0,
                    content_supervision=args.content_supervision, total_batch_size=total_batch_size,
                    per_gpu_batch_size=total_batch_size // 8, initial_ap=initial_ap,
                    initial_metrics=initial, attempted_updates=attempts, optimizer_updates=total_actual,
                    skipped_updates=total_skipped, ema_updates=ema.updates,
                    amp_init_scale=args.amp_init_scale, amp_final_scale=scaler.get_scale(),
                    rank_summaries=rank_summaries, transient_weights_discarded=not args.first_sampling_probe,
                    saved_trained_checkpoint=args.first_sampling_probe,
                    validated_after_probe=args.first_sampling_probe,
                    **(dict(metrics=final_metrics, metrics_component='ema.module',
                            saved_components=['model', 'ema.module'], **pair_info) if args.first_sampling_probe else {}),
                    elapsed_seconds=time.monotonic() - training_start))
            # Exit before the epoch validation and checkpoint-saving path.
            dist_utils.cleanup()
            return
        if not frozen and actual == 0:
            raise RuntimeError('Paired epoch produced no effective optimizer updates')
        done = total_actual >= args.max_updates if frozen else epoch + 1 == epochs
        exhausted = frozen and attempts >= 600 and not done
        # Frozen experiment performs its final full validation only once.
        if frozen and not (done or exhausted):
            epoch += 1
            continue
        stats = validate(epoch)
        ap = stats['coco_eval_bbox'][0]
        improved = ap > best_ap
        best_ap = max(best_ap, ap)
        extra = (dict(frozen_g5_unchanged=None, detector_trainability='native_configuration',
                      checkpoint_load=provenance, ema_scope='full_model') if joint else {})
        if pair:
            extra.update(pair_info, amp_init_scale=args.amp_init_scale,
                         **check_pair_state(raw_model, ema, pair_reference, args.g5_update))
        if frontend_joint:
            unchanged = True
            if main_process:
                try:
                    assert_frozen_g5_unchanged(raw_model, ema, frozen_g5_state)
                except RuntimeError as error:
                    print(str(error), flush=True)
                    unchanged = False
            flag = torch.tensor([int(unchanged)], device=device)
            torch.distributed.broadcast(flag, src=0)
            if not flag.item():
                raise RuntimeError('Frozen G5 model or EMA parameters or buffers changed')
            extra['frozen_g5_unchanged'] = True
        if frozen:
            # Every existing C parameter and buffer must be bitwise unchanged.
            unchanged = all(torch.equal(raw_model.state_dict()[key].detach().cpu(), value)
                            for key, value in frozen_state.items()) if main_process else True
            flag = torch.tensor([int(unchanged)], device=device)
            torch.distributed.broadcast(flag, src=0)
            if not flag.item():
                raise RuntimeError('Frozen C parameters or buffers changed')
            enabled = raw_model.frontend.content_enabled
            raw_model.frontend.content_enabled = False
            try:
                disabled = validate(epoch)
            finally:
                raw_model.frontend.content_enabled = enabled
            deviations = [abs(a-b) for a, b in zip(initial['coco_eval_bbox'], disabled['coco_eval_bbox'])]
            if len(deviations) != 12:
                raise ValueError('Expected all 12 COCO bbox metrics')
            extra = dict(disabled_metrics=disabled, disabled_max_metric_deviation=max(deviations))
        averages = dist_utils.reduce_dict({key: value / batches for key, value in loss_sums.items()})
        record = dict(mode=args.mode, epoch=epoch, completed_epochs=epoch+1, metrics=stats,
                      content_supervision=args.content_supervision,
                      initial_ap=initial_ap, best_ap=best_ap,
                      actual_updates=total_actual if frozen else actual,
                      skipped_updates=total_skipped if frozen else skipped,
                      total_actual_updates=total_actual,
                      total_skipped_updates=total_skipped, attempted_updates=attempts,
                      ema_updates=ema.updates,
                      elapsed_seconds=time.monotonic()-(training_start if frozen else start),
                      **extra, **{f'loss/{key}': float(value) for key, value in averages.items()})
        if main_process:
            state = dict(model=raw_model.state_dict(), optimizer=optimizer.state_dict(),
                         scaler=scaler.state_dict(), epoch=epoch, last_epoch=epoch,
                         completed_epochs=epoch+1, optimizer_updates=total_actual, args=vars(args),
                         initial_metrics=initial, metrics=stats, **extra)
            if pair:
                state['ema_updates'] = ema.updates
            if not frozen:
                state['ema'] = ema.state_dict()
            torch.save(state, output / 'last.pth')
            if not frozen and improved:
                torch.save(state, output / 'best.pth')
            with (output / 'metrics.jsonl').open('a') as handle:
                handle.write(json.dumps(record, allow_nan=False) + '\n')
            status = 'failed' if exhausted else 'completed' if done else 'training'
            write_json(output / 'status.json', dict(status=status, mode=args.mode,
                       content_supervision=args.content_supervision,
                       total_batch_size=total_batch_size, per_gpu_batch_size=total_batch_size // 8,
                       completed_epochs=epoch+1, optimizer_updates=total_actual,
                       skipped_updates=total_skipped, attempted_updates=attempts,
                       initial_ap=initial_ap, best_ap=best_ap, metrics=stats,
                       reason='attempt_limit_exceeded' if exhausted else None, **extra,
                       **(dict(ema_updates=ema.updates) if pair else {})))
            print(json.dumps(record, allow_nan=False), flush=True)
        if exhausted:
            raise RuntimeError('Frozen probe did not reach target within 600 attempted updates')
        if done:
            break
        epoch += 1
    dist_utils.cleanup()


if __name__ == '__main__':
    main()
