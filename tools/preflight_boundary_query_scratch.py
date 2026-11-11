#!/usr/bin/env python3
"""Check paired scratch initialization and three warmup training steps on real images."""

import argparse
import gc
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from preflight_boundary_query import compare_predictions, gradient_norm, require, write_report
from train_boundary_query import criterion_inputs, guard_raw_losses, require_finite


def build_seeded_model(cfg, device=None):
    cpu_before = torch.get_rng_state().clone()
    cuda_before = (torch.cuda.get_rng_state(device).clone()
                   if device is not None and device.type == 'cuda' else None)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = cfg.model
    cpu_unchanged = torch.equal(cpu_before, torch.get_rng_state())
    require(cpu_unchanged, 'Model construction consumed the external CPU torch RNG')
    cuda_unchanged = None
    if cuda_before is not None:
        cuda_unchanged = torch.equal(cuda_before, torch.cuda.get_rng_state(device))
        require(cuda_unchanged, 'CPU model construction changed the active CUDA RNG')
    return model, {'cpu_rng_unchanged': cpu_unchanged, 'cuda_rng_unchanged': cuda_unchanged}


def compare_initial_states(model, control, expected_shared=1263):
    actual, expected = model.state_dict(), control.state_dict()
    new_keys = {key for key in actual if key.startswith('frontend.')}
    require(bool(new_keys), 'Experimental model must contain a frontend')
    require(set(actual) - new_keys == set(expected), 'Non-frontend state keys differ between models')
    require(len(expected) == expected_shared,
            f'Expected {expected_shared} shared G5 tensors, found {len(expected)}')
    for key, value in expected.items():
        require(actual[key].shape == value.shape and actual[key].dtype == value.dtype
                and torch.equal(actual[key], value), f'Initial shared tensor differs: {key}')
    return {'shared_tensors': len(expected), 'frontend_tensors': len(new_keys),
            'all_shared_tensors_exactly_equal': True}


def check_backbone_pretraining(model, path):
    pretrained = torch.load(path, map_location='cpu')
    actual = model.backbone.state_dict()
    for key, value in actual.items():
        require(key in pretrained, f'Pretrained backbone is missing {key}')
        source = pretrained[key]
        require(source.shape == value.shape and source.dtype == value.dtype
                and torch.equal(source, value), f'Pretrained backbone tensor differs: {key}')
    return {'path': str(path), 'verified_tensors': len(actual),
            'checkpoint_only_tensors': len(set(pretrained) - set(actual)),
            'all_backbone_tensors_exactly_equal': True}


def compare_config_pair(experimental, control):
    allowed = {'__include__', 'model', 'criterion', 'DFINEBoundaryQuery',
               'BoundaryQueryCriterion', 'output_dir'}
    shared_a = {key: value for key, value in experimental.items() if key not in allowed}
    shared_b = {key: value for key, value in control.items() if key not in allowed}
    require(shared_a == shared_b, 'Paired configs differ outside model/frontend/criterion/output_dir')
    require(experimental['model'] == 'DFINEBoundaryQuery'
            and control['model'] == 'DFINEAllLayerStrip', 'Unexpected paired model types')
    require(experimental['criterion'] == 'BoundaryQueryCriterion'
            and control['criterion'] == 'DFINECriterion', 'Unexpected paired criterion types')
    require(experimental['BoundaryQueryCriterion']['base_criterion'] == 'DFINECriterion',
            'Boundary criterion must wrap the same original detection criterion')
    original = control['DFINEAllLayerStrip']
    extended = experimental['DFINEBoundaryQuery']
    for key, value in original.items():
        require(extended.get(key) == value, f'Shared G5 model setting differs: {key}')
    require(all(key.startswith('query_') for key in set(extended) - set(original)),
            'Experimental model has an unexpected non-query setting')
    return sorted(key for key in allowed if experimental.get(key) != control.get(key))


def validate_protocol(config):
    train = config['train_dataloader']
    policy = train['dataset']['transforms']['policy']
    require(config['epochs'] == 80, 'Scratch protocol requires 80 epochs')
    require(policy['name'] == 'stop_epoch' and policy['epoch'] == 72,
            'Strong augmentation must stop at epoch 72')
    require(train['collate_fn']['stop_epoch'] == 72, 'Multiscale must stop at epoch 72')
    require(config['lr_warmup_scheduler']['warmup_duration'] == 500,
            'Scratch protocol requires 500 warmup steps')
    require(config['optimizer']['type'] == 'AdamW' and config['optimizer']['lr'] == 2.5e-4,
            'Use the original scratch AdamW learning rate, not continuation LR groups')
    require(config['DFINECriterion']['weight_dict']['loss_ddf'] == 0, 'DDF must be disabled')
    require(config['DFINETransformer']['num_queries'] == 300
            and config['DFINETransformer']['num_layers'] == 6, 'Expected 300 queries and six decoder layers')
    require(not config.get('resume') and not config.get('tuning'),
            'Scratch configs must not resume or tune a detector checkpoint')
    backbone = config['HGNetv2']
    require(backbone['pretrained'] is True, 'Scratch protocol requires pretrained HGNetV2')
    directory = backbone['local_model_dir']
    require(Path(directory).is_absolute() and directory.endswith('/'),
            'HGNetV2 local_model_dir must be absolute with its required trailing slash')
    path = Path(directory) / f'PPHGNetV2_{backbone["name"]}_stage1.pth'
    require(path.is_file(), f'Local backbone checkpoint is unavailable: {path}')
    return path


def frontend_heads(frontend, require_selection_only=False):
    selection_only = bool(getattr(frontend, 'selection_only', False))
    require(not require_selection_only or selection_only, 'This preflight requires selection-only mode')
    scoring_heads = ('exists_head', 'representative_head', 'relation_head')
    construction_heads = ('delta_content_head', 'delta_box_head')
    if selection_only:
        for name in construction_heads:
            require(getattr(frontend, name, None) is None, f'Selection-only mode must omit {name}')
        require(not any(name.startswith(tuple(head + '.' for head in construction_heads))
                        for name, _ in frontend.named_parameters()),
                'Selection-only mode must not retain construction parameters')
    return selection_only, scoring_heads if selection_only else construction_heads + scoring_heads


def check_original_selection_mode(config, model=None, required=False):
    configured = bool(config.get('query_force_original_selection', False))
    require(not required or configured, 'This preflight requires an original-selection config')
    require(not configured or config.get('query_selection_only', False),
            'Original selection requires a selection-only config')
    if model is not None:
        actual = bool(getattr(model, 'query_force_original_selection', False))
        require(actual == configured, 'Model original-selection flag differs from the configured mode')
        if actual:
            frontend_heads(model.frontend, require_selection_only=True)
    return configured


def check_selection_only_output(frontend, output):
    frontend_heads(frontend, require_selection_only=True)
    pool = output['pool']
    selected = pool['selected_local']
    require('coarse_unact' in pool, 'Selection-only verification requires original coarse_unact values')
    for delta, result in (('delta_content', 'content'), ('delta_box', 'boxes_unact')):
        require(pool[delta].shape == output[result].shape and bool((pool[delta] == 0).all()),
                f'Selection-only {delta} must be an exact zero tensor of the selected output shape')
    for name, source in (('content', pool['memory']), ('boxes_unact', pool['coarse_unact'])):
        expected = source.gather(1, selected[..., None].expand(-1, -1, source.shape[-1]))
        require(output[name].dtype == expected.dtype and torch.equal(output[name], expected),
                f'Selection-only {name} differs from its original selected values')
        require(not output[name].requires_grad, f'Selection-only {name} must be detached')
    return {'construction_parameters': 0, 'delta_content_max_absolute': 0.0,
            'delta_box_max_absolute': 0.0, 'content_exact': True, 'references_exact': True,
            'content_detached': True, 'references_detached': True}


@torch.no_grad()
def check_original_selection_output(frontend, inputs, output):
    frontend_heads(frontend, require_selection_only=True)
    memory, logits = inputs[:2]
    pool, selected = output['pool'], output['pool']['selected_local']
    first300 = torch.arange(300, device=selected.device)[None].expand(logits.shape[0], -1)
    require(torch.equal(selected, first300), 'Original selection requires selected_local to be the first 300')
    original_ids = logits.amax(-1).topk(300, dim=1).indices
    require(torch.equal(pool['ids'].gather(1, selected), original_ids),
            'Selected candidate IDs differ from the input original Top300')
    for key, source in (('content', memory), ('enc_logits', logits)):
        expected = source.gather(1, original_ids[..., None].expand(-1, -1, source.shape[-1]))
        require(output[key].dtype == expected.dtype and torch.equal(output[key], expected),
                f'Original selection {key} differs from the original Top300 values')
    expected_boxes = pool['coarse_unact'][:, :300].sigmoid()
    require(output['enc_boxes'].dtype == expected_boxes.dtype
            and torch.equal(output['enc_boxes'], expected_boxes),
            'Original selection enc_boxes differs from the original Top300 coarse boxes')
    return {'passed': True, 'original_top300_exact': True, 'selected_local_first300': True,
            'content_exact': True, 'encoder_logits_exact': True, 'encoder_boxes_exact': True}


def run(args, report):
    from src.core import YAMLConfig

    device = torch.device(args.device)
    if device.type == 'cuda':
        device = torch.device('cuda', device.index if device.index is not None else 0)
        torch.cuda.set_device(device)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    cfg, control_cfg = YAMLConfig(args.config), YAMLConfig(args.control_config)
    configured_selection_only = cfg.yaml_cfg['DFINEBoundaryQuery'].get('query_selection_only', False)
    report['selection_only'] = bool(configured_selection_only)
    require(not args.require_selection_only or configured_selection_only,
            'This preflight requires a selection-only config')
    report['original_selection'] = check_original_selection_mode(
        cfg.yaml_cfg['DFINEBoundaryQuery'], required=args.require_original_selection)
    report['allowed_config_differences'] = compare_config_pair(cfg.yaml_cfg, control_cfg.yaml_cfg)
    backbone_path = validate_protocol(cfg.yaml_cfg)
    require(validate_protocol(control_cfg.yaml_cfg) == backbone_path, 'Backbone checkpoint paths differ')
    report['protocol'] = {'epochs': 80, 'stop_epoch': 72, 'warmup_steps': 500, 'ddf_weight': 0,
                          'model_init_seed': 0, 'detector_checkpoint_loaded': False}
    model, report['experimental_initialization_rng'] = build_seeded_model(cfg, device)
    control, report['control_initialization_rng'] = build_seeded_model(control_cfg, device)
    report['initial_state'] = compare_initial_states(model, control)
    report['backbone_pretraining'] = check_backbone_pretraining(model, backbone_path)
    for current in (model, control):
        require(current.decoder.num_queries == 300 and len(current.refiner.heads) == 6,
                'Each model must retain 300 decoder queries and all six G5 strip heads')
    require(model.frontend.pool_size == 1200, 'Scratch frontend must retain its 1200-candidate pool')
    selection_only, head_names = frontend_heads(model.frontend, args.require_selection_only)
    require(selection_only == configured_selection_only, 'Frontend mode differs from the configured mode')
    report['selection_only'] = selection_only
    original_selection = check_original_selection_mode(
        cfg.yaml_cfg['DFINEBoundaryQuery'], model, required=args.require_original_selection)
    for name in head_names:
        require(all(bool((parameter == 0).all()) for parameter in getattr(model.frontend, name)[-1].parameters()),
                f'{name} output layer must initialize to zero')
    report['zero_initialized_heads'] = list(head_names)

    cfg.yaml_cfg['train_dataloader'].update(total_batch_size=4, num_workers=0,
                                           shuffle=False, drop_last=True)
    loader = cfg.train_dataloader
    loader.set_epoch(0)
    samples, targets = next(iter(loader))
    require(samples.shape[0] == 4, 'Preflight requires the first four real training images')
    samples = samples.to(device)
    targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in target.items()} for target in targets]
    report['batch_shape'] = list(samples.shape)
    report['gt_counts'] = [len(target['labels']) for target in targets]
    report['image_ids'] = [int(target['image_id'].item()) for target in targets]
    model.to(device).eval()
    control.to(device).eval()
    image = F.interpolate(samples[:1], size=(640, 640), mode='bilinear', align_corners=False)
    report['initial_frontend_output_max_absolute'] = {}

    def check_zero_outputs(_module, _inputs, output):
        for key in ('delta_content', 'delta_box', 'exists_logits',
                    'representative_logits', 'relation_logits'):
            value = output['pool'][key]
            require(bool((value == 0).all()), f'Initial frontend output is not zero: {key}')
            report['initial_frontend_output_max_absolute'][key] = float(value.abs().max())
        if selection_only:
            report['initial_selection_only_passthrough'] = check_selection_only_output(_module, output)
        if original_selection:
            report['initial_original_selection'] = check_original_selection_output(_module, _inputs, output)

    with torch.no_grad():
        expected = control(image)
        hook = model.frontend.register_forward_hook(check_zero_outputs)
        try:
            actual = model(image)
        finally:
            hook.remove()
        require(not original_selection or 'initial_original_selection' in report,
                'Original-selection frontend hook did not execute')
        report['initial_max_absolute_error'] = compare_predictions(actual, expected)
        with_targets = model(image, targets=targets[:1])
        changed = dict(targets[0])
        changed['boxes'] = torch.zeros_like(changed['boxes'])
        changed['labels'] = (changed['labels'] + 1) % model.decoder.num_classes
        with_changed_targets = model(image, targets=[changed])
        report['eval_targets_max_absolute_error'] = {
            'provided': compare_predictions(with_targets, actual),
            'changed': compare_predictions(with_changed_targets, actual),
        }
    report['initialization_passed'] = True
    del expected, actual, with_targets, with_changed_targets, changed, image, control, control_cfg, current
    gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    if args.init_only:
        report.update({'pass': True, 'scope': 'initialization_only'})
        return

    criterion = cfg.criterion.to(device).train()
    guard_raw_losses(criterion.base_criterion)
    model.train()
    optimizer = cfg.optimizer
    require(isinstance(optimizer, torch.optim.AdamW), 'Expected configured AdamW optimizer')
    configured = [parameter for group in optimizer.param_groups for parameter in group['params']]
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    require(len(configured) == len(trainable) and {id(p) for p in configured} == {id(p) for p in trainable},
            'Configured optimizer must cover every trainable parameter exactly once')
    report['optimizer_groups'] = [{'base_lr': group['lr'], 'weight_decay': group['weight_decay'],
                                   'parameters': sum(p.numel() for p in group['params'])}
                                  for group in optimizer.param_groups]
    del configured, trainable
    warmup = cfg.lr_warmup_scheduler
    require(warmup is not None and warmup.warmup_duration == 500, 'Expected the actual 500-step warmup')
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == 'cuda', init_scale=1024)
    report['steps'] = []
    projection_verified = relation_verified = False
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        learning_rates = [group['lr'] for group in optimizer.param_groups]
        selection_checks = {}
        original_selection_checks = {}

        def check_selected_values(module, _inputs, output):
            selection_checks.update(check_selection_only_output(module, output))
            if original_selection:
                original_selection_checks.update(check_original_selection_output(module, _inputs, output))

        hook = model.frontend.register_forward_hook(check_selected_values) if selection_only else None
        try:
            with torch.cuda.amp.autocast(enabled=device.type == 'cuda'):
                outputs = model(samples, targets=targets)
        finally:
            if hook is not None:
                hook.remove()
        require(not selection_only or bool(selection_checks), 'Selection-only frontend hook did not execute')
        require(not original_selection or bool(original_selection_checks),
                'Original-selection frontend hook did not execute')
        require(outputs['pred_boxes'].shape[:2] == (4, 300)
                and outputs['pred_logits'].shape[:2] == (4, 300), 'Ordinary outputs must retain 300 queries')
        require_finite({key: outputs[key] for key in ('pred_boxes', 'pred_logits')})
        enc_aux = outputs['enc_aux_outputs']
        require(len(enc_aux) == 1 and enc_aux[0]['pred_boxes'].shape[:2] == (4, 300)
                and enc_aux[0]['pred_logits'].shape[:2] == (4, 300), 'Encoder aux must retain 300 slots')
        dn_count, ordinary_count = outputs['dn_meta']['dn_num_split']
        require(int(dn_count) > 0 and int(ordinary_count) == 300, 'DN must precede 300 ordinary queries')
        pool = outputs['query_aux_outputs']
        exists, relation = pool['exists_logits'], pool['relation_logits']
        require(exists.shape == (4, 1200) and exists.requires_grad, 'Expected all 1200 trainable pool scores')
        exists.retain_grad()
        if relation.requires_grad:
            relation.retain_grad()
        outside = ~torch.zeros_like(exists, dtype=torch.bool).scatter_(1, pool['selected_local'], True)
        require(bool((outside.sum(1) == 900).all()), 'Each image must retain 900 unselected pool candidates')
        with torch.cuda.amp.autocast(enabled=False):
            loss_inputs = criterion_inputs(outputs)
            losses = criterion(loss_inputs, targets, epoch=0, step=step, global_step=step)
            require_finite(losses, 'loss')
            require('loss_fgl' in losses, 'Original FGL supervision must remain present')
            require(all(bool((value == 0).all()) for key, value in losses.items() if key.startswith('loss_ddf')),
                    'DDF must contribute exactly zero')
            loss = sum(losses.values())
            require_finite(loss, 'total_loss')
        scale_before = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        require(exists.grad is not None, 'Pool existence scores received no gradient')
        outside_gradient = exists.grad.detach().float().masked_fill(~outside, 0) / scale_before
        require_finite(outside_gradient, 'unselected_existence_gradient')
        per_image_nonzero = torch.count_nonzero(outside_gradient, dim=1)
        require(bool((per_image_nonzero > 0).all()), 'Some images received no unselected-candidate supervision')
        gradients = {}
        for name in head_names:
            parameter = getattr(model.frontend, name)[-1].weight
            norm = (0.0 if name == 'relation_head' and parameter.grad is None
                    else gradient_norm(parameter, name))
            gradients[name] = norm
            if name == 'relation_head':
                relation_verified |= norm > 0
            else:
                require(norm > 0, f'{name} output weight received zero gradient at step {step}')
        projection = model.frontend.projection.weight
        gradients['projection'] = gradient_norm(projection, 'projection') if projection.grad is not None else 0.0
        projection_verified |= step > 0 and gradients['projection'] > 0
        relation_nonzero = 0
        if relation.grad is not None:
            relation_gradient = relation.grad.detach().float() / scale_before
            require_finite(relation_gradient, 'relation_gradient')
            relation_nonzero = int(torch.count_nonzero(relation_gradient))
            del relation_gradient
        total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        require_finite(total_norm, 'global_gradient_norm')
        scaler.step(optimizer)
        scaler.update()
        updated = scaler.get_scale() >= scale_before
        require(updated, f'GradScaler skipped optimizer step {step}')
        warmup.step()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        row = {
            'step': step, 'loss': float(loss.detach()),
            'selection_only': selection_only,
            'original_selection': original_selection,
            'losses': {key: float(value.detach()) for key, value in losses.items()},
            'gradient_norms': gradients, 'unclipped_global_gradient_norm': float(total_norm),
            'learning_rates': learning_rates, 'next_learning_rates': [g['lr'] for g in optimizer.param_groups],
            'unselected_candidates_per_image': 900,
            'unselected_existence_nonzero_gradients_per_image': per_image_nonzero.tolist(),
            'relation_neighbor_valid_entries': int(pool['neighbor_valid'].sum()),
            'relation_nonzero_logit_gradients': relation_nonzero,
            'relation_coverage_note': 'Geometric neighbor and gradient counts; not counts of GT-valid relation pairs.',
            'pool_size': 1200, 'ordinary_queries': 300, 'enc_aux_queries': 300, 'dn_queries': int(dn_count),
            'optimizer_updated': updated, 'scale_before': scale_before, 'scale_after': scaler.get_scale(),
            'peak_allocated_mib': torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None,
        }
        if selection_only:
            row['selection_only_passthrough'] = selection_checks
        if original_selection:
            row['original_selection_checks'] = original_selection_checks
        report['steps'].append(row)
        write_report(args.output, report)
        print(f'scratch preflight step={step + 1}/3 loss={row["loss"]:.6f} grad={gradients}', flush=True)
        del outputs, enc_aux, pool, exists, relation, outside, loss_inputs, losses, loss, outside_gradient, total_norm

    report.update({'pass': True, 'training_validated': True, 'scope': 'initialization_and_three_warmup_steps',
                   'projection_gradient_verified': projection_verified, 'relation_gradient_verified': relation_verified})
    if not projection_verified:
        report['projection_note'] = 'No nonzero projection gradient observed in three small-LR warmup steps; learning is not yet verified.'
    if not relation_verified:
        report['relation_note'] = 'Zero relation gradient is allowed for a fresh model without usable relation labels; this batch does not verify relation learning.'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--control-config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--init-only', action='store_true')
    parser.add_argument('--require-selection-only', action='store_true',
                        help='Reject configs or models that retain content/reference construction')
    parser.add_argument('--require-original-selection', action='store_true',
                        help='Require selection-only mode with original Top300 decoder and encoder candidates')
    args = parser.parse_args()
    report = {'pass': False, 'config': args.config, 'control_config': args.control_config,
              'device': args.device, 'seed': 0, 'amp': torch.device(args.device).type == 'cuda',
              'init_only': args.init_only, 'training_validated': False,
              'require_selection_only': args.require_selection_only, 'selection_only': None,
              'require_original_selection': args.require_original_selection, 'original_selection': None}
    try:
        run(args, report)
    except Exception as error:
        report.update({'pass': False, 'error': f'{type(error).__name__}: {error}'})
        write_report(args.output, report)
        raise
    write_report(args.output, report)
    print(json.dumps({'pass': report['pass'], 'scope': report['scope'], 'output': args.output}), flush=True)


if __name__ == '__main__':
    main()
