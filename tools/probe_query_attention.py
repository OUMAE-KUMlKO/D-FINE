#!/usr/bin/env python3
"""Probe C-initialized local attention: two real gradient steps or full validation."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

C_CHECKPOINT = '/cluster/home/zzy/D-FINE/desired_results/visdroen_g5_queryselection/results/c_boundary_score/best.pth'
METRIC_TOLERANCE = 1e-5
CONTENT_FIELDS = ('relative_l2', 'cosine_similarity', 'norm_ratio', 'boundary_weight')
ATTENTION_OPTIONS = dict(content_attention=True, use_query_content=True,
                         content_query_conditioned=False, content_spatial_mode='none',
                         content_spatial_residual=False, query_conditioned=False,
                         detach_content_evidence=False)


def content_statistics(original, reconstructed, weights, boxes_unact):
    """Per-query changes; small means predicted coarse area below 32² at 640 input."""
    original, reconstructed = original.detach().float(), reconstructed.detach().float()
    weights, boxes = weights.detach().float(), boxes_unact.detach().float().sigmoid()
    if (original.shape != reconstructed.shape or weights.shape != (*original.shape[:2], 37)
            or boxes.shape != (*original.shape[:2], 4)):
        raise ValueError('Unexpected attention diagnostic tensor shapes')
    if not all(bool(torch.isfinite(value).all()) for value in (original, reconstructed, weights, boxes)):
        raise ValueError('Nonfinite attention diagnostic tensors')
    original_norm = original.norm(dim=-1).clamp_min(1e-12)
    return dict(relative_l2=(reconstructed - original).norm(dim=-1) / original_norm,
                cosine_similarity=F.cosine_similarity(original, reconstructed, dim=-1, eps=1e-12),
                norm_ratio=reconstructed.norm(dim=-1) / original_norm,
                boundary_weight=weights[..., 1:].sum(-1),
                predicted_small=boxes[..., 2] * boxes[..., 3] * 640**2 < 32**2)


def summarize_content_records(rank_records):
    """Deduplicate DistributedSampler padding by image ID before computing quantiles."""
    unique, observed = {}, 0
    for records in rank_records:
        for record in records:
            observed += 1
            unique.setdefault(int(record['image_id']), record['statistics'])
    if not unique:
        raise ValueError('No attention diagnostics were collected')
    data = {key: torch.cat([item[key].reshape(-1).cpu() for item in unique.values()])
            for key in (*CONTENT_FIELDS, 'predicted_small')}
    summary = dict(unique_images=len(unique), observed_images=observed,
                   duplicate_images_removed=observed-len(unique),
                   scale_definition='Predicted coarse box area < 32^2 pixels at 640x640 input; not a GT small-object group')
    for name, mask in (('all', torch.ones_like(data['predicted_small'])),
                       ('predicted_small', data['predicted_small'])):
        group = dict(queries=int(mask.sum()))
        if group['queries']:
            for field in CONTENT_FIELDS:
                values = data[field][mask].double()
                if not bool(torch.isfinite(values).all()):
                    raise ValueError(f'Nonfinite {field} statistics')
                quantiles = torch.quantile(values, torch.tensor([0., .05, .25, .5, .75, .95, 1.], dtype=torch.float64))
                group[field] = dict(zip(('p00', 'p05', 'p25', 'p50', 'p75', 'p95', 'p100'), quantiles.tolist()))
                group[field]['mean'] = float(values.mean())
        summary[name] = group
    return summary


def assess_compatibility(baseline, reconstructed, summary):
    """Compatibility is a measured result, independent of technical execution success."""
    from tools.evaluate_query_content_ablation import metric_vector

    delta = [100 * (new-old) for old, new in zip(metric_vector(baseline), metric_vector(reconstructed))]
    selected = {name: delta[index] for name, index in (('AP', 0), ('AP75', 2), ('APs', 3))}
    checks = {name: value >= -.10-1e-12 for name, value in selected.items()}
    for name in ('all', 'predicted_small'):
        group = summary[name]
        checks[f'{name}_nonempty'] = group['queries'] > 0
        if group['queries']:
            checks[f'{name}_relative_l2_p95'] = group['relative_l2']['p95'] <= .05
            checks[f'{name}_cosine_p05'] = group['cosine_similarity']['p05'] >= .995
    return dict(compatible=all(checks.values()), checks=checks, delta_pp=dict(selected, all_12=delta),
                thresholds=dict(max_ap_drop_pp=.10, max_relative_l2_p95=.05, min_cosine_p05=.995),
                interpretation='Initialization compatibility screen; not a significance test or a training-benefit claim')


def scaled_localization_gradients(loss, inputs, scaler):
    """Measure through the training AMP scale, then unscale in FP32, not FP16."""
    scaled_loss = scaler.scale(loss)
    scale = float(scaler.get_scale())
    gradients = torch.autograd.grad(scaled_loss, tuple(inputs.values()),
                                    retain_graph=True, allow_unused=True)
    unscaled = {name: None if value is None else value.detach().float() / scale
                for name, value in zip(inputs, gradients)}
    return unscaled, dict(method='scaled_autograd_then_fp32_unscale', loss_scale=scale)


def validate_attention_gradients(gradients, step, value_source='evidence'):
    if value_source not in ('evidence', 'feature'):
        raise ValueError('Unknown attention value source')
    names = ('query_projection', 'key_projection', 'value_projection', 'evidence')
    if value_source == 'feature':
        names += ('value_evidence',)
    initially_zero = {'query_projection', 'evidence'} if value_source == 'feature' else {'query_projection'}
    norms = {}
    for name in names:
        value = gradients.get(name)
        if value is None or not bool(torch.isfinite(value).all()):
            raise AssertionError(f'Missing or nonfinite localization gradient: {name}')
        norm = float(value.detach().float().norm())
        if (name not in initially_zero or step > 0) and norm <= 0:
            raise AssertionError(f'Localization gradient must be nonzero: {name}, step {step}')
        norms[name] = norm
    return norms


def validate_attention_value_source(manifest, options):
    source = manifest.get('attention_value_source', 'evidence')
    if source not in ('evidence', 'feature'):
        raise ValueError('Unknown manifest attention value source')
    if options.get('content_attention_value_source', 'evidence') != source:
        raise ValueError('Attention value source differs between manifest and config')
    return source


def validate_attention_fixed_mass(manifest, options, frontend=None):
    mass = manifest.get('attention_fixed_mass')
    if mass not in (None, .01):
        raise ValueError('Attention fixed mass must be None or 0.01')
    if options.get('content_attention_fixed_mass') != mass:
        raise ValueError('Attention fixed mass differs between manifest and config')
    if frontend is not None:
        if getattr(frontend, 'content_attention_fixed_mass', None) != mass:
            raise ValueError('Constructed frontend has an unexpected attention fixed mass')
        head = frontend.content_head
        if getattr(head, 'fixed_boundary_mass', None) != mass:
            raise ValueError('Constructed head has an unexpected attention fixed mass')
        if mass is not None and head.semantic_bias.requires_grad:
            raise ValueError('Fixed attention mass requires a frozen semantic bias')
    return mass


def validate_fixed_attention_mass(weights, valid, fixed_mass):
    if fixed_mass is None:
        return None
    valid = valid.flatten(2)
    if weights.shape != (*valid.shape[:2], valid.shape[-1] + 1):
        raise AssertionError('Unexpected fixed-mass attention shapes')
    if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
        raise AssertionError('Fixed-mass attention weights must be finite and nonnegative')
    boundary = weights[..., 1:]
    if bool(boundary.masked_select(~valid).count_nonzero()):
        raise AssertionError('Invalid boundary samples must receive zero attention mass')
    expected = valid.any(-1).to(weights.dtype) * fixed_mass
    observed = boundary.sum(-1)
    if not torch.allclose(observed, expected, rtol=1e-5, atol=1e-7):
        raise AssertionError('Boundary attention does not preserve its fixed mass')
    if not torch.allclose(weights[..., 0], 1 - expected, rtol=1e-5, atol=1e-7):
        raise AssertionError('Semantic attention does not preserve the remaining mass')
    return dict(fixed_boundary_mass=fixed_mass, valid_queries=int(valid.any(-1).sum()),
                invalid_queries=int((~valid.any(-1)).sum()),
                max_abs_boundary_mass_error=float((observed - expected).abs().max()))


def load_manifest(root):
    from tools.evaluate_query_content_ablation import metric_vector

    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest['checkpoint'] != C_CHECKPOINT:
        raise ValueError('Attention initialization must use the archived C checkpoint')
    if not Path(manifest['config']).is_absolute():
        raise ValueError('Manifest config must be an absolute path')
    metric_vector(manifest['expected_metrics'])
    return manifest


def build_model(manifest, training=False):
    from src.core import YAMLConfig
    from tools.train_query_content import load_c_checkpoint

    overrides = dict(train_dataloader=dict(total_batch_size=2, num_workers=0, shuffle=False, drop_last=True)) if training else {}
    cfg = YAMLConfig(manifest['config'], **overrides)
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    options = cfg.yaml_cfg['DFINEBoundaryScore']
    value_source = validate_attention_value_source(manifest, options)
    fixed_mass = validate_attention_fixed_mass(manifest, options)
    for key, expected in ATTENTION_OPTIONS.items():
        if options.get(key) != expected:
            raise ValueError(f'Attention probe requires {key}={expected!r}')
    if cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf'] != 0:
        raise ValueError('DDF must remain disabled')
    # Model construction must not consume the training/data random stream.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = cfg.model
    loaded = load_c_checkpoint(model, manifest['checkpoint'])
    if loaded['source_epoch'] != 36:
        raise ValueError('Expected archived C epoch 36 (the 37th epoch)')
    if not loaded['initialized_new_keys'] or model.frontend.num_queries != 300:
        raise ValueError('Expected a new attention head and exactly 300 queries')
    if not model.frontend.content_attention:
        raise ValueError('Attention reconstruction is not active')
    if getattr(model.frontend, 'content_attention_value_source', 'evidence') != value_source:
        raise ValueError('Constructed model has an unexpected attention value source')
    expected_value_dim = model.frontend.hidden_dim if value_source == 'feature' else model.frontend.evidence_dim
    if model.frontend.content_head.value_projection.in_features != expected_value_dim:
        raise ValueError('Constructed attention value projection has an unexpected input dimension')
    validate_attention_fixed_mass(manifest, options, model.frontend)
    loaded.update(checkpoint_component='ema.module', expected_metrics=manifest['expected_metrics'],
                  attention_value_source=value_source, attention_fixed_mass=fixed_mass)
    return cfg, model, loaded


def run_preflight(root, report):
    from tools.preflight_boundary_score import FrontendCapture, audit_training_output, require, validate_losses
    from tools.preflight_query_content import partition_losses
    from tools.train_boundary_query import criterion_inputs, guard_raw_losses
    from tools.train_query_content import pair_optimizer_groups, set_training_mode

    manifest = load_manifest(root)
    value_source = manifest.get('attention_value_source', 'evidence')
    report['attention_value_source'] = value_source
    fixed_mass = manifest.get('attention_fixed_mass')
    report['attention_fixed_mass'] = fixed_mass
    if int(os.environ.get('WORLD_SIZE', 1)) != 1:
        raise ValueError('Preflight requires one GPU process')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = False
    cfg, model, loaded = build_model(manifest, training=True)
    loader = cfg.train_dataloader
    loader.set_epoch(0)
    loader.collate_fn.scales = [800]
    samples, targets = next(iter(loader))
    samples = samples.to(device)
    targets = [{key: value.to(device) if isinstance(value, torch.Tensor) else value
                for key, value in target.items()} for target in targets]
    require(tuple(samples.shape) == (2, 3, 800, 800), 'Expected batch2 at 800x800')
    model.to(device)
    set_training_mode(model, frozen=True)  # Preserve native trainability, force BN eval.
    criterion = cfg.criterion.to(device).train()
    guard_raw_losses(criterion)
    groups = pair_optimizer_groups(model, 'trainable')
    parameters = {name: getattr(model.frontend.content_head, name).weight
                  for name in ('query_projection', 'key_projection', 'value_projection')}
    for name, parameter in parameters.items():
        memberships = [group for group in groups if any(item is parameter for item in group['params'])]
        require(len(memberships) == 1 and memberships[0]['lr'] > 0, f'Inactive optimizer parameter: {name}')
    optimizer = torch.optim.AdamW(groups, betas=(.9, .999))
    scaler = torch.cuda.amp.GradScaler(init_scale=256)
    capture = FrontendCapture()
    handle = model.frontend.register_forward_hook(capture)
    report.update(checkpoint_load=loaded, batch_shape=list(samples.shape), steps=[], bn_policy='eval',
                  trainability='native_configuration', amp_initial_scale=256, clip_max_norm=.1,
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  transient_state_discarded=True, trained_weights_saved=False,
                  optimizer_groups=[{key: group[key] for key in ('name', 'lr', 'weight_decay')} for group in groups])
    torch.cuda.reset_peak_memory_stats(device)
    try:
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            capture.clear()
            with torch.cuda.amp.autocast():
                output = model(samples, targets=targets)
            with torch.cuda.amp.autocast(enabled=False):
                losses = criterion(criterion_inputs(output), targets, epoch=0, step=step, global_step=step)
            validate_losses(losses)
            audit = audit_training_output(output, capture.result)
            pool = capture.result['pool']
            evidence = pool['content_attention_samples']
            value_evidence = pool['content_attention_value_samples'] if value_source == 'feature' else evidence
            require(evidence.requires_grad, 'Attention evidence was detached')
            require(value_evidence.requires_grad, 'Attention value evidence was detached')
            require(capture.result['content'].requires_grad, 'Attention content was detached')
            require(not pool['content_original'].requires_grad, 'Original query must remain detached')
            require(not capture.result['boxes_unact'].requires_grad, 'References must remain detached')
            require(evidence.shape[2:5] == (4, 3, 3), 'Expected 36 selected boundary samples')
            expected_value_dim = model.frontend.hidden_dim if value_source == 'feature' else model.frontend.evidence_dim
            require(value_evidence.shape == (*evidence.shape[:-1], expected_value_dim),
                    'Unexpected attention value sample shape')
            require(pool['content_attention_weights'].shape == (2, 300, 37), 'Unexpected attention weights')
            fixed_mass_audit = validate_fixed_attention_mass(pool['content_attention_weights'],
                                                            pool['content_attention_valid'], fixed_mass)
            localization = partition_losses(losses)['localization']
            gradient_inputs = dict(parameters, evidence=evidence)
            if value_source == 'feature':
                gradient_inputs['value_evidence'] = value_evidence
            gradients, gradient_diagnostic = scaled_localization_gradients(localization, gradient_inputs, scaler)
            localization_norms = validate_attention_gradients(
                gradients, step, value_source=value_source)
            before = {name: value.detach().clone() for name, value in parameters.items()}
            loss = sum(losses.values())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            total_norms = {}
            for name, value in parameters.items():
                require(value.grad is not None and bool(torch.isfinite(value.grad).all()),
                        f'Missing/nonfinite total gradient: {name}')
                total_norms[name] = float(value.grad.float().norm())
            global_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .1)
            require(bool(torch.isfinite(global_norm)), 'Nonfinite global gradient norm')
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            require(scaler.get_scale() >= previous_scale, 'AMP skipped preflight update')
            changes = {name: float((value.detach()-before[name]).abs().max())
                       for name, value in parameters.items()}
            for name, value in changes.items():
                if name != 'query_projection' or step > 0:
                    require(math.isfinite(value) and value > 0, f'Parameter did not update: {name}')
            report['steps'].append(dict(step=step, loss=float(loss.detach()),
                localization_gradient_norms=localization_norms, total_gradient_norms=total_norms,
                localization_gradient_diagnostic=gradient_diagnostic,
                parameter_max_changes=changes, global_gradient_norm=float(global_norm),
                amp_scale=scaler.get_scale(), optimizer_updated=True,
                boundary_evidence_requires_grad=True, value_evidence_requires_grad=True,
                key_sample_channels=evidence.shape[-1], value_sample_channels=value_evidence.shape[-1],
                fixed_mass_audit=fixed_mass_audit,
                original_query_detached=True,
                references_detached=True, **audit))
            capture.clear()
            del output, losses, pool, evidence, value_evidence, gradient_inputs, localization, gradients, loss, before
        report.update(passed=True, peak_allocated_mib=torch.cuda.max_memory_allocated(device)/1024**2)
    finally:
        handle.remove()
        capture.clear()


class ContentDiagnostics:
    """Collect only reconstructed contents, recording hook failures for all-rank reporting."""
    def __init__(self, loader):
        self.loader, self.records, self.errors = loader, [], []
        self.enabled = False

    def __call__(self, _module, _inputs, output):
        if not self.enabled:
            return
        try:
            pool = output['pool']
            stats = content_statistics(pool['content_original'], output['content'],
                                       pool['content_attention_weights'], output['boxes_unact'])
            batch = output['content'].shape[0]
            image_ids = self.loader.image_ids[-batch:]
            if len(image_ids) != batch:
                raise ValueError('Image IDs do not align with the diagnostic batch')
            for index, image_id in enumerate(image_ids):
                self.records.append(dict(image_id=image_id, statistics={
                    key: value[index].cpu() for key, value in stats.items()}))
        except Exception as error:
            self.errors.append(f'{type(error).__name__}: {error}')


def run_evaluate(root, report):
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate
    from tools.evaluate_query_content_ablation import ImageIdLoader, SelectionAudit, metric_vector

    manifest = load_manifest(root)
    report['attention_value_source'] = manifest.get('attention_value_source', 'evidence')
    report['attention_fixed_mass'] = manifest.get('attention_fixed_mass')
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Initialization evaluation requires torchrun with eight GPUs')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    cfg, model, loaded = build_model(manifest)
    if cfg.yaml_cfg['val_dataloader']['total_batch_size'] != 32:
        raise ValueError('Expected total validation batch32')
    model.to(device).eval().requires_grad_(False)
    criterion = cfg.criterion.to(device).eval()
    postprocessor = cfg.postprocessor.to(device)

    class ValidationLoader(ImageIdLoader):
        def __iter__(self):
            for samples, targets in super().__iter__():
                if tuple(samples.shape[1:]) != (3, 640, 640) or samples.dtype != torch.float32:
                    raise ValueError('Expected FP32 validation input at 640x640')
                yield samples, targets

    loader = ValidationLoader(dist_utils.warp_loader(cfg.val_dataloader, shuffle=False))
    if len(loader.loader.dataset) != 548:
        raise ValueError('Expected the complete 548-image validation set')
    evaluator = cfg.evaluator
    audit = SelectionAudit()
    diagnostics = ContentDiagnostics(loader)
    handles = [model.frontend.register_forward_hook(audit),
               model.frontend.register_forward_hook(diagnostics)]
    report.update(checkpoint_load=loaded, world_size=8, total_batch_size=32, precision='FP32',
                  dataset_images=548, metric_tolerance=METRIC_TOLERANCE,
                  pass_order=['original_c', 'attention_reconstruction'])
    try:
        model.frontend.content_enabled = False
        with torch.no_grad():
            baseline, _ = evaluate(model, criterion, postprocessor, loader, evaluator, device,
                                   epoch=36, use_wandb=False)
        baseline_ids = list(loader.image_ids)
        deviations = [abs(actual-expected) for actual, expected in
                      zip(metric_vector(baseline), metric_vector(loaded['expected_metrics']))]
        matches = dist_utils.all_gather(max(deviations) <= METRIC_TOLERANCE)
        report.update(original_c_metrics=baseline, original_c_metric_deviations=deviations,
                      original_c_matches_checkpoint=all(matches))
        if not all(matches):
            raise RuntimeError('Original C did not reproduce all twelve archived metrics')
        # SelectionAudit calls its comparison pass "disabled"; here it compares new on vs C off.
        audit.begin_disabled()
        diagnostics.enabled = True
        model.frontend.content_enabled = True
        with torch.no_grad():
            reconstructed, _ = evaluate(model, criterion, postprocessor, loader, evaluator, device,
                                        epoch=36, use_wandb=False)
        local = audit.result()
        local.update(rank=dist_utils.get_rank(), image_ids=baseline_ids,
                     image_order_equal=baseline_ids == loader.image_ids,
                     diagnostic_errors=diagnostics.errors,
                     diagnostic_images=len(diagnostics.records))
        rank_reports = dist_utils.all_gather(local)
        records = dist_utils.all_gather(diagnostics.records)
        image_ids = [image_id for item in rank_reports for image_id in item['image_ids']]
        passed = (all(item['passed'] and item['image_order_equal'] and not item['diagnostic_errors']
                      and item['diagnostic_images'] == len(item['image_ids']) for item in rank_reports)
                  and len(set(image_ids)) == 548)
        report.update(reconstructed_metrics=reconstructed,
                      all_selected_indices_equal=all(item['mismatched_batches']['selected_indices'] == 0 for item in rank_reports),
                      all_reference_boxes_equal=all(item['mismatched_batches']['boxes_unact'] == 0 for item in rank_reports),
                      all_candidate_logits_equal=all(item['mismatched_batches']['enc_logits'] == 0 for item in rank_reports),
                      evaluated_samples=len(image_ids), unique_images=len(set(image_ids)),
                      padding_samples=len(image_ids)-len(set(image_ids)),
                      rank_audits=[{key: value for key, value in item.items() if key != 'image_ids'} for item in rank_reports])
        if not passed:
            raise RuntimeError('Selection, reference, score, image-order or diagnostic audit failed')
        summary = summarize_content_records(records)
        if summary['unique_images'] != 548:
            raise RuntimeError('Content diagnostics do not cover all 548 unique validation images')
        compatibility = assess_compatibility(baseline, reconstructed, summary)
        report.update(content_statistics=summary, compatibility=compatibility,
                      compatible=compatibility['compatible'], passed=True)
    finally:
        for handle in handles:
            handle.remove()
        model.frontend.content_enabled = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('preflight', 'evaluate'), required=True)
    parser.add_argument('--experiment-root', type=Path, required=True)
    args = parser.parse_args()
    root = args.experiment_root.resolve()
    report = dict(passed=False, mode=args.mode, experiment_root=str(root), initialization_seed=0)
    failed = False
    try:
        (run_preflight if args.mode == 'preflight' else run_evaluate)(root, report)
    except Exception as error:
        failed = True
        report.update(passed=False, error=f'{type(error).__name__}: {error}')
        raise
    finally:
        if int(os.environ.get('RANK', 0)) == 0:
            root.mkdir(parents=True, exist_ok=True)
            filename = 'preflight.json' if args.mode == 'preflight' else 'evaluation.json'
            (root / filename).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
            print(json.dumps(report, allow_nan=False), flush=True)
        if failed and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
