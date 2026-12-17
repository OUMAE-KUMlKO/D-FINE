#!/usr/bin/env python3
"""Two content ablations of the frozen fresh wide-evidence G5 120-epoch run."""
import argparse
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch.nn import functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.misc import dist_utils
from tools import train_g5_wide_evidence_full120 as wide
from tools import train_query_boundary_content_full80 as single
from tools.g5_cache_diagnostic import G5CacheDiagnostic
from tools.g5_content_ablation import CONTENT_ABLATIONS, configure_content_ablation
from tools.g5_wide_band import WideBandEvidence
from tools.train_boundary_query import write_json

ENCODER_PARTS = wide.ENCODER_PARTS
WIDE_SETTINGS = wide.WIDE_SETTINGS
PREFLIGHT_RESOLUTIONS = wide.PREFLIGHT_RESOLUTIONS
BASE_POLICY = dict(wide.POLICY)
wide_training_context = wide.wide_training_context
validate_cache_counts = wide.validate_cache_counts
evaluation_parameters = wide.evaluation_parameters
initial_prediction_comparisons = wide.initial_prediction_comparisons


def training_protocol(content_ablation):
    if content_ablation not in CONTENT_ABLATIONS:
        raise ValueError(f'Unknown content ablation: {content_ablation}')
    sampling_only = content_ablation == 'sampling_only'
    return dict(BASE_POLICY, method=f'g5_wide_{content_ablation}_scratch120',
        content_ablation=content_ablation,
        content_mapping='identity' if sampling_only else 'learned_multiscale_content',
        content_evidence='unused' if sampling_only else 'zeros_only_at_content_head_input',
        content_supervision='frozen_no_gradient' if sampling_only else BASE_POLICY['content_supervision'],
        content_head_parameters=75936, trainable_content_parameters=0 if sampling_only else 75936,
        content_condition_bias_retained=True, real_c_and_sampling_evidence_preserved=True,
        c_enabled=True, encoder_candidates=1200, ordinary_queries=300, ddf=False)


def build_fresh_model(config, initialization, content_ablation):
    protocol = training_protocol(content_ablation)
    cfg, model, provenance = wide.build_fresh_model(config, initialization)
    if cfg.yaml_cfg.get('g5_content_ablation') != content_ablation:
        raise ValueError('Config and requested content ablation must match')
    configure_content_ablation(model, content_ablation)
    provenance.update(content_ablation=content_ablation, training_protocol=protocol,
        trainable_content_parameters=protocol['trainable_content_parameters'])
    return cfg, model, provenance


class ContentAblationFull120Solver(wide.WideEvidenceFull120Solver):
    def train(self):
        self.content_ablation = self.cfg.yaml_cfg['g5_content_ablation']
        self.protocol = training_protocol(self.content_ablation)
        self.startup_steps = []
        with patch.object(wide, 'POLICY', self.protocol):
            super().train()
        raw = dist_utils.de_parallel(self.model)
        head = raw.boundary_content.head
        assigned = {id(p) for group in self.optimizer.param_groups for p in group['params']}
        frozen = self.content_ablation == 'sampling_only'
        if (head.content_ablation != self.content_ablation
                or self.ema.module.boundary_content.head.content_ablation != self.content_ablation
                or any(p.requires_grad == frozen or (id(p) in assigned) == frozen for p in head.parameters())):
            raise RuntimeError('Content ablation parameters or optimizer assignment are inconsistent')

    def prepare_sampling_gradient(self, _criterion, _inputs, losses):
        if self.cfg.yaml_cfg['g5_content_ablation'] == 'sampling_only':
            self.preflight_content_localization_norm = 0.
            if torch.is_grad_enabled():
                self.sampling_route.prepare(losses, self.scaler.get_scale())
        else:
            super().prepare_sampling_gradient(_criterion, _inputs, losses)

    def record_step(self, *_args):
        super().record_step(*_args)
        if self.successful_updates <= 3 and dist_utils.is_main_process():
            path = self.output_dir / 'startup_updates.json'
            row = json.loads(path.read_text())
            row.update(content_ablation=self.content_ablation,
                trainable_content_parameters=self.protocol['trainable_content_parameters'])
            self.startup_steps.append(dict(row))
            write_json(path, dict(row, steps=self.startup_steps))

    def run_epochs(self):
        # The inherited loop retains the exact augmentation, scheduler, raw/EMA
        # evaluation, checkpoint and RNG behavior of the 23934 frozen source.
        with patch.object(wide, 'POLICY', self.protocol):
            super().run_epochs()


def preflight(args):
    """Three real AMP/DDP updates; this process never enters the real training loop."""
    mode = args.content_ablation
    protocol = training_protocol(mode)
    sampling_only = mode == 'sampling_only'
    dist_utils.setup_distributed(seed=0)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    failed = False
    handles = []
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Preflight requires eight GPU ranks')
        cfg, _model, provenance = build_fresh_model(args.config, args.initialization, mode)
        cfg.output_dir, cfg.summary_dir, cfg.device = str(output / 'probe_runtime'), str(output / 'probe_runtime/summary'), 'cuda'
        solver = ContentAblationFull120Solver(cfg)
        solver.train()
        solver.preflight_observe_content = True
        raw, ema = dist_utils.de_parallel(solver.model), solver.ema.module
        head = raw.boundary_content.head
        sampler = raw.first_sampling_head.projection.weight
        projection = raw.refiner.heads[0].projection.weight
        initial_sampler, initial_projection = sampler.detach().clone(), projection.detach().clone()
        initial_outputs = [layer.weight.detach().clone() for layer in head.content_out]
        if (ema.boundary_content.head is head
                or next(ema.boundary_content.head.parameters()).data_ptr() == next(head.parameters()).data_ptr()
                or ema.refiner.heads[0].projection.weight.data_ptr() == projection.data_ptr()):
            raise RuntimeError('Raw and EMA must own independent content and G5 heads')
        solver.train_dataloader.set_epoch(0)
        solver.train_dataloader.sampler.set_epoch(0)
        iterator = iter(solver.train_dataloader)

        def batch(resolution):
            images, targets = next(iterator)
            images = F.interpolate(images.to(solver.device), size=(resolution, resolution),
                                   mode='bilinear', align_corners=False)
            targets = [{key: value.to(solver.device) if isinstance(value, torch.Tensor) else value
                        for key, value in target.items()} for target in targets]
            return images, targets

        images, targets = batch(PREFLIGHT_RESOLUTIONS[0])
        eval_images = F.interpolate(images, size=(640, 640), mode='bilinear', align_corners=False)
        raw.eval()
        ema.eval()
        # EMA parameters are frozen. Match the real evaluate_components path:
        # even under no_grad, trainable raw parameters can choose a numerically
        # different inference kernel (observed FP32 logit delta 9.54e-7 on CPU).
        with evaluation_parameters(raw), torch.no_grad():
            with G5CacheDiagnostic(raw, 'baseline', checkpoint_encoding=True):
                baseline = raw(eval_images)
            with wide_training_context(raw) as diagnostic:
                on = raw(eval_images)
                raw.boundary_content.enabled = False
                if not ema.boundary_content.enabled:
                    raise RuntimeError('Raw enable flag leaked into EMA')
                off = raw(eval_images)
                raw.boundary_content.enabled = True
                validate_cache_counts(diagnostic.report())
            with wide_training_context(ema) as diagnostic:
                ema_outputs = ema(eval_images)
                validate_cache_counts(diagnostic.report())
            identity = initial_prediction_comparisons(baseline, on, off, ema_outputs)
            write_json(output / f'preflight_initial_predictions_rank{dist_utils.get_rank()}.json',
                dict(comparisons=identity, raw_ema_parameter_inference_mode_matched=True,
                     required_comparison='exact'))
            mismatches = [f'{pair}.{key}' for pair, values in identity.items()
                          for key, value in values.items() if not value['exact']]
            if mismatches:
                raise RuntimeError(f'Initial prediction identity failed for {mismatches}: {identity}')
        del baseline, on, off, ema_outputs, eval_images

        observed = {}
        def count_c(_module, _inputs, result):
            observed['c_calls'] += 1
            observed['encoder_candidates'] = result['pool']['ids'].shape[1]
        def capture_late(_module, inputs):
            observed['late_score_input'] = inputs[0]
        def verify_dn(_module, inputs, result):
            distribution = inputs[5]
            dn = distribution['num_denoising']
            if not torch.equal(result[:, :dn], distribution['pred_corners'][:, :dn]):
                raise RuntimeError('Shared G5 changed the native DN prefix')
            observed['g5_dn_checks'] += 1
        handles.extend((raw.frontend.register_forward_hook(count_c),
            raw.refiner.heads[-1].score_head.register_forward_pre_hook(capture_late),
            raw.refiner.register_forward_hook(verify_dn)))
        records = []
        solver.model.train()
        solver.criterion.train()
        for step, resolution in enumerate(PREFLIGHT_RESOLUTIONS):
            if step:
                images, targets = batch(resolution)
            observed.clear()
            observed.update(c_calls=0, g5_dn_checks=0)
            solver.optimizer.zero_grad(set_to_none=True)
            with wide_training_context(raw) as diagnostic:
                solver.active_diagnostic = diagnostic
                with torch.autocast(device_type='cuda'):
                    predictions = solver.model(images, targets=targets)
                counts = validate_cache_counts(diagnostic.report())
                content_stats = single.content_diagnostics(raw)
                if (observed['c_calls'] != 1 or observed['encoder_candidates'] != 1200
                        or observed['g5_dn_checks'] != 6
                        or not all(content_stats.get(key) for key in ('dn_exact', 'evidence_live', 'content_live'))):
                    raise RuntimeError('Expected C once/1200 candidates, six unchanged DN prefixes and live inputs')
                if sampling_only and content_stats['ordinary_relative_change'] != 0:
                    raise RuntimeError('Sampling-only content must be exactly identity')
                # The last readout's actual evidence input must depend on the first
                # encoder even before zero-initialized score heads become trainable.
                cross_layer = torch.autograd.grad(observed.pop('late_score_input').float().square().mean(),
                    projection, retain_graph=True)[0]
                cross_norm = float(cross_layer.float().norm())
                if not math.isfinite(cross_norm) or cross_norm <= 0:
                    raise RuntimeError('Last G5 readout lost its live path to the first encoder')
                del cross_layer
                with torch.autocast(device_type='cuda', enabled=False):
                    losses = solver.criterion(predictions, targets, epoch=0, step=step,
                        global_step=step, epoch_step=404)
                localization_norm = solver.preflight_content_localization_norm
                solver.scaler.scale(sum(losses.values())).backward()
                expected = solver.sampling_route.last_target.clone()
                torch.distributed.all_reduce(expected)
                expected /= dist_utils.get_world_size()
                torch.testing.assert_close(sampler.grad, expected, atol=1e-7, rtol=1e-5)
                synchronized_parameters = [projection] if sampling_only else [head.content_out[0].weight, projection]
                for parameter in synchronized_parameters:
                    expected = parameter.grad.clone()
                    torch.distributed.all_reduce(expected)
                    expected /= dist_utils.get_world_size()
                    torch.testing.assert_close(parameter.grad, expected, atol=1e-7, rtol=1e-5)
                solver.scaler.unscale_(solver.optimizer)
                families = {prefix: single.gradient_norm(parameter for name, parameter in raw.named_parameters()
                    if name.startswith(prefix)) for prefix in ('backbone.', 'encoder.', 'decoder.', 'frontend.', 'refiner.')}
                if any(value <= 0 for value in families.values()):
                    raise RuntimeError('A required detector family received no gradient')
                encoder_norms = {name: single.gradient_norm(getattr(raw.refiner.heads[0], name).parameters())
                                 for name in ENCODER_PARTS}
                for later_head in raw.refiner.heads[1:]:
                    for name in ENCODER_PARTS:
                        if any(parameter.grad is not None for parameter in getattr(later_head, name).parameters()):
                            raise RuntimeError('A frozen later encoder received gradients')
                if sampling_only:
                    if any(p.requires_grad or p.grad is not None for p in head.parameters()):
                        raise RuntimeError('Frozen identity content received gradients')
                    head_norm = condition_norm = boundary_bias_norm = 0.
                else:
                    head_norm = single.gradient_norm(head.parameters())
                    if head_norm <= 0:
                        raise RuntimeError('Content reconstruction received no gradient')
                    condition_norm = single.gradient_norm(list(head.query_condition.parameters())
                        + list(head.evidence_condition.parameters()) + list(head.gates.parameters()))
                    boundary_bias_norm = single.gradient_norm([head.evidence_condition.bias])
                    if single.gradient_norm([head.evidence_condition.weight]) != 0:
                        raise RuntimeError('Zero content evidence reached its condition weight')
                sampler_norm = single.gradient_norm([sampler])
                torch.nn.utils.clip_grad_norm_(solver.model.parameters(), .1)
                before = solver.successful_updates
                solver.scaler.step(solver.optimizer)
                solver.scaler.update()
                if solver.successful_updates != before + 1:
                    raise RuntimeError('Preflight optimizer update was skipped')
                solver.ema.update(solver.model)
                solver.lr_warmup_scheduler.step()
                counts = validate_cache_counts(diagnostic.report())
                if counts['wide_band']['encode_calls'] <= counts['forwards']:
                    raise RuntimeError('Expected wide evidence checkpoint recomputation during backward')
            solver.active_diagnostic = None
            records.append(dict(step=step + 1, g5_counts=counts, c_calls=1, encoder_candidates=1200,
                content_ablation=mode, g5_dn_exact_layers=6, content_boundary_bias_gradient_norm=boundary_bias_norm,
                input_image_size=list(images.shape[-2:]),
                encoding_image_size=counts['wide_band']['last_encoding_image_size'],
                later_readout_to_first_encoder_gradient_norm=cross_norm,
                first_encoder_full_loss_gradient_norms=encoder_norms, detector_gradient_norms=families,
                sampler_localization_gradient_norm=sampler_norm, content_gradient_norm=head_norm,
                content_condition_gradient_norm=condition_norm,
                content_final_localization_gradient_norm=localization_norm, content_forward=content_stats,
                synchronized_sampler_gradient_matches=True, synchronized_content_g5_gradients_match=True,
                content_frozen_without_gradients=sampling_only))
            del predictions, losses, images, targets
        sampler_change = float((sampler.detach() - initial_sampler).abs().max())
        projection_change = float((projection.detach() - initial_projection).abs().max())
        content_change = max(float((layer.weight.detach() - initial).abs().max())
                             for layer, initial in zip(head.content_out, initial_outputs))
        if (min(sampler_change, projection_change) <= 0
                or (content_change != 0 if sampling_only else content_change <= 0)
                or not any(all(value > 0 for value in row['first_encoder_full_loss_gradient_norms'].values())
                           and row['sampler_localization_gradient_norm'] > 0
                           and (sampling_only or (row['content_condition_gradient_norm'] > 0
                               and row['content_boundary_bias_gradient_norm'] > 0
                               and row['content_final_localization_gradient_norm'] > 0))
                           for row in records[1:])):
            raise RuntimeError('Expected actual ablation-specific updates and live G5/sampler gradients')
        if (G5CacheDiagnostic._owner is not None or WideBandEvidence._owner is not None
                or 'forward' in vars(raw) or 'forward' in vars(ema)):
            raise RuntimeError('A temporary G5 closure leaked beyond its context')
        report = dict(passed=True, rank=dist_utils.get_rank(), steps=records,
            content_ablation=mode, trainable_content_parameters=protocol['trainable_content_parameters'],
            **WIDE_SETTINGS,
            initial_prediction_comparisons=identity, initial_comparisons_required='exact',
            raw_ema_parameter_inference_mode_matched=True, ema_independent=True,
            sampler_max_abs_change=sampler_change, first_g5_projection_max_abs_change=projection_change,
            content_output_max_abs_change=content_change, transient_state_discarded=True,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            initialization=provenance, batch_per_gpu=2, resolutions=list(PREFLIGHT_RESOLUTIONS))
        write_json(output / f'preflight_rank{dist_utils.get_rank()}.json', report)
        ranks = dist_utils.all_gather(report)
        if dist_utils.is_main_process():
            aggregate = dict(passed=True, wide_evidence_passed=True, content_ablation=mode,
                             ranks=ranks, protocol=protocol)
            validate_preflight_report(aggregate, mode)
            write_json(output / 'preflight.json', aggregate)
            print(json.dumps(dict(phase='preflight', passed=True, rank_count=len(ranks))), flush=True)
    except BaseException as error:
        failed = True
        write_json(output / f'preflight_failure_rank{dist_utils.get_rank()}.json', dict(error=repr(error)))
        raise
    finally:
        for handle in handles:
            handle.remove()
        single.cleanup(failed)


def validate_preflight_report(report, content_ablation):
    protocol = training_protocol(content_ablation)
    ranks = report.get('ranks', [])
    expected_sizes = [[size, size] for size in PREFLIGHT_RESOLUTIONS]
    if (not report.get('passed') or not report.get('wide_evidence_passed')
            or report.get('content_ablation') != content_ablation
            or report.get('protocol') != protocol
            or len(ranks) != 8 or {row.get('rank') for row in ranks} != set(range(8))
            or any(not row.get('passed') or row.get('content_ablation') != content_ablation
                or [step.get('step') for step in row.get('steps', [])] != [1, 2, 3]
                or [step.get('input_image_size') for step in row.get('steps', [])] != expected_sizes
                for row in ranks)):
        raise RuntimeError('Matching three-step content-ablation preflight must pass on all eight ranks')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--initialization', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--phase', choices=('preflight', 'train'), required=True)
    parser.add_argument('--content-ablation', choices=CONTENT_ABLATIONS, required=True)
    args = parser.parse_args()
    if args.phase == 'preflight':
        preflight(args)
        return
    output = Path(args.output_dir).resolve()
    report = json.loads((output.parent / 'preflight.json').read_text())
    validate_preflight_report(report, args.content_ablation)
    dist_utils.setup_distributed(seed=0)
    failed = False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Expected one complete eight-GPU node')
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=False)
            write_json(output / 'status.json', dict(status='initializing', completed_epochs=0,
                content_ablation=args.content_ablation, **WIDE_SETTINGS))
        torch.distributed.barrier()
        cfg, _model, provenance = build_fresh_model(args.config, args.initialization, args.content_ablation)
        for key, value in dict(output_dir=str(output), summary_dir=str(output / 'summary'), device='cuda', seed=0).items():
            setattr(cfg, key, value)
            cfg.yaml_cfg[key] = value
        solver = ContentAblationFull120Solver(cfg)
        solver.provenance = provenance
        solver.train()
        if dist_utils.is_main_process():
            (output / 'effective_config.yml').write_text(yaml.safe_dump(cfg.yaml_cfg, sort_keys=False))
            write_json(output / 'provenance.json', dict(provenance, world_size=8,
                total_batch_size=16, validation_total_batch_size=32,
                native_fit_used=False, stage2_rollback=False, preflight_state_discarded=True))
        solver.run_epochs()
        if solver.last_epoch != 119:
            raise RuntimeError('Training did not complete 120 consecutive epochs')
    except BaseException as error:
        failed = True
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=True)
            write_json(output / 'failure.json', dict(error=f'{type(error).__name__}: {error}'))
        raise
    finally:
        single.cleanup(failed)


if __name__ == '__main__':
    main()
