#!/usr/bin/env python3
"""Train native Top300 Q with six shared wide-band G5 refinements for 120 epochs."""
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
from tools import train_query_full80 as native
from tools.train_boundary_query import write_json

ABLATION = dict(variant='g5_q', c_selection=False, g5=True)
POLICY = dict(wide.POLICY, method='g5_q_scratch120', **ABLATION, seed=0, encoder_candidates=300,
              query_selection='native_top300', content_evidence='native_top300_boundary_evidence_live',
              ema_clock='attempt', ddf=False)


def validate_protocol(cfg, variant='sampling'):
    wide.validate_protocol(cfg, variant)
    decoder = cfg.yaml_cfg['DFINETransformer']
    if (cfg.yaml_cfg.get('query_ablation') != ABLATION
            or decoder.get('query_select_method', 'default') != 'default'
            or decoder.get('learn_query_content') or decoder.get('pre_reference_grad')):
        raise ValueError('Expected native Top300 selection, detached query inputs and G5+Q')


def build_fresh_model(config, initialization):
    from tools.query_g5_ablation import configure_g5_query_ablation

    if wide.G5CacheDiagnostic._owner is not None or wide.WideBandEvidence._owner is not None:
        raise RuntimeError('Construct fresh models outside temporary evidence contexts')
    with patch.object(native, 'validate_protocol', validate_protocol):
        cfg, source, provenance = native.build_fresh_model(config, initialization, 'sampling')
    original = set(source.state_dict())
    if len(original) != 1272:
        raise ValueError('Expected exactly 1272 strictly loaded initialization tensors')
    model = configure_g5_query_ablation(source)
    keys = set(model.state_dict())
    removed, added = original - keys, keys - original
    if (len(removed) != 6 or not all(k.startswith('frontend.') for k in removed)
            or any(k.startswith('frontend.') and not k.startswith('frontend.projection.') for k in keys)
            or len(added) != 12 or not all(k.startswith('boundary_content.') for k in added)
            or len(model.refiner.heads) != 6):
        raise ValueError('Unexpected G5+Q state after removing C and installing content')
    head = model.boundary_content.head
    if (sum(p.numel() for p in head.parameters()) != 75936
            or any(layer.weight.count_nonzero() for layer in head.content_out)
            or model.first_sampling_head.projection.weight.count_nonzero()):
        raise ValueError('Expected zero-output first sampling and 75936-parameter content head')
    frozen = wide.freeze_unused_encoders(model)
    if frozen != 249920:
        raise ValueError(f'Unexpected unused encoder parameter count {frozen}')
    cfg._model = model
    provenance.update(**ABLATION, initialization_variant='sampling', source_state_tensors=len(original),
        state_tensors=len(keys), retained_common_state_tensors=len(keys & original),
        discarded_keys=sorted(removed), added_keys=sorted(added), frozen_unused_encoder_parameters=frozen,
        content_head_seed=0, content_head_parameters=75936, training_protocol=POLICY)
    return cfg, model, provenance


class G5QSolver(wide.WideEvidenceFull120Solver):
    def train(self):
        super().train()
        if dist_utils.is_main_process():
            write_json(self.output_dir / 'gradient_protocol.json', POLICY)

    def save_checkpoints(self, record, improved):
        # The shared loop writes this same dictionary to metrics and status after saving.
        record.update(checkpoint_role=POLICY['method'], **ABLATION)
        rank_rng = dist_utils.all_gather(wide.capture_rank_rng(self))
        if dist_utils.is_main_process():
            state = self.state_dict()
            state.update(record, initialization=self.provenance, training_protocol=POLICY,
                         rank_rng=rank_rng, checkpoint_encoding=True)
            for filename in [f'epoch_{self.last_epoch + 1:03d}.pth', 'last.pth',
                             *[f'best_{name}.pth' for name, better in improved.items() if better]]:
                torch.save(state, self.output_dir / filename)


def check_native_queries(_module, inputs, result):
    memory, logits = inputs[:2]
    indices = logits.max(-1).values.topk(300, dim=1).indices
    if (not torch.equal(result['pool']['ids'], indices)
            or not torch.equal(result['enc_logits'], logits.gather(1, indices.unsqueeze(-1).expand_as(result['enc_logits'])))
            or not torch.equal(result['content'], memory.gather(1, indices.unsqueeze(-1).expand_as(result['content'])))
            or result['content'].requires_grad or result['boxes_unact'].requires_grad):
        raise RuntimeError('Native Top300 order, selected logits or query input detach changed')


def check_supervision(outputs):
    enc = outputs['enc_aux_outputs']
    if (len(enc) != 1 or 'selected_indices' in outputs['enc_meta']
            or any(enc[0][key].shape[:2] != (2, 300) for key in ('pred_logits', 'pred_boxes'))
            or outputs['pred_logits'].shape[:2] != (2, 300)
            or len(outputs['aux_outputs']) != 5 or len(outputs['dn_outputs']) != 6):
        raise RuntimeError('Expected the original 300 encoder candidates, decoder and DN supervision')


def preflight(args):
    """Three real AMP/DDP updates; this process never enters the real training loop."""
    dist_utils.setup_distributed(seed=0)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    failed = False
    handles = []
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Preflight requires eight GPU ranks')
        cfg, _model, provenance = build_fresh_model(args.config, args.initialization)
        cfg.output_dir, cfg.summary_dir, cfg.device = str(output / 'probe_runtime'), str(output / 'probe_runtime/summary'), 'cuda'
        solver = G5QSolver(cfg)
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

        images, targets = batch(wide.PREFLIGHT_RESOLUTIONS[0])
        eval_images = F.interpolate(images, size=(640, 640), mode='bilinear', align_corners=False)
        raw.eval()
        ema.eval()
        # EMA parameters are frozen. Match the real evaluate_components path:
        # even under no_grad, trainable raw parameters can choose a numerically
        # different inference kernel (observed FP32 logit delta 9.54e-7 on CPU).
        with wide.evaluation_parameters(raw), torch.no_grad():
            with wide.G5CacheDiagnostic(raw, 'baseline', checkpoint_encoding=True):
                baseline = raw(eval_images)
            with wide.wide_training_context(raw) as diagnostic:
                on = raw(eval_images)
                raw.boundary_content.enabled = False
                if not ema.boundary_content.enabled:
                    raise RuntimeError('Raw enable flag leaked into EMA')
                off = raw(eval_images)
                raw.boundary_content.enabled = True
                wide.validate_cache_counts(diagnostic.report())
            with wide.wide_training_context(ema) as diagnostic:
                ema_outputs = ema(eval_images)
                wide.validate_cache_counts(diagnostic.report())
            identity = wide.initial_prediction_comparisons(baseline, on, off, ema_outputs)
            write_json(output / f'preflight_initial_predictions_rank{dist_utils.get_rank()}.json',
                dict(comparisons=identity, raw_ema_parameter_inference_mode_matched=True,
                     required_comparison='exact'))
            mismatches = [f'{pair}.{key}' for pair, values in identity.items()
                          for key, value in values.items() if not value['exact']]
            if mismatches:
                raise RuntimeError(f'Initial prediction identity failed for {mismatches}: {identity}')
        del baseline, on, off, ema_outputs, eval_images

        observed = {}
        def checked_frontend(module, inputs, result):
            check_native_queries(module, inputs, result)
            observed['native_top300_calls'] += 1

        def observe_sampling(event, payload):
            if event == 'first_attention':
                dn = payload['num_denoising']
                if dn <= 0 or not torch.equal(payload['original_locations'][:, :dn], payload['locations'][:, :dn]):
                    raise RuntimeError('First sampling changed native DN locations')
                observed['sampling_dn_checks'] += 1

        raw.first_sampling_observer = observe_sampling
        def capture_late(_module, inputs):
            observed['late_score_input'] = inputs[0]
        def verify_dn(_module, inputs, result):
            distribution = inputs[5]
            dn = distribution['num_denoising']
            if dn <= 0 or not torch.equal(result[:, :dn], distribution['pred_corners'][:, :dn]):
                raise RuntimeError('Shared G5 changed the native DN prefix')
            observed['g5_dn_checks'] += 1
        handles.extend((raw.frontend.register_forward_hook(checked_frontend),
            raw.refiner.heads[-1].score_head.register_forward_pre_hook(capture_late),
            raw.refiner.register_forward_hook(verify_dn)))
        records = []
        solver.model.train()
        solver.criterion.train()
        for step, resolution in enumerate(wide.PREFLIGHT_RESOLUTIONS):
            if step:
                images, targets = batch(resolution)
            observed.clear()
            observed.update(native_top300_calls=0, sampling_dn_checks=0, g5_dn_checks=0)
            solver.optimizer.zero_grad(set_to_none=True)
            with wide.wide_training_context(raw) as diagnostic:
                solver.active_diagnostic = diagnostic
                with torch.autocast(device_type='cuda'):
                    predictions = solver.model(images, targets=targets)
                counts = wide.validate_cache_counts(diagnostic.report())
                content_stats = single.content_diagnostics(raw)
                check_supervision(predictions)
                if (observed['native_top300_calls'] != 1 or observed['sampling_dn_checks'] != 1 or observed['g5_dn_checks'] != 6
                        or not all(content_stats.get(key) for key in ('dn_exact', 'evidence_live', 'content_live'))):
                    raise RuntimeError('Expected native Top300 once, six unchanged DN prefixes, live content and evidence')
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
                for parameter in (head.content_out[0].weight, projection):
                    expected = parameter.grad.clone()
                    torch.distributed.all_reduce(expected)
                    expected /= dist_utils.get_world_size()
                    torch.testing.assert_close(parameter.grad, expected, atol=1e-7, rtol=1e-5)
                solver.scaler.unscale_(solver.optimizer)
                families = {prefix: single.gradient_norm(parameter for name, parameter in raw.named_parameters()
                    if name.startswith(prefix)) for prefix in ('backbone.', 'encoder.', 'decoder.', 'frontend.', 'refiner.')}
                if any(value <= 0 for name, value in families.items() if step or name != 'frontend.'):
                    raise RuntimeError('A required detector family received no gradient')
                encoder_norms = {name: single.gradient_norm(getattr(raw.refiner.heads[0], name).parameters())
                                 for name in wide.ENCODER_PARTS}
                for later_head in raw.refiner.heads[1:]:
                    for name in wide.ENCODER_PARTS:
                        if any(parameter.grad is not None for parameter in getattr(later_head, name).parameters()):
                            raise RuntimeError('A frozen later encoder received gradients')
                head_norm = single.gradient_norm(head.parameters())
                if head_norm <= 0:
                    raise RuntimeError('Content reconstruction received no gradient')
                sampler_norm = single.gradient_norm([sampler])
                condition_norm = single.gradient_norm(list(head.query_condition.parameters())
                    + list(head.evidence_condition.parameters()) + list(head.gates.parameters()))
                torch.nn.utils.clip_grad_norm_(solver.model.parameters(), .1)
                before = solver.successful_updates
                solver.scaler.step(solver.optimizer)
                solver.scaler.update()
                if solver.successful_updates != before + 1:
                    raise RuntimeError('Preflight optimizer update was skipped')
                solver.ema.update(solver.model)
                solver.lr_warmup_scheduler.step()
                counts = wide.validate_cache_counts(diagnostic.report())
                if counts['wide_band']['encode_calls'] <= counts['forwards']:
                    raise RuntimeError('Expected wide evidence checkpoint recomputation during backward')
            solver.active_diagnostic = None
            records.append(dict(step=step + 1, g5_counts=counts, native_top300_calls=1, encoder_candidates=300, sampling_dn_exact=True, g5_dn_exact_layers=6,
                input_image_size=list(images.shape[-2:]),
                encoding_image_size=counts['wide_band']['last_encoding_image_size'],
                later_readout_to_first_encoder_gradient_norm=cross_norm,
                first_encoder_full_loss_gradient_norms=encoder_norms, detector_gradient_norms=families,
                sampler_localization_gradient_norm=sampler_norm, content_gradient_norm=head_norm,
                content_condition_gradient_norm=condition_norm,
                content_final_localization_gradient_norm=localization_norm, content_forward=content_stats,
                synchronized_sampler_gradient_matches=True, synchronized_content_g5_gradients_match=True))
            del predictions, losses, images, targets
        sampler_change = float((sampler.detach() - initial_sampler).abs().max())
        projection_change = float((projection.detach() - initial_projection).abs().max())
        content_change = max(float((layer.weight.detach() - initial).abs().max())
                             for layer, initial in zip(head.content_out, initial_outputs))
        if (min(sampler_change, projection_change, content_change) <= 0
                or not any(all(value > 0 for value in row['first_encoder_full_loss_gradient_norms'].values())
                           and row['content_condition_gradient_norm'] > 0
                           and row['content_final_localization_gradient_norm'] > 0
                           and row['sampler_localization_gradient_norm'] > 0 for row in records[1:])):
            raise RuntimeError('Expected actual updates and live encoder/content/sampler training after zero init')
        if (wide.G5CacheDiagnostic._owner is not None or wide.WideBandEvidence._owner is not None
                or 'forward' in vars(raw) or 'forward' in vars(ema)):
            raise RuntimeError('A temporary G5 closure leaked beyond its context')
        report = dict(passed=True, rank=dist_utils.get_rank(), steps=records,
            **wide.WIDE_SETTINGS,
            initial_prediction_comparisons=identity, initial_comparisons_required='exact',
            raw_ema_parameter_inference_mode_matched=True, ema_independent=True,
            sampler_max_abs_change=sampler_change, first_g5_projection_max_abs_change=projection_change,
            content_output_max_abs_change=content_change, transient_state_discarded=True,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            initialization=provenance, batch_per_gpu=2, resolutions=list(wide.PREFLIGHT_RESOLUTIONS))
        write_json(output / f'preflight_rank{dist_utils.get_rank()}.json', report)
        ranks = dist_utils.all_gather(report)
        if dist_utils.is_main_process():
            write_json(output / 'preflight.json', dict(passed=True, g5_q_passed=True, wide_evidence_passed=True,
                       ranks=ranks, protocol=POLICY))
            print(json.dumps(dict(phase='preflight', passed=True, rank_count=len(ranks))), flush=True)
    except BaseException as error:
        failed = True
        write_json(output / f'preflight_failure_rank{dist_utils.get_rank()}.json', dict(error=repr(error)))
        raise
    finally:
        for handle in handles:
            handle.remove()
        single.cleanup(failed)


def validate_preflight_report(report):
    if (not report.get('g5_q_passed') or not report.get('passed') or not report.get('wide_evidence_passed')
            or report.get('protocol') != POLICY
            or sorted(row['rank'] for row in report.get('ranks', [])) != list(range(8))
            or not all(row.get('passed') and
                       [(step.get('step'), step.get('input_image_size'), step.get('encoding_image_size'),
                         step.get('encoder_candidates')) for step in row.get('steps', [])]
                       == [(i, [size, size], [size, size], 300)
                           for i, size in enumerate(wide.PREFLIGHT_RESOLUTIONS, 1)]
                       for row in report['ranks'])):
        raise RuntimeError('Three-step wide-evidence preflight must pass on all eight ranks')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--initialization', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--phase', choices=('preflight', 'train'), required=True)
    args = parser.parse_args()
    if args.phase == 'preflight':
        preflight(args)
        return
    output = Path(args.output_dir).resolve()
    report = json.loads((output.parent / 'preflight.json').read_text())
    validate_preflight_report(report)
    dist_utils.setup_distributed(seed=0)
    failed = False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Expected one complete eight-GPU node')
        if dist_utils.is_main_process():
            output.mkdir(parents=True, exist_ok=False)
            write_json(output / 'status.json', dict(status='initializing', completed_epochs=0, **ABLATION, **wide.WIDE_SETTINGS))
        torch.distributed.barrier()
        cfg, _model, provenance = build_fresh_model(args.config, args.initialization)
        for key, value in dict(output_dir=str(output), summary_dir=str(output / 'summary'), device='cuda', seed=0).items():
            setattr(cfg, key, value)
            cfg.yaml_cfg[key] = value
        solver = G5QSolver(cfg)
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
