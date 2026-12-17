#!/usr/bin/env python3
"""Train D-FINE with native query selection and the shared wide-band G5 alone."""
import argparse
from contextlib import contextmanager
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

from src.core import YAMLConfig
from src.misc import dist_utils
from src.zoo.dfine.all_layer_strip import DFINEAllLayerStrip
from tools import train_g5_wide_evidence_full120 as wide
from tools import train_query_full80 as native
from tools.train_boundary_query import write_json

POLICY = dict(method='g5_wide_only_scratch120', epochs=120,
    detector_supervision='all_original_weighted_losses', gradient_route='native_full_loss',
    query_selection='native_encoder_classification_top300', native_initial_reference_detach=True,
    frontend=False, first_sampling_head=False, boundary_content=False, ddf=False,
    **wide.SETTINGS, **wide.WIDE_SETTINGS, stage2_rollback=False, native_fit_used=False,
    shared_evidence_detached=False, unused_later_encoders_frozen=True, ema_clock='attempt',
    pretrained_detector_loaded=False, save_every_epoch=True,
    scheduler_clock='completed_epochs', augmentation_stop_epoch=72)


def validate_protocol(cfg):
    data = cfg.yaml_cfg
    decoder = data['DFINETransformer']
    if (cfg.resume is not None or cfg.tuning is not None or cfg.last_epoch != -1
            or cfg.epochs != 120 or data['seed'] != 0 or data['model'] != 'DFINEAllLayerStrip'
            or decoder['num_queries'] != 300 or decoder['num_layers'] != 6
            or decoder['reg_max'] != 32 or decoder.get('query_select_method') != 'default'
            or decoder.get('learn_query_content') or decoder.get('pre_reference_grad')
            or data['DFINECriterion']['weight_dict']['loss_ddf'] != 0
            or data['train_dataloader']['total_batch_size'] != 16
            or data['val_dataloader']['total_batch_size'] != 32):
        raise ValueError('Unexpected G5-only training or native query configuration')
    for section, settings in [('g5_shared_training', wide.SETTINGS), ('g5_wide_training', wide.WIDE_SETTINGS)]:
        if any(data[section].get(key) != value for key, value in settings.items()):
            raise ValueError(f'Unexpected {section} settings')


def load_common_state(model, state):
    required = set(model.state_dict())
    removed = sorted(set(state) - required)
    missing = sorted(required - set(state))
    if missing or any(not key.startswith(('frontend.', 'first_sampling_head.')) for key in removed):
        raise ValueError(f'Unexpected initialization keys: missing={missing}, discarded={removed}')
    model.load_state_dict({key: state[key] for key in required}, strict=True)
    return removed


def build_fresh_model(config, initialization):
    cfg = YAMLConfig(str(config))
    validate_protocol(cfg)
    state = torch.load(initialization, map_location='cpu', weights_only=False)
    if (state.get('checkpoint_role') != native.INITIALIZATION_ROLE
            or state.get('optimization_steps') != 0 or state.get('seed') != 0
            or state.get('variant') != 'sampling' or len(state.get('model', {})) != 1272
            or any(key in state for key in ('ema', 'optimizer', 'lr_scheduler', 'scaler'))):
        raise ValueError('Expected the 1272-tensor, zero-update sampling initialization')
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = cfg.model
    if type(model) is not DFINEAllLayerStrip:
        raise ValueError('Expected the native all-layer strip detector')
    removed = load_common_state(model, state['model'])
    frozen = wide.freeze_unused_encoders(model)
    if frozen != 249920:
        raise ValueError(f'Unexpected unused encoder parameter count {frozen}')
    return cfg, model, dict(initialization=str(Path(initialization).resolve()),
        checkpoint_role=native.INITIALIZATION_ROLE, optimization_steps=0, seed=0, strict_load=True,
        source_state_tensors=1272, state_tensors=len(model.state_dict()), missing_keys=[],
        discarded_keys=removed, detector_checkpoint=None, frozen_unused_encoder_parameters=frozen,
        backbone_source=state.get('backbone_pretrained', state.get('backbone_source', state.get('backbone_checkpoint'))),
        training_protocol=POLICY)


class WideOnlySolver(native.Full80Solver):
    evaluate_components = wide.WideEvidenceFull120Solver.evaluate_components
    run_epochs = wide.WideEvidenceFull120Solver.run_epochs

    def train(self):
        super().train()
        raw, ema = dist_utils.de_parallel(self.model), self.ema.module
        ema_state = ema.state_dict()
        if any(value.data_ptr() == ema_state[key].data_ptr() or not torch.equal(value, ema_state[key])
               for key, value in raw.state_dict().items() if value.numel()):
            raise RuntimeError('Expected independent, identical initial raw/EMA state')
        if (self.optimizer.state or self.last_epoch != -1 or self.ema.updates != 0
                or self.scaler.get_scale() != 256 or self.lr_warmup_scheduler.last_step != 0
                or self.lr_scheduler.last_epoch != 0 or len(self.train_dataloader) != 404):
            raise ValueError('Unexpected startup counters or attempt budget')
        self.lr_scheduler = wide.install_late_cosine_scheduler(self.optimizer, self.lr_warmup_scheduler, self.cfg)
        self.successful_updates = 0
        self.optimizer.register_step_post_hook(self.record_step)
        if dist_utils.is_main_process():
            write_json(self.output_dir / 'gradient_protocol.json', POLICY)

    def record_step(self, *_args):
        self.successful_updates += 1
        if self.successful_updates <= 3 and dist_utils.is_main_process():
            row = dict(successful_updates=self.successful_updates, method=POLICY['method'],
                       g5_counts=wide.validate_cache_counts(self.active_diagnostic.report()))
            write_json(self.output_dir / 'startup_updates.json', row)
            print(json.dumps(dict(phase='actual_optimizer_step', successful_updates=self.successful_updates)), flush=True)

    def save_checkpoints(self, record, improved):
        # The shared loop also writes this record to metrics/status after saving.
        record['checkpoint_role'] = POLICY['method']
        rank_rng = dist_utils.all_gather(wide.capture_rank_rng(self))
        if dist_utils.is_main_process():
            state = self.state_dict()
            state.update(record, initialization=self.provenance, training_protocol=POLICY, rank_rng=rank_rng,
                         checkpoint_encoding=True)
            for filename in [f'epoch_{self.last_epoch + 1:03d}.pth', 'last.pth',
                             *[f'best_{name}.pth' for name, better in improved.items() if better]]:
                torch.save(state, self.output_dir / filename)


@contextmanager
def observe_top300(decoder, observed):
    select = decoder._select_topk

    def checked(memory, logits, anchors, topk):
        result = select(memory, logits, anchors, topk)
        if topk != 300:
            raise RuntimeError('Expected 300 native encoder queries')
        indices = logits.max(-1).values.topk(300, dim=1).indices.unsqueeze(-1)
        for source, selected in zip((memory, logits, anchors), result):
            if selected is not None and not torch.equal(selected, source.gather(1, indices.expand_as(selected))):
                raise RuntimeError('Native query selection differs from encoder classification top300')
        observed['native_top300_calls'] += 1
        return result

    with patch.object(decoder, '_select_topk', checked):
        yield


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
        solver = WideOnlySolver(cfg)
        solver.train()
        raw, ema = dist_utils.de_parallel(solver.model), solver.ema.module
        projection = raw.refiner.heads[0].projection.weight
        initial_projection = projection.detach().clone()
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
                wide.validate_cache_counts(diagnostic.report())
            with wide.wide_training_context(ema) as diagnostic:
                ema_outputs = ema(eval_images)
                wide.validate_cache_counts(diagnostic.report())
            identity = {pair: {key: dict(exact=torch.equal(outputs[key], on[key]),
                        max_abs_diff=float((outputs[key] - on[key]).abs().max()))
                        for key in ('pred_boxes', 'pred_logits')}
                        for pair, outputs in [('baseline_wide', baseline), ('raw_ema', ema_outputs)]}
            write_json(output / f'preflight_initial_predictions_rank{dist_utils.get_rank()}.json',
                dict(comparisons=identity, raw_ema_parameter_inference_mode_matched=True,
                     required_comparison='exact'))
            mismatches = [f'{pair}.{key}' for pair, values in identity.items()
                          for key, value in values.items() if not value['exact']]
            if mismatches:
                raise RuntimeError(f'Initial prediction identity failed for {mismatches}: {identity}')
        del baseline, on, ema_outputs, eval_images

        observed = {}
        def capture_late(_module, inputs):
            observed['late_score_input'] = inputs[0]
        def verify_dn(_module, inputs, result):
            distribution = inputs[5]
            dn = distribution['num_denoising']
            if dn <= 0 or not torch.equal(result[:, :dn], distribution['pred_corners'][:, :dn]):
                raise RuntimeError('Shared G5 changed the native DN prefix')
            observed['g5_dn_checks'] += 1
        handles.extend((
            raw.refiner.heads[-1].score_head.register_forward_pre_hook(capture_late),
            raw.refiner.register_forward_hook(verify_dn)))
        records = []
        solver.model.train()
        solver.criterion.train()
        for step, resolution in enumerate(wide.PREFLIGHT_RESOLUTIONS):
            if step:
                images, targets = batch(resolution)
            observed.clear()
            observed.update(native_top300_calls=0, g5_dn_checks=0)
            solver.optimizer.zero_grad(set_to_none=True)
            with wide.wide_training_context(raw) as diagnostic:
                solver.active_diagnostic = diagnostic
                with observe_top300(raw.decoder, observed), torch.autocast(device_type='cuda'):
                    predictions = solver.model(images, targets=targets)
                counts = wide.validate_cache_counts(diagnostic.report())
                if observed['native_top300_calls'] != 1 or observed['g5_dn_checks'] != 6:
                    raise RuntimeError('Expected one native top300 selection and six unchanged DN prefixes')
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
                solver.scaler.scale(sum(losses.values())).backward()
                for parameter in (projection, raw.refiner.heads[-1].score_head[-1].weight):
                    expected = parameter.grad.clone()
                    torch.distributed.all_reduce(expected)
                    expected /= dist_utils.get_world_size()
                    torch.testing.assert_close(parameter.grad, expected, atol=1e-7, rtol=1e-5)
                solver.scaler.unscale_(solver.optimizer)
                families = {prefix: wide.single.gradient_norm(parameter for name, parameter in raw.named_parameters()
                    if name.startswith(prefix)) for prefix in ('backbone.', 'encoder.', 'decoder.', 'refiner.')}
                if any(value <= 0 for value in families.values()):
                    raise RuntimeError('A required detector family received no gradient')
                encoder_norms = {name: wide.single.gradient_norm(getattr(raw.refiner.heads[0], name).parameters())
                                 for name in wide.ENCODER_PARTS}
                for later_head in raw.refiner.heads[1:]:
                    for name in wide.ENCODER_PARTS:
                        if any(parameter.grad is not None for parameter in getattr(later_head, name).parameters()):
                            raise RuntimeError('A frozen later encoder received gradients')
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
            records.append(dict(step=step + 1, g5_counts=counts, native_top300_calls=1, g5_dn_exact_layers=6,
                input_image_size=list(images.shape[-2:]),
                encoding_image_size=counts['wide_band']['last_encoding_image_size'],
                later_readout_to_first_encoder_gradient_norm=cross_norm,
                first_encoder_full_loss_gradient_norms=encoder_norms, detector_gradient_norms=families,
                synchronized_g5_gradients_match=True))
            del predictions, losses, images, targets
        projection_change = float((projection.detach() - initial_projection).abs().max())
        if projection_change <= 0 or not any(
                min(row['first_encoder_full_loss_gradient_norms'].values()) > 0 for row in records[1:]):
            raise RuntimeError('Expected live first-encoder gradients and an actual parameter update')
        if (wide.G5CacheDiagnostic._owner is not None or wide.WideBandEvidence._owner is not None
                or 'forward' in vars(raw) or 'forward' in vars(ema)):
            raise RuntimeError('A temporary G5 closure leaked beyond its context')
        report = dict(passed=True, rank=dist_utils.get_rank(), steps=records,
            **wide.WIDE_SETTINGS,
            initial_prediction_comparisons=identity, initial_comparisons_required='exact',
            raw_ema_parameter_inference_mode_matched=True, ema_independent=True,
            first_g5_projection_max_abs_change=projection_change, transient_state_discarded=True,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            initialization=provenance, batch_per_gpu=2, resolutions=list(wide.PREFLIGHT_RESOLUTIONS))
        write_json(output / f'preflight_rank{dist_utils.get_rank()}.json', report)
        ranks = dist_utils.all_gather(report)
        if dist_utils.is_main_process():
            write_json(output / 'preflight.json', dict(passed=True, wide_evidence_passed=True,
                       ranks=ranks, protocol=POLICY))
            print(json.dumps(dict(phase='preflight', passed=True, rank_count=len(ranks))), flush=True)
    except BaseException as error:
        failed = True
        write_json(output / f'preflight_failure_rank{dist_utils.get_rank()}.json', dict(error=repr(error)))
        raise
    finally:
        for handle in handles:
            handle.remove()
        wide.single.cleanup(failed)


def validate_preflight_report(report):
    if (not report.get('passed') or not report.get('wide_evidence_passed')
            or report.get('protocol', {}).get('method') != POLICY['method']
            or any(report.get('protocol', {}).get(key) != value for key, value in wide.WIDE_SETTINGS.items())
            or len(report.get('ranks', [])) != 8 or not all(row['passed'] for row in report['ranks'])):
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
            write_json(output / 'status.json', dict(status='initializing', completed_epochs=0, **wide.WIDE_SETTINGS))
        torch.distributed.barrier()
        cfg, _model, provenance = build_fresh_model(args.config, args.initialization)
        for key, value in dict(output_dir=str(output), summary_dir=str(output / 'summary'), device='cuda', seed=0).items():
            setattr(cfg, key, value)
            cfg.yaml_cfg[key] = value
        solver = WideOnlySolver(cfg)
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
        wide.single.cleanup(failed)


if __name__ == '__main__':
    main()
