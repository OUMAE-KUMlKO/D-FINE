#!/usr/bin/env python3
"""Fresh full80 detector training with C-conditioned content before the first G5."""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.misc import dist_utils
from tools import train_query_full80 as native
from tools.final_only_sampling_gradient import FinalOnlySamplingGradient
from tools.query_boundary_content_live import install_boundary_content
from tools.train_boundary_query import write_json

ORIGINAL_BUILD = native.build_fresh_model
POLICY = dict(method='boundary_conditioned_multiscale_content_scratch80', epochs=80,
    detector_supervision='all_original_weighted_losses',
    content_supervision='all_original_weighted_losses_through_actual_detector_forward',
    sampler_supervision='original_weighted_final_loss_bbox_plus_loss_giou',
    gradient_route='replace_only_original_sampler_leaf_gradient_before_DDP_and_global_clipping',
    trained_detector_checkpoint=None, native_initial_reference_detach=True,
    new_content_head_parameters=75936, content_position='after_first_Gate_FFN_before_pre_box_and_first_G5',
    content_queries='ordinary_300_only_DN_prefix_unchanged',
    content_evidence='correct_selected_C_boundary_evidence_live',
    content_values='native_first_attention_three_scale_weighted_values_live_no_extra_sampling',
    new_auxiliary_loss=False, short_probe_weights_loaded=False)


def content_diagnostics(raw):
    return {key: float(value) if isinstance(value, torch.Tensor) else value
            for key, value in raw.boundary_content.last_stats.items()}


def build_fresh_model(config, initialization, variant='sampling'):
    cfg, model, provenance = ORIGINAL_BUILD(config, initialization, variant)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        install_boundary_content(model)
    head = model.boundary_content.head
    count = sum(parameter.numel() for parameter in head.parameters())
    if count != 75936 or any(bool(layer.weight.count_nonzero()) for layer in head.content_out):
        raise ValueError('Expected the approved 75936-parameter, zero-output reconstruction head')
    provenance.update(content_head_seed=0, content_head_parameters=count,
        combined_state_tensors=len(model.state_dict()), content_head_initialization='fresh_zero_output',
        content_weights_from_probe=False, training_protocol=POLICY)
    return cfg, model, provenance


class BoundaryContentSolver(native.Full80Solver):
    def train(self):
        super().train()
        raw = dist_utils.de_parallel(self.model)
        if (raw.frontend.content_head is not None or getattr(raw, 'second_sampling_head', None) is not None
                or getattr(raw, 'g5_query_feedback_head', None) is not None
                or not raw.first_sampling_enabled or getattr(raw.decoder, 'pre_reference_grad', False)
                or not raw.boundary_content.enabled):
            raise ValueError('Expected C + first sampling + new content + original six G5 layers')
        self.sampling_route = FinalOnlySamplingGradient(raw.first_sampling_head.projection.weight)
        self.sampling_route.__enter__()
        self.route_hook = self.criterion.register_forward_hook(self.prepare_sampling_gradient)
        self.successful_updates = 0
        self.step_hook = self.optimizer.register_step_post_hook(self.record_step)
        if dist_utils.is_main_process():
            write_json(self.output_dir/'gradient_protocol.json', POLICY)

    def prepare_sampling_gradient(self, _criterion, _inputs, losses):
        if torch.is_grad_enabled():
            scale = self.scaler.get_scale()
            if not getattr(self, 'preflight_observe_content', False):
                self.sampling_route.prepare(losses, scale)
                return
            route = self.sampling_route
            if route.pending is not None:
                raise RuntimeError('Previous sampler gradient was not consumed')
            head = dist_utils.de_parallel(self.model).boundary_content.head
            route.preparing = True
            try:
                gradients = torch.autograd.grad((losses['loss_bbox']+losses['loss_giou'])*scale,
                    [route.weight, *[layer.weight for layer in head.content_out]], retain_graph=True)
            finally:
                route.preparing = False
            route.pending = gradients[0].detach()
            route.last_target = route.pending
            content_gradients = [gradient.detach().float()/scale for gradient in gradients[1:]]
            if not all(bool(torch.isfinite(gradient).all()) for gradient in content_gradients):
                raise RuntimeError('Content final-localization gradient is not finite')
            self.preflight_content_localization_norm = float(sum(
                gradient.square().sum() for gradient in content_gradients).sqrt())

    def record_step(self, *_args):
        self.successful_updates += 1
        if self.successful_updates <= 3 and dist_utils.is_main_process():
            raw = dist_utils.de_parallel(self.model)
            row = dict(successful_updates=self.successful_updates,
                gradient_replacements=self.sampling_route.replacements,
                sampler_weight_norm=float(self.sampling_route.weight.detach().norm()),
                scaled_localization_gradient_norm=float(self.sampling_route.last_target.norm()),
                content_output_weight_norm=float(sum(layer.weight.detach().float().square().sum()
                    for layer in raw.boundary_content.head.content_out).sqrt()),
                content_forward=content_diagnostics(raw))
            write_json(self.output_dir/'startup_updates.json', row)
            print(json.dumps(dict(phase='actual_optimizer_step', **row)), flush=True)


def cleanup(failed):
    if failed and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    else:
        dist_utils.cleanup()


def gradient_norm(parameters):
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not gradients or not all(bool(torch.isfinite(gradient).all()) for gradient in gradients):
        raise RuntimeError('Missing or nonfinite gradients')
    return float(sum(gradient.detach().float().square().sum() for gradient in gradients).sqrt())


def preflight(args):
    dist_utils.setup_distributed(seed=0)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    failed = False
    try:
        if dist_utils.get_world_size() != 8:
            raise ValueError('Preflight requires eight GPU ranks')
        cfg, model, provenance = build_fresh_model(args.config, args.initialization)
        cfg.output_dir = str(output/'probe_runtime')
        cfg.summary_dir = str(output/'probe_runtime/summary')
        cfg.device = 'cuda'
        solver = BoundaryContentSolver(cfg)
        solver.train()
        solver.preflight_observe_content = True
        raw = dist_utils.de_parallel(solver.model)
        head = raw.boundary_content.head
        sampler = raw.first_sampling_head.projection.weight
        initial_sampler = sampler.detach().clone()
        initial_outputs = [layer.weight.detach().clone() for layer in head.content_out]
        ema = solver.ema.module
        if (ema.boundary_content is raw.boundary_content or ema.boundary_content.head is head
                or next(ema.boundary_content.head.parameters()).data_ptr() == next(head.parameters()).data_ptr()):
            raise RuntimeError('EMA content reconstruction must be independent')
        ema.load_state_dict(raw.state_dict(), strict=True)
        solver.train_dataloader.set_epoch(0)
        solver.train_dataloader.sampler.set_epoch(0)
        iterator = iter(solver.train_dataloader)
        images, targets = next(iterator)
        images = F.interpolate(images.to(solver.device), size=(800, 800), mode='bilinear', align_corners=False)
        targets = [{key: value.to(solver.device) if isinstance(value, torch.Tensor) else value
                    for key, value in target.items()} for target in targets]
        raw.eval()
        # Native eval positional encodings are fixed at 640; training probe stays 800.
        eval_images = F.interpolate(images, size=(640, 640), mode="bilinear", align_corners=False)
        with torch.no_grad():
            on = raw(eval_images)
            raw.boundary_content.enabled = False
            if not ema.boundary_content.enabled:
                raise RuntimeError('Raw enable flag leaked to EMA')
            off = raw(eval_images)
            raw.boundary_content.enabled = True
            identity = {key: bool(torch.equal(on[key], off[key])) for key in ('pred_boxes', 'pred_logits')}
            if not all(identity.values()):
                raise RuntimeError('Zero-output reconstruction failed exact detector identity')
            del on, off, eval_images
        records = []
        solver.model.train()
        solver.criterion.train()
        for step in range(3):
            if step:
                images, targets = next(iterator)
                images = F.interpolate(images.to(solver.device), size=(800, 800), mode='bilinear', align_corners=False)
                targets = [{key: value.to(solver.device) if isinstance(value, torch.Tensor) else value
                            for key, value in target.items()} for target in targets]
            solver.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda'):
                predictions = solver.model(images, targets=targets)
            content_stats = content_diagnostics(raw)
            if (not content_stats.get('dn_exact', False) or not content_stats.get('evidence_live', False)
                    or not content_stats.get('content_live', False)):
                raise RuntimeError('Expected unchanged DN prefix and live evidence/content gradients')
            with torch.autocast(device_type='cuda', enabled=False):
                losses = solver.criterion(predictions, targets, epoch=0, step=step,
                                          global_step=step, epoch_step=404)
            localization_norm = solver.preflight_content_localization_norm
            solver.scaler.scale(sum(losses.values())).backward()
            expected = solver.sampling_route.last_target.clone()
            torch.distributed.all_reduce(expected)
            expected /= dist_utils.get_world_size()
            torch.testing.assert_close(sampler.grad, expected, atol=1e-7, rtol=1e-5)
            expected_head = head.content_out[0].weight.grad.clone()
            torch.distributed.all_reduce(expected_head)
            expected_head /= dist_utils.get_world_size()
            torch.testing.assert_close(head.content_out[0].weight.grad, expected_head, atol=1e-7, rtol=1e-5)
            solver.scaler.unscale_(solver.optimizer)
            families = {}
            for prefix in ('backbone.', 'encoder.', 'decoder.', 'frontend.', 'refiner.'):
                families[prefix] = gradient_norm(parameter for name, parameter in raw.named_parameters()
                                                 if name.startswith(prefix))
                if families[prefix] <= 0:
                    raise RuntimeError(f'No gradient for detector family {prefix}')
            head_norm = gradient_norm(head.parameters())
            if head_norm <= 0:
                raise RuntimeError('Content reconstruction head received no training gradient')
            sampler_norm = gradient_norm([sampler])
            condition_norm = gradient_norm(list(head.query_condition.parameters())+
                list(head.evidence_condition.parameters())+list(head.gates.parameters()))
            torch.nn.utils.clip_grad_norm_(solver.model.parameters(), .1)
            before = solver.successful_updates
            solver.scaler.step(solver.optimizer)
            solver.scaler.update()
            if solver.successful_updates != before+1:
                raise RuntimeError('Preflight update skipped')
            solver.ema.update(solver.model)
            solver.lr_warmup_scheduler.step()
            records.append(dict(step=step+1, sampler_localization_gradient_norm=sampler_norm,
                detector_gradient_norms=families, content_gradient_norm=head_norm,
                content_condition_gradient_norm=condition_norm,
                content_final_localization_gradient_norm=localization_norm,
                synchronized_sampler_gradient_matches=True, synchronized_content_gradient_matches=True,
                content_forward=content_stats))
            del predictions, losses, images, targets
        sampler_change = float((sampler.detach()-initial_sampler).abs().max())
        content_change = max(float((layer.weight.detach()-initial).abs().max())
                             for layer, initial in zip(head.content_out, initial_outputs))
        if (sampler_change <= 0 or content_change <= 0
                or not any(row['sampler_localization_gradient_norm'] > 0 for row in records[1:])
                or not any(row['content_final_localization_gradient_norm'] > 0 for row in records[1:])):
            raise RuntimeError('Expected sampler/content updates and a final-localization path')
        report = dict(passed=True, rank=dist_utils.get_rank(), steps=records,
            initial_detector_onoff_exact=identity, ema_head_independent=True, ema_strict_state_load=True,
            sampler_max_abs_change=sampler_change, content_output_max_abs_change=content_change,
            peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            initialization=provenance, transient_state_discarded=True,
            batch_per_gpu=2, resolution=800)
        write_json(output/f'preflight_rank{dist_utils.get_rank()}.json', report)
        ranks = dist_utils.all_gather(report)
        if dist_utils.is_main_process():
            write_json(output/'preflight.json', dict(passed=True, ranks=ranks, protocol=POLICY))
            print(json.dumps(dict(phase='preflight', passed=True, rank_count=len(ranks))), flush=True)
        del iterator
    except BaseException as error:
        failed = True
        write_json(output/f'preflight_failure_rank{dist_utils.get_rank()}.json', dict(error=repr(error)))
        raise
    finally:
        cleanup(failed)


@torch.no_grad()
def evaluate_content(args):
    from src.solver.det_engine import evaluate
    expected_epochs = getattr(args, 'expected_epochs', 80)
    dist_utils.setup_distributed(seed=0)
    failed = False
    try:
        if dist_utils.get_world_size() != 8 or not args.checkpoint:
            raise ValueError('Evaluation requires eight ranks and the completed checkpoint')
        cfg, model, provenance = build_fresh_model(args.config, args.initialization)
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        if checkpoint.get('completed_epochs') != expected_epochs:
            raise ValueError(f'Expected a checkpoint after {expected_epochs} completed epochs')
        weights = checkpoint['model'] if args.component == 'model' else checkpoint['ema']['module']
        model.load_state_dict(weights, strict=True)
        expected = checkpoint['metrics']['coco_eval_bbox'] if args.component == 'ema' else None
        del weights, checkpoint
        device = torch.device('cuda', dist_utils.get_rank())
        model.to(device).eval().requires_grad_(False)
        criterion = cfg.criterion.to(device).eval()
        postprocessor = cfg.postprocessor.to(device).eval()
        loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
        if len(loader.dataset) != 548:
            raise ValueError('Expected full validation set')
        evaluator = cfg.evaluator
        results = {}
        for label, enabled in (('on', True), ('off', False)):
            model.boundary_content.enabled = enabled
            metrics, _ = evaluate(model, criterion, postprocessor, loader, evaluator, device,
                                  epoch=expected_epochs-1, use_wandb=False)
            values = metrics['coco_eval_bbox']
            if len(values) != 12:
                raise ValueError('Expected twelve detection metrics')
            results[label] = values
        deviation = max(abs(a-b) for a, b in zip(results['on'], expected)) if expected is not None else None
        if deviation is not None and deviation > 1e-8:
            raise RuntimeError(f'EMA ON failed to reproduce saved epoch{expected_epochs} metrics: {deviation}')
        if dist_utils.is_main_process():
            write_json(Path(args.output_dir), dict(passed=True, checkpoint=args.checkpoint,
                component=args.component, completed_epochs=expected_epochs, strict_load=True,
                only_content_disabled=True, original_first_sampling_enabled=True,
                original_six_g5_preserved=True, on_metrics=results['on'], off_metrics=results['off'],
                on_minus_off_ap_points=[100*(a-b) for a, b in zip(results['on'], results['off'])],
                expected_ema_metrics=expected, max_reproduction_deviation=deviation,
                model_definition_source=str(ROOT), initialization=provenance))
    except BaseException:
        failed = True
        raise
    finally:
        cleanup(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--initialization', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--phase', choices=('preflight', 'train', 'evaluate'), required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--component', choices=('model', 'ema'), default='model')
    parser.add_argument('--expected-epochs', type=int, default=80)
    args = parser.parse_args()
    if args.phase == 'preflight':
        preflight(args)
    elif args.phase == 'evaluate':
        evaluate_content(args)
    else:
        report = json.loads((Path(args.output_dir).parent/'preflight.json').read_text())
        if not report['passed'] or len(report['ranks']) != 8 or not all(row['passed'] for row in report['ranks']):
            raise ValueError('All eight preflight ranks must pass before training')
        native.build_fresh_model = build_fresh_model
        native.Full80Solver = BoundaryContentSolver
        sys.argv = [sys.argv[0], '--config', args.config, '--initialization', args.initialization,
                    '--output-dir', args.output_dir, '--variant', 'sampling', '--seed', '0']
        native.main()


if __name__ == '__main__':
    main()
