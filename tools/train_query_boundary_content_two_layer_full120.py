#!/usr/bin/env python3
"""Fresh 120-epoch training with content reconstruction in decoder layers 1 and 2."""
import argparse
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.misc import dist_utils
from tools import train_query_boundary_content_full80 as single
from tools.query_boundary_content_second import install_second_boundary_content
from tools.train_boundary_query import write_json

POLICY = dict(single.POLICY, method='boundary_conditioned_two_layer_content_scratch120', epochs=120,
    new_content_head_parameters=151872, content_head_parameters_each=75936,
    content_position='after_Gate_FFN_before_G5_in_decoder_layers_1_and_2',
    content_values='each_layers_own_native_three_scale_weighted_values_live_no_extra_sampling',
    content_evidence='same_selected_C_boundary_evidence_live_reused_by_both_heads',
    c_selection_calls_per_forward=1, content_head_seeds=[0, 1],
    first_sampling_layers=[1], content_reconstruction_layers=[1, 2])


def build_fresh_model(config, initialization, variant='sampling'):
    from src.core import YAMLConfig

    cfg = YAMLConfig(str(config))
    if cfg.epochs != 120 or variant != 'sampling':
        raise ValueError('Expected fresh 120-epoch training with first-layer sampling')
    # Reuse every original protocol check, with only the authorized duration changed.
    cfg.epochs = 80
    try:
        single.native.validate_protocol(cfg, variant)
    finally:
        cfg.epochs = 120
    initial = torch.load(initialization, map_location='cpu', weights_only=False)
    if (not isinstance(initial, dict)
            or initial.get('checkpoint_role') != single.native.INITIALIZATION_ROLE
            or initial.get('optimization_steps') != 0 or initial.get('seed') != 0
            or initial.get('variant') != variant or not isinstance(initial.get('model'), dict)
            or any(key in initial for key in ('ema', 'optimizer', 'scaler', 'lr_scheduler'))):
        raise ValueError('Expected the same backbone-only, seed0, zero-update detector initialization')
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    cfg.yaml_cfg['DFINECriterion']['log_ddf_diagnostics'] = True
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = cfg.model
    model.load_state_dict(initial['model'], strict=True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        single.install_boundary_content(model)
    first = model.boundary_content.head
    if (sum(parameter.numel() for parameter in first.parameters()) != 75936
            or any(bool(layer.weight.count_nonzero()) for layer in first.content_out)):
        raise ValueError('Expected the original seed0, zero-output first content head')
    provenance = dict(initialization=str(Path(initialization).resolve()),
        checkpoint_role=initial['checkpoint_role'], variant=variant,
        seed=0, optimization_steps=0, strict_load=True, state_tensors=len(initial['model']),
        detector_checkpoint=None, model_init_seed=0, content_head_seed=0,
        content_head_parameters=75936, content_head_initialization='fresh_zero_output',
        content_weights_from_probe=False,
        backbone_source=initial.get('backbone_pretrained',
            initial.get('backbone_source', initial.get('backbone_checkpoint'))))
    before = set(model.state_dict())
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1)
        second = install_second_boundary_content(model)
    added = set(model.state_dict()) - before
    count = sum(parameter.numel() for parameter in second.head.parameters())
    if (count != 75936 or len(added) != 12
            or not all(key.startswith('boundary_content_second.head.') for key in added)
            or any(bool(layer.weight.count_nonzero()) for layer in second.head.content_out)):
        raise ValueError('Expected an independent 75936-parameter, zero-output second head')
    provenance.update(second_content_head_seed=1, second_content_head_parameters=count,
        combined_state_tensors=len(model.state_dict()),
        second_content_head_initialization='fresh_zero_output', training_protocol=POLICY)
    return cfg, model, provenance


def second_diagnostics(raw):
    return {key: float(value) if isinstance(value, torch.Tensor) else value
            for key, value in raw.boundary_content_second.last_stats.items()}


class TwoLayerContentSolver(single.BoundaryContentSolver):
    observe_second_preflight = False

    def train(self):
        super().train()
        raw = dist_utils.de_parallel(self.model)
        second, ema_second = raw.boundary_content_second, self.ema.module.boundary_content_second
        if (not second.enabled or second is ema_second
                or next(second.parameters()).data_ptr() == next(ema_second.parameters()).data_ptr()):
            raise RuntimeError('Expected enabled, independently copied second raw/EMA heads')
        self.second_preflight_records = []
        self.second_initial_outputs = [layer.weight.detach().clone() for layer in second.head.content_out]
        if self.observe_second_preflight:
            self.c_calls = 0
            raw.register_forward_pre_hook(self.reset_c_count)
            raw.frontend.register_forward_hook(self.count_c)
            raw.register_forward_hook(self.check_c_count)
        if dist_utils.is_main_process():
            write_json(self.output_dir/'gradient_protocol.json', POLICY)

    def reset_c_count(self, _model, _inputs):
        self.c_calls = 0

    def count_c(self, _frontend, _inputs, _output):
        self.c_calls += 1

    def check_c_count(self, _model, _inputs, _output):
        if self.c_calls != 1:
            raise RuntimeError(f'Expected exactly one C selection, got {self.c_calls}')

    def prepare_sampling_gradient(self, _criterion, _inputs, losses):
        if not torch.is_grad_enabled() or not getattr(self, 'preflight_observe_content', False):
            return super().prepare_sampling_gradient(_criterion, _inputs, losses)
        route = self.sampling_route
        if route.pending is not None:
            raise RuntimeError('Previous sampler gradient was not consumed')
        raw = dist_utils.de_parallel(self.model)
        heads = (raw.boundary_content.head, raw.boundary_content_second.head)
        scale = self.scaler.get_scale()
        route.preparing = True
        try:
            # Reuse the one required localization pass; an extra pass can exhaust GPU memory.
            gradients = torch.autograd.grad((losses['loss_bbox']+losses['loss_giou'])*scale,
                [route.weight, *[layer.weight for head in heads for layer in head.content_out]],
                retain_graph=True)
        finally:
            route.preparing = False
        route.pending = gradients[0].detach()
        route.last_target = route.pending
        content_gradients = [gradient.detach().float()/scale for gradient in gradients[1:]]
        if not all(bool(torch.isfinite(gradient).all()) for gradient in content_gradients):
            raise RuntimeError('Content final-localization gradient is not finite')
        self.preflight_content_localization_norm = float(sum(
            gradient.square().sum() for gradient in content_gradients[:3]).sqrt())
        self.preflight_second_localization_norm = float(sum(
            gradient.square().sum() for gradient in content_gradients[3:]).sqrt())

    def record_step(self, *_args):
        super().record_step(*_args)
        if self.successful_updates > 3:
            return
        raw = dist_utils.de_parallel(self.model)
        head = raw.boundary_content_second.head
        row = dict(successful_updates=self.successful_updates,
            second_output_weight_norm=float(sum(layer.weight.detach().float().square().sum()
                for layer in head.content_out).sqrt()), second_forward=second_diagnostics(raw))
        if self.observe_second_preflight:
            stats = row['second_forward']
            if not all(stats.get(key, False) for key in ('dn_exact', 'evidence_live', 'content_live')):
                raise RuntimeError('Second head must preserve DN and use live evidence/content')
            row['second_gradient_norm_after_global_clip'] = single.gradient_norm(head.parameters())
            if row['second_gradient_norm_after_global_clip'] <= 0:
                raise RuntimeError('Second head received no full-criterion gradient')
            expected = head.content_out[0].weight.grad.clone()
            torch.distributed.all_reduce(expected)
            expected /= dist_utils.get_world_size()
            torch.testing.assert_close(head.content_out[0].weight.grad, expected, atol=1e-7, rtol=1e-5)
            row.update(second_synchronized_gradient_matches=True,
                second_final_localization_gradient_norm=self.preflight_second_localization_norm,
                c_selection_calls=self.c_calls)
            self.second_preflight_records.append(row)
            if self.successful_updates == 3:
                change = max(float((layer.weight.detach()-initial).abs().max())
                    for layer, initial in zip(head.content_out, self.second_initial_outputs))
                if change <= 0 or not any(record['second_final_localization_gradient_norm'] > 0
                                         for record in self.second_preflight_records[1:]):
                    raise RuntimeError('Second head must update and receive final localization gradients')
                write_json(self.output_dir.parent/f'second_preflight_rank{dist_utils.get_rank()}.json',
                    dict(passed=True, rank=dist_utils.get_rank(), steps=self.second_preflight_records,
                        second_output_max_abs_change=change, second_ema_independent=True))
        if dist_utils.is_main_process():
            write_json(self.output_dir/'second_startup_updates.json', row)
            print(json.dumps(dict(phase='second_content_optimizer_step', **row)), flush=True)


def preflight(args):
    # Keep the proven full-detector identity, AMP/DDP, sampler and first-head checks.
    single.build_fresh_model = build_fresh_model
    single.BoundaryContentSolver = TwoLayerContentSolver
    single.POLICY = POLICY
    TwoLayerContentSolver.observe_second_preflight = True
    single.preflight(args)
    if int(os.environ.get('RANK', '0')) == 0:
        output = Path(args.output_dir)
        report = json.loads((output/'preflight.json').read_text())
        second_ranks = [json.loads((output/f'second_preflight_rank{rank}.json').read_text())
                        for rank in range(8)]
        if not all(row['passed'] for row in second_ranks):
            raise RuntimeError('All second-head preflight ranks must pass')
        report.update(second_head_passed=True, second_head_ranks=second_ranks, protocol=POLICY)
        write_json(output/'preflight.json', report)


@torch.no_grad()
def evaluate_second_content(args):
    from src.solver.det_engine import evaluate
    dist_utils.setup_distributed(seed=0)
    failed = False
    try:
        if dist_utils.get_world_size() != 8 or not args.checkpoint:
            raise ValueError('Evaluation requires eight ranks and the completed checkpoint')
        cfg, model, provenance = build_fresh_model(args.config, args.initialization)
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        if checkpoint.get('completed_epochs') != 120:
            raise ValueError('Expected a checkpoint after 120 completed epochs')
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
        results = {}
        for label, enabled in (('on', True), ('off', False)):
            model.boundary_content_second.enabled = enabled
            if not model.boundary_content.enabled:
                raise RuntimeError('First content head must stay enabled')
            metrics, _ = evaluate(model, criterion, postprocessor, loader, cfg.evaluator, device,
                                  epoch=119, use_wandb=False)
            results[label] = metrics['coco_eval_bbox']
            if len(results[label]) != 12:
                raise ValueError('Expected twelve detection metrics')
        deviation = max(abs(a-b) for a, b in zip(results['on'], expected)) if expected is not None else None
        if deviation is not None and deviation > 1e-8:
            raise RuntimeError(f'EMA ON failed to reproduce saved epoch120 metrics: {deviation}')
        if dist_utils.is_main_process():
            write_json(Path(args.output_dir), dict(passed=True, checkpoint=args.checkpoint,
                component=args.component, completed_epochs=120, strict_load=True,
                only_second_content_disabled=True, first_content_kept_enabled=True,
                original_first_sampling_enabled=True, original_six_g5_preserved=True,
                on_metrics=results['on'], off_metrics=results['off'],
                on_minus_off_ap_points=[100*(a-b) for a, b in zip(results['on'], results['off'])],
                expected_ema_metrics=expected, max_reproduction_deviation=deviation,
                initialization=provenance))
    except BaseException:
        failed = True
        raise
    finally:
        single.cleanup(failed)


def train(args):
    import yaml

    report = json.loads((Path(args.output_dir).parent/'preflight.json').read_text())
    if (not report['passed'] or len(report['ranks']) != 8
            or not all(row['passed'] for row in report['ranks'])
            or not report.get('second_head_passed', False)
            or len(report.get('second_head_ranks', [])) != 8):
        raise ValueError('All eight first/second-head preflight ranks must pass before training')
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Full120 training requires exactly eight GPU processes')
    output = Path(args.output_dir)
    if dist_utils.is_main_process():
        output.mkdir(parents=True, exist_ok=False)
        write_json(output/'status.json', dict(status='training', completed_epochs=0))
    torch.distributed.barrier()
    failed = False
    try:
        cfg, _model, provenance = build_fresh_model(args.config, args.initialization)
        for key, value in dict(output_dir=str(output), summary_dir=str(output/'summary'),
                               device='cuda', seed=0).items():
            setattr(cfg, key, value)
            cfg.yaml_cfg[key] = value
        solver = TwoLayerContentSolver(cfg)
        if dist_utils.is_main_process():
            (output/'effective_config.yml').write_text(yaml.safe_dump(cfg.yaml_cfg, sort_keys=False))
            provenance.update(source=str(ROOT), epochs=120, world_size=8, total_batch_size=16,
                validation_total_batch_size=32, optimizer=cfg.yaml_cfg['optimizer'],
                ema_decay=.9999, ema_warmups=1000, warmup_steps=500, lr_milestones=[500],
                strong_augmentation_stop_epoch=72, amp_init_scale=256, criterion_fp32=True,
                native_stage_protocol=True, native_bn_training=True, sync_bn=True,
                ema_update_semantics='Native EMA updates on every attempted batch, including AMP skips',
                ema_decay_semantics='Native decay_fn captures constructor decay; stage decay attributes preserved',
                evaluated_checkpoints='evaluated/last.pth and evaluated/best.pth are evaluation-only, not resume states',
                native_checkpoints='Native last.pth is stage1-only; best_stg1/2 retain native resume states')
            write_json(output/'provenance.json', provenance)
        single.native.EVALUATED_ROLE = 'full120_evaluated_model_not_resume_state'
        with single.native.native_adapters(solver):
            solver.fit()
        if getattr(solver, 'full80_completed_epochs', 0) != 120:
            raise RuntimeError('Native training did not evaluate all 120 outer epochs')
        if dist_utils.is_main_process():
            status = json.loads((output/'status.json').read_text())
            status.update(status='completed', native_last_epoch_after_fit=solver.last_epoch)
            write_json(output/'status.json', status)
    except BaseException as error:
        failed = True
        if dist_utils.is_main_process():
            status = json.loads((output/'status.json').read_text())
            status.update(status='failed', error=f'{type(error).__name__}: {error}')
            write_json(output/'status.json', status)
        raise
    finally:
        single.cleanup(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--initialization', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--phase', choices=('preflight', 'train', 'evaluate'), required=True)
    parser.add_argument('--checkpoint')
    parser.add_argument('--component', choices=('model', 'ema'), default='model')
    args = parser.parse_args()
    if args.phase == 'preflight':
        preflight(args)
    elif args.phase == 'evaluate':
        evaluate_second_content(args)
    else:
        train(args)


if __name__ == '__main__':
    main()
