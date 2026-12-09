#!/usr/bin/env python3
"""Backbone-only initialization, full detector losses, final-box-only sampler gradient."""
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
from tools.train_boundary_query import write_json

POLICY = dict(method='final_only_sampling_scratch80', detector_supervision='all_original_weighted_losses',
    sampler_supervision='original_weighted_final_loss_bbox_plus_loss_giou',
    gradient_route='replace_only_sampler_leaf_gradient_before_DDP_and_global_clipping',
    other_parameters_frozen=False, trained_detector_checkpoint=None,
    native_initial_reference_detach=True, new_content_head=False, epochs=80)


class RoutedSolver(native.Full80Solver):
    def train(self):
        super().train()
        raw = dist_utils.de_parallel(self.model)
        if (raw.frontend.content_head is not None or raw.second_sampling_head is not None
                or raw.g5_query_feedback_head is not None or not raw.first_sampling_enabled
                or raw.decoder.pre_reference_grad):
            raise ValueError('Expected original first sampling without additional modules')
        self.sampling_route = FinalOnlySamplingGradient(raw.first_sampling_head.projection.weight)
        self.sampling_route.__enter__()
        self.route_hook = self.criterion.register_forward_hook(self.prepare_sampling_gradient)
        self.successful_updates = 0
        self.step_hook = self.optimizer.register_step_post_hook(self.record_step)
        if dist_utils.is_main_process():
            write_json(self.output_dir/'gradient_protocol.json', POLICY)

    def prepare_sampling_gradient(self, _criterion, _inputs, losses):
        if torch.is_grad_enabled():
            self.sampling_route.prepare(losses, self.scaler.get_scale())

    def record_step(self, *_args):
        self.successful_updates += 1
        if self.successful_updates <= 3 and dist_utils.is_main_process():
            row = dict(successful_updates=self.successful_updates,
                gradient_replacements=self.sampling_route.replacements,
                sampler_weight_norm=float(self.sampling_route.weight.detach().norm()),
                scaled_localization_gradient_norm=float(self.sampling_route.last_target.norm()))
            write_json(self.output_dir/'startup_updates.json', row)
            print(json.dumps(dict(phase='actual_optimizer_step', **row)), flush=True)


def preflight(args):
    dist_utils.setup_distributed(seed=0)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Preflight requires eight GPU ranks')
    try:
        cfg, model, provenance = native.build_fresh_model(args.config, args.initialization, 'sampling')
        cfg.output_dir = str(output/'probe_runtime')
        cfg.summary_dir = str(output/'probe_runtime/summary')
        cfg.device = 'cuda'
        solver = RoutedSolver(cfg)
        solver.train()
        raw = dist_utils.de_parallel(solver.model)
        sampler = raw.first_sampling_head.projection.weight
        initial = sampler.detach().clone()
        solver.train_dataloader.set_epoch(0)
        solver.train_dataloader.sampler.set_epoch(0)
        iterator = iter(solver.train_dataloader)
        records = []
        solver.model.train()
        solver.criterion.train()
        for step in range(3):
            images, targets = next(iterator)
            images = F.interpolate(images.to(solver.device), size=(800,800), mode='bilinear', align_corners=False)
            targets = [{k:v.to(solver.device) if isinstance(v,torch.Tensor) else v for k,v in t.items()} for t in targets]
            solver.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda'):
                predictions = solver.model(images,targets=targets)
            with torch.autocast(device_type='cuda', enabled=False):
                losses = solver.criterion(predictions, targets, epoch=0,step=step,global_step=step,epoch_step=404)
            scale = solver.scaler.get_scale()
            solver.scaler.scale(sum(losses.values())).backward()
            expected = solver.sampling_route.last_target.clone()
            torch.distributed.all_reduce(expected)
            expected /= dist_utils.get_world_size()
            torch.testing.assert_close(sampler.grad, expected, atol=1e-7, rtol=1e-5)
            solver.scaler.unscale_(solver.optimizer)
            groups = {}
            for prefix in ('backbone.', 'encoder.', 'decoder.', 'frontend.', 'refiner.'):
                gradients = [p.grad for n,p in raw.named_parameters() if n.startswith(prefix) and p.grad is not None]
                if not gradients or not all(torch.isfinite(g).all() for g in gradients):
                    raise RuntimeError(f'Missing/nonfinite detector gradients: {prefix}')
                groups[prefix] = float(sum(g.detach().float().square().sum() for g in gradients).sqrt())
                if groups[prefix] <= 0:
                    raise RuntimeError(f'Detector family received no gradient: {prefix}')
            norm = float(sampler.grad.norm())
            if not torch.isfinite(sampler.grad).all():
                raise RuntimeError('Nonfinite sampler localization gradient')
            torch.nn.utils.clip_grad_norm_(solver.model.parameters(), .1)
            before = solver.successful_updates
            solver.scaler.step(solver.optimizer)
            solver.scaler.update()
            if solver.successful_updates != before+1:
                raise RuntimeError('Preflight update skipped')
            solver.lr_warmup_scheduler.step()
            records.append(dict(step=step+1, sampler_localization_gradient_norm=norm,
                                detector_gradient_norms=groups, synchronized_gradient_matches=True))
            del predictions, losses, images, targets
        if not any(row['sampler_localization_gradient_norm'] > 0 for row in records[1:]):
            raise RuntimeError('Sampler localization gradient did not become nonzero')
        change = float((sampler.detach()-initial).abs().max())
        if change <= 0:
            raise RuntimeError('Sampler weight did not update')
        report = dict(passed=True,rank=dist_utils.get_rank(),steps=records, sampler_max_abs_change=change,
            peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            initialization=provenance,transient_state_discarded=True,batch_per_gpu=2,resolution=800)
        write_json(output/f'preflight_rank{dist_utils.get_rank()}.json',report)
        ranks=dist_utils.all_gather(report)
        if dist_utils.is_main_process():
            write_json(output/'preflight.json',dict(passed=True,ranks=ranks,protocol=POLICY))
            print(json.dumps(dict(phase='preflight',passed=True,rank_count=len(ranks))),flush=True)
        del iterator
    finally:
        dist_utils.cleanup()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--initialization',required=True)
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--phase',choices=('preflight','train'),required=True)
    args=parser.parse_args()
    if args.phase=='preflight':
        preflight(args)
    else:
        report=json.loads((Path(args.output_dir).parent/'preflight.json').read_text())
        if not report['passed'] or len(report['ranks'])!=8:
            raise ValueError('All eight preflight ranks must pass')
        native.Full80Solver=RoutedSolver
        sys.argv=[sys.argv[0],'--config',args.config,'--initialization',args.initialization,
                  '--output-dir',args.output_dir,'--variant','sampling','--seed','0']
        native.main()


if __name__=='__main__':
    main()
