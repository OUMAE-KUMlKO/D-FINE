"""Zero-update C ranking with resampled edges and unchanged native query tuples."""
import argparse
import os
from pathlib import Path
import sys
import traceback

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.misc import dist_utils
from tools.c_coarse_boundary_geometry import CoarseBoundaryGeometryHead
from tools.diagnose_c_qualified_swap_oracle import QualifiedSwapContext
from tools.diagnose_c_coarse_geometry_transfer import distributed_padding_mask
from tools.evaluate_c_reranking_strength import RecordingLoader, build_model, write_json
from tools.evaluate_c_native_anchor_pair import evaluate_model
from tools.train_g5_cache_adaptation_pair import snapshot_frozen_state, check_frozen_state


def swap_by_area(original, moved):
    order = original[..., 2:].prod(-1).argsort(dim=1, stable=True)
    donor = order.gather(1, order.argsort(dim=1) ^ 1)
    return original + (moved-original).gather(1, donor[..., None].expand_as(original))


class EdgeReadout(QualifiedSwapContext):
    def __init__(self, model, geometry, mode):
        super().__init__(model)
        if self.frontend.query_gate is not None or mode not in ('aligned', 'swapped'):
            raise ValueError('Expected original C and a supported displacement source')
        self.geometry, self.mode = geometry, mode
        self.records, self.batch, self.targets = {}, -1, None
        self.projected = None

    def _prepare(self, module, args):
        super()._prepare(module, args)
        self.selected_override = self.projected = None
        self.projections = 0
        self.batch += 1

    def _projection(self, module, args, output):
        self.projected = output
        self.projections += 1

    def _capture(self, module, args):
        # The encoder is called twice, but Q must receive the first evidence.
        if self.raw_evidence is None:
            super()._capture(module, args)

    def rescore(self, boxes, image_hw, base, weight):
        f = self.frontend
        grid, valid = f._boundary_grid(boxes, image_hw)
        x = F.grid_sample(self.projected, grid*2-1, mode='bilinear', padding_mode='zeros', align_corners=False)
        x = x.permute(0, 2, 3, 1).reshape(*valid.shape, f.evidence_dim)
        evidence = (x*valid[..., None]).sum(3) / valid.sum(3).clamp_min(1)[..., None]
        delta = f.delta_projection(f.fusion(f.boundary_encoder(evidence.flatten(2))))
        return (base + F.linear(delta, weight)).amax(-1)

    @torch.no_grad()
    def _regather(self, module, args, output):
        pool = output['pool']
        if self.projections != 1 or self.raw_evidence is None:
            raise RuntimeError('Expected one original C projection and original boundary samples')
        orig, native = pool['boxes'], pool['selection_scores']
        image_hw = tuple(n*self.frontend.feature_stride for n in self.projected.shape[-2:])
        wh = orig.new_tensor(image_hw[::-1])
        geometry = self.geometry(self.raw_evidence, pool['coarse_unact'], wh)
        moved = geometry['boxes']
        if self.mode == 'swapped':
            moved = swap_by_area(orig, moved)
        if not (torch.isfinite(moved).all() and (moved[..., 2:] > 0).all()):
            raise RuntimeError('Invalid sampling box after applying edge displacement')
        self.actual_scores = self.rescore(moved, image_hw, pool['base_logits'], args[5].weight)
        if not torch.isfinite(self.actual_scores).all():
            raise RuntimeError('Nonfinite edge scores')
        self.selected_override = self.actual_scores.argsort(dim=1, descending=True, stable=True)[:, :pool['selected_local'].size(1)]
        result = super()._regather(module, args, output)
        self.pool['selection_scores'] = self.actual_scores
        if self.targets is not None:
            padding = distributed_padding_mask(dist_utils.get_rank(), self.batch, 4, 8, 548, len(self.targets))
            old = torch.zeros_like(native, dtype=torch.bool).scatter_(1, pool['selected_local'], True)
            entrants = ~old.gather(1, self.selected_override)
            step = moved - orig
            edges = torch.cat((step[..., :2]-step[..., 2:]/2, step[..., :2]+step[..., 2:]/2), -1)
            stats = torch.stack([entrants.sum(-1), (edges*wh.repeat(2)).abs().mean((1,2)),
                                 (self.actual_scores-native).abs().mean(-1)], -1).cpu().tolist()
            for i, target in enumerate(self.targets):
                if not padding[i]:
                    self.records[int(target['image_id'])] = stats[i]
        return result

    def __enter__(self):
        super().__enter__()
        self._handles.append(self.frontend.projection.register_forward_hook(self._projection))
        return self


def run(args):
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected eight GPUs')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    cfg, model, meta = build_model(args)
    payload = torch.load(args.geometry_checkpoint, map_location='cpu', weights_only=False)
    if (meta['epoch'] != 85 or round(meta['expected_metrics'][0]*100,6) != 30.354534
            or payload['initialization']['expected_metrics'] != meta['expected_metrics']
            or payload['step'] != 200 or not payload['original_detector_frozen']):
        raise RuntimeError('Require 24963 step200 head trained on this frozen source')
    head = CoarseBoundaryGeometryHead()
    head.load_state_dict(payload['head'], strict=True)
    head.to(device).eval().requires_grad_(False)
    model.to(device).eval()
    frozen = snapshot_frozen_state(model)
    criterion = cfg.criterion.to(device).eval()
    if criterion.weight_dict.get('loss_ddf', 0.) or model.frontend.query_gate is not None:
        raise ValueError('Expected DDF off and unchanged scoring')
    if dist_utils.is_main_process():
        args.output.mkdir(exist_ok=False)
        write_json(args.output/'settings.json', dict(meta, geometry_checkpoint=str(args.geometry_checkpoint),
                   modes=['original','swapped','aligned'], updates=0, changed='sampling boxes for selection only'))
    val = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    cases = {'original': evaluate_model(cfg, model, criterion, val, device, 85)}
    ref = cases['original']['metrics12']
    if ref != meta['expected_metrics']:
        raise RuntimeError('Original 12 metrics mismatch')
    for mode in ('swapped', 'aligned'):
        with EdgeReadout(model, head, mode) as ctx:
            result = evaluate_model(cfg, model, criterion, RecordingLoader(val, ctx), device, 85)
            rows = [x for shard in dist_utils.all_gather(ctx.records) for x in shard.items()]
        if len(rows) != 548 or len(dict(rows)) != 548:
            raise RuntimeError('Require 548 unique nonpadding images')
        stats = torch.tensor([values for _, values in rows], dtype=torch.float64)
        if not (stats.sum(0) > 0).all():
            raise RuntimeError('Expected a nontrivial intervention')
        result.update(scoring_intervention=True, query_tuple_from_original_pool=True,
                      mean_replacements=float(stats[:,0].mean()), changed_images=int((stats[:,0]>0).sum()),
                      mean_abs_edge_motion_px=float(stats[:,1].mean()), mean_abs_score_change=float(stats[:,2].mean()),
                      delta_points=[100*(m-b) for m,b in zip(result['metrics12'],ref)])
        cases[mode] = result
    check_frozen_state(model, frozen)
    torch.distributed.barrier()
    if dist_utils.is_main_process():
        write_json(args.output/'report.json', dict(cases=cases, original_metrics_exact=True,
            frozen_state_exact=True, updates=0, aligned_minus_swapped_points=[
                100*(a-b) for a,b in zip(cases['aligned']['metrics12'], cases['swapped']['metrics12'])]))
    dist_utils.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'geometry-checkpoint', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        if torch.distributed.is_initialized():
            os._exit(1)
        raise
