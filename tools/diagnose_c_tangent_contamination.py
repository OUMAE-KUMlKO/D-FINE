#!/usr/bin/env python3
"""GT-oracle tangent contamination diagnostic; no training or new image sampling."""
import argparse
import json
import os
from pathlib import Path
import random
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def aggregate_samples(samples, valid):
    return (samples * valid[..., None]).sum(-3) / valid.sum(-2).clamp(min=1)[..., None]


@torch.no_grad()
def contamination_masks(grid, valid, gt_xyxy, matched_src, matched_dst, small, *, seed, repeats=3):
    """Keep own-GT overlap; remove other-GT-only points on small matched candidates.

    Grid/valid omit the batch dimension and have axes pool, side, tangent, normal.
    Random controls remove the exact same count per candidate/side/normal group.
    """
    src, dst = matched_src.to(valid.device), matched_dst.to(valid.device)
    selected_small = small.to(valid.device)[dst]
    src, dst = src[selected_small], dst[selected_small]
    polluted = torch.zeros_like(valid)
    if len(src):
        points = grid[src]
        gt = gt_xyxy.to(points)
        any_gt = ((points[..., None, :] >= gt[:, :2])
                  & (points[..., None, :] <= gt[:, 2:])).all(-1).any(-1)
        own = gt[dst]
        inside_own = ((points >= own[:, None, None, None, :2])
                      & (points <= own[:, None, None, None, 2:])).all(-1)
        polluted[src] = valid[src] & any_gt & ~inside_own
    valid_count, polluted_count = valid.sum(-2), polluted.sum(-2)
    fully_polluted = (valid_count > 0) & (polluted_count == valid_count)
    removed = polluted & ~fully_polluted.unsqueeze(-2)
    remove_count = removed.sum(-2)
    oracle = valid & ~removed
    generator = torch.Generator(device='cpu').manual_seed(int(seed))
    controls = []
    for _ in range(repeats):
        noise = torch.rand(valid.shape, generator=generator).to(valid.device)
        order = noise.masked_fill(~valid, float('inf')).argsort(dim=-2, stable=True)
        ranks = torch.empty_like(order)
        ranks.scatter_(-2, order, torch.arange(valid.shape[-2], device=valid.device)
                       .reshape(1, 1, -1, 1).expand_as(order))
        controls.append(valid & ~(ranks < remove_count.unsqueeze(-2)))
    if not all(torch.equal(control.sum(-2), oracle.sum(-2)) for control in controls):
        raise RuntimeError('Random control must preserve every oracle per-group sample count')
    contaminated = polluted.flatten(1).any(1)
    changed = removed.flatten(1).any(1)
    return dict(oracle_valid=oracle, random_valid=controls, small_src=src, small_dst=dst,
                contaminated_candidates=contaminated, changed_candidates=changed,
                counts=dict(small_matches=len(src), polluted_small_matches=int(contaminated.sum()),
                    intervened_small_matches=int(changed.sum()),
                    valid_points_small_matches=int(valid[src].sum()),
                    proxy_polluted_points=int(polluted.sum()),
                    effective_removed_points=int(removed.sum()),
                    fully_polluted_groups_preserved=int(fully_polluted.sum()),
                    groups_with_effective_removal=int((remove_count > 0).sum()),
                    mask_count_checks_passed=repeats))


class BoundarySampleCapture:
    """Observe one native frontend call without changing its return values."""
    def __init__(self, frontend):
        self.frontend = frontend
        self.grid_samples = self.boundary_grid_samples = self.evidence_calls = 0
        self._inside_boundary = False
        self.pool = self.samples = self.valid = self.grid = None

    def __enter__(self):
        front = self.frontend
        if front.query_gate is not None:
            raise ValueError('This diagnostic expects the retained ungated C sampling path')
        self._saved_overrides = {name: (name in vars(front), vars(front).get(name))
                                 for name in ('_structured_boundary_evidence', '_boundary_grid')}
        self._structured = front._structured_boundary_evidence
        self._boundary_grid = front._boundary_grid
        self._grid_sample = F.grid_sample

        def sample(*args, **kwargs):
            self.grid_samples += 1
            self.boundary_grid_samples += int(self._inside_boundary)
            return self._grid_sample(*args, **kwargs)

        def grid(*args, **kwargs):
            result = self._boundary_grid(*args, **kwargs)
            if self._inside_boundary:
                shape = result[1].shape
                self.grid = result[0].detach().reshape(*shape, 2)
            return result

        def structured(*args, **kwargs):
            self.evidence_calls += 1
            requested_samples = kwargs.get('return_samples', args[4] if len(args) > 4 else False)
            if len(args) > 4:
                args = list(args)
                args[4] = True
            else:
                kwargs = dict(kwargs, return_samples=True)
            self._inside_boundary = True
            try:
                result = self._structured(*args, **kwargs)
            finally:
                self._inside_boundary = False
            _, samples, valid = result
            self.samples, self.valid = samples.detach(), valid.detach()
            return result if requested_samples else result[0]

        def pool(_module, _args, output):
            self.pool = {key: value.detach() if isinstance(value, torch.Tensor) else value
                         for key, value in output['pool'].items()}

        F.grid_sample = sample
        front._boundary_grid = grid
        front._structured_boundary_evidence = structured
        self._handle = front.register_forward_hook(pool)
        return self

    def __exit__(self, *_):
        self._handle.remove()
        F.grid_sample = self._grid_sample
        for name, (present, previous) in self._saved_overrides.items():
            if present:
                setattr(self.frontend, name, previous)
            else:
                delattr(self.frontend, name)


@torch.no_grad()
def rescore_pool(frontend, score_head, pool, samples, valid):
    evidence = aggregate_samples(samples, valid)
    delta = frontend.delta_projection(frontend.fusion(frontend.boundary_encoder(evidence.flatten(2))))
    return pool['base_logits'] + F.linear(delta, score_head.weight, bias=None)


@torch.no_grad()
def candidate_metrics(logits, src, labels, num_queries=300):
    """GT-class rank compares against other candidates' max-class logits, excluding self."""
    maximum = logits.amax(-1)
    order = maximum.argsort(descending=True, stable=True)
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(1, len(order) + 1, device=logits.device)
    gt_logit = logits[src, labels]
    positions = torch.arange(len(logits), device=logits.device)
    before = ((maximum[None] > gt_logit[:, None])
              | ((maximum[None] == gt_logit[:, None]) & (positions[None] < src[:, None])))
    before &= positions[None] != src[:, None]
    selected = ranks[src] <= num_queries
    correct = logits[src].argmax(-1) == labels
    return dict(gt_logit=gt_logit, gt_rank=before.sum(-1) + 1, max_rank=ranks[src],
                selected=selected, correct=correct, correct_selected=correct & selected)


def metric_sums(metrics, mask):
    return dict(count=int(mask.sum()), **{key + '_sum': float(value[mask].sum())
                                        for key, value in metrics.items()})


def add_rows(first, second):
    return {key: add_rows(first.get(key, {}), value) if isinstance(value, dict)
            else first.get(key, 0) + value for key, value in second.items()}


def means(sums):
    count = sums['count']
    return dict(count=count, **{key.removesuffix('_sum'): value / count if count else None
                               for key, value in sums.items() if key != 'count'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    from src.misc import dist_utils
    from src.zoo.dfine.box_ops import box_cxcywh_to_xyxy
    from tools.diagnose_c_shared_training import prepare_sample
    from tools.evaluate_c_reranking_strength import build_model, write_json
    from tools.train_g5_wide_evidence_full120 import wide_training_context, validate_cache_counts

    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected one complete eight-GPU node')
    rank = dist_utils.get_rank()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    torch.distributed.barrier()
    cfg, model, metadata = build_model(args)
    if metadata['epoch'] != 85 or abs(metadata['expected_metrics'][0] * 100 - 30.354534) > 1e-5:
        raise ValueError('Expected the same epoch86 EMA with AP30.354534 as prior C diagnostics')
    model.to(device).eval()
    criterion = cfg.criterion.to(device).eval()
    for key in ('img_folder', 'ann_file'):
        cfg.yaml_cfg['val_dataloader']['dataset'][key] = cfg.yaml_cfg['train_dataloader']['dataset'][key]
    dataset = cfg.val_dataloader.dataset
    chosen = random.Random(0).sample(range(len(dataset)), 32)
    rows, records = [], {}
    for index in chosen[rank::8]:
        images, target, small = prepare_sample(dataset, index, device)
        image_id = int(target['image_id'])
        with torch.no_grad(), torch.autocast('cuda', enabled=False), \
                wide_training_context(model, checkpoint_encoding=False) as execution, \
                BoundarySampleCapture(model.frontend) as capture:
            model(images)
            actual_grid_samples = capture.grid_samples
            if capture.evidence_calls != 1 or capture.boundary_grid_samples != 1:
                raise RuntimeError('Expected exactly one native C sampling operation')
            pool = capture.pool
            indices = criterion.matcher(dict(pred_logits=pool['logits'], pred_boxes=pool['boxes']),
                                        [target])['indices'][0]
            masks = contamination_masks(capture.grid[0], capture.valid[0],
                box_cxcywh_to_xyxy(target['boxes']), *indices, small, seed=image_id, repeats=3)
            baseline = rescore_pool(model.frontend, model.decoder.enc_score_head, pool,
                                    capture.samples, capture.valid)
            baseline_error = float((baseline - pool['logits']).abs().max())
            if not torch.allclose(baseline, pool['logits'], atol=2e-6, rtol=1e-6):
                raise RuntimeError(f'Baseline score recomputation changed logits: {baseline_error}')
            selected = baseline.amax(-1).argsort(dim=1, descending=True, stable=True)[:, :300]
            if not torch.equal(selected, pool['selected_local']):
                raise RuntimeError('Recomputed baseline must preserve original C selection')
            src, dst = masks['small_src'], masks['small_dst']
            labels = target['labels'][dst]
            groups = dict(all_small=torch.ones_like(src, dtype=torch.bool),
                contaminated_small=masks['contaminated_candidates'][src],
                changed_small=masks['changed_candidates'][src])
            metrics = {'baseline': candidate_metrics(baseline[0], src, labels)}
            for name, mask in [('oracle', masks['oracle_valid']),
                               *[(f'random_{i}', value) for i, value in enumerate(masks['random_valid'])]]:
                logits = rescore_pool(model.frontend, model.decoder.enc_score_head, pool,
                                      capture.samples, mask[None])
                metrics[name] = candidate_metrics(logits[0], src, labels)
            if capture.grid_samples != actual_grid_samples:
                raise RuntimeError('Score-only interventions must not call grid_sample')
            cache = validate_cache_counts(execution.report())
        summaries = {name: {group: metric_sums(value, mask) for group, mask in groups.items()}
                     for name, value in metrics.items()}
        rows.append(dict(image_id=image_id, dataset_index=index, counts=masks['counts'], metrics=summaries,
            execution=cache, model_forwards=1, native_grid_samples=actual_grid_samples,
            c_grid_samples=capture.boundary_grid_samples, added_grid_samples=0,
            baseline_logits_exact=bool(torch.equal(baseline, pool['logits'])),
            baseline_max_abs_error=baseline_error, baseline_selection_exact=True))
        records[image_id] = dict(src=src.cpu(), dst=dst.cpu(), labels=labels.cpu(),
            groups={key: value.cpu() for key, value in groups.items()},
            metrics={name: {key: value.cpu() for key, value in result.items()} for name, result in metrics.items()})
    if any(p.requires_grad or p.grad is not None for p in model.parameters()):
        raise RuntimeError('This diagnostic must keep all detector parameters frozen')
    shards = dist_utils.all_gather(rows)
    record_shards = dist_utils.all_gather(records)
    if rank == 0:
        rows = [row for shard in shards for row in shard]
        if len(rows) != 32 or len({row['image_id'] for row in rows}) != 32:
            raise RuntimeError('Expected exactly 32 distinct training images')
        totals = {}
        for row in rows:
            totals = add_rows(totals, dict(counts=row['counts'], metrics=row['metrics']))
        summary = {name: {group: means(value) for group, value in groups.items()}
                   for name, groups in totals['metrics'].items()}
        random_mean = {group: {key: (sum(summary[f'random_{i}'][group][key] for i in range(3)) / 3
                                    if summary['baseline'][group][key] is not None else None)
                              for key in summary['baseline'][group]} for group in summary['baseline']}
        report = dict(passed=True, initialization=metadata, images=32, updates=0, world_size=8,
            random_repeats=3, counts=totals['counts'], summary=summary, random_mean=random_mean,
            methodology=dict(intervention='GT-oracle other-box-only tangent removal; never an inference method',
                matching='Original C pool Hungarian, fixed before score-only interventions',
                scope='Small matched candidates; candidate counts are not independent target coverage or COCO AP',
                proxy='Point-in-box geometry does not prove receptive-field feature ownership',
                gt_rank='GT-class logit versus every other pool candidate max logit; exclude self; stable index ties',
                random_control='Same removals in each side/normal group; fully polluted groups kept unchanged',
                unchanged='Q evidence and model forward stay native; only cached C scoring is recomputed'),
            per_image=rows)
        write_json(args.output / 'report.json', report)
        torch.save({key: value for shard in record_shards for key, value in shard.items()}, args.output / 'records.pt')
        print(json.dumps(dict(passed=True, counts=totals['counts'], summary=summary,
                              random_mean=random_mean)), flush=True)
    dist_utils.cleanup()


if __name__ == '__main__':
    main()
