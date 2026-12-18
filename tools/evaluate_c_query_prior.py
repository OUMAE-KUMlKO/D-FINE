"""Read a scalar from each selected C query. Only consume it for final ranking."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.c_level_selection import level_c_selection, _take, _overlap
from tools.evaluate_c_coverage_risk import (
    _iou,
    fit_logistic,
    model_forward,
    dist_utils,
    build_model,
    evaluate_model,
    write_json,
    snapshot_frozen_state,
    check_frozen_state,
)

DIMS = {'native': 6, 'boundary': 23, 'role': 30}


def hit_credit(boxes, logits, gt, labels):
    if not len(gt):
        return boxes.new_zeros(len(boxes))
    score, cls = logits.max(1)
    order = score.argsort(descending=True, stable=True)
    overlap, index = (_iou(boxes, gt) * (cls[:, None] == labels[None, :])).max(1)
    valid = overlap[:, None] >= torch.arange(10, device=boxes.device) * 0.05 + 0.5
    rank = order.argsort()[:, None].expand_as(valid)
    slots = index[:, None].expand_as(valid)
    best = rank.new_full((len(gt), 10), len(boxes))
    best.scatter_reduce_(0, slots, rank.masked_fill(~valid, len(boxes)), reduce='amin')
    return (valid & (best[index] == rank)).float().mean(1)


def rank_weights(w):
    if not bool(torch.isfinite(w).all()) or w[0] <= 0:
        raise ValueError('Expected a positive coefficient for the reference score')
    return w[1:] / w[0]


def features(p):
    ids = p['selected_local']
    n = ids.shape[1]
    glob = p['ids'].gather(1, ids)
    boxes = _take(p['boxes'], ids)
    base = _take(p['base_logits'], ids)
    logits = _take(p['logits'], ids)
    score, cls = logits.max(-1)
    orig, label = base.max(-1)
    margin = base.topk(2, dim=2).values
    native = torch.cat(
        [
            orig[..., None],
            margin[:, :, :1] - margin[:, :, 1:],
            (boxes[:, :, 2:] * 640).clamp_min(0.01).log(),
            (glob >= 6400)[..., None],
            (glob >= 8000)[..., None],
        ],
        2,
    )
    evidence = p['selected_boundary_evidence']
    a, b = evidence[:, :, :, 0], evidence[:, :, :, -1]
    rank = p['logits'].amax(-1).argsort(dim=1, descending=True, stable=True).argsort(1).gather(1, ids)
    strength = base.gather(2, cls[..., None]).squeeze(2)
    boundary = torch.cat(
        [
            torch.stack(
                [
                    score,
                    score - logits.topk(2, dim=2).values[:, :, 1],
                    score - strength,
                    (label != cls).float(),
                    rank.float() / n,
                ],
                2,
            ),
            evidence.abs().mean((3, 4)),
            F.cosine_similarity(a, b, dim=3),
            (a - b).abs().mean(3),
        ],
        2,
    )
    overlap = _overlap(boxes, n)
    peer = (cls[:, :, None] == cls[:, None, :]) & (overlap >= 0.5)
    dominant = peer & (strength[:, :, None] < strength[:, None, :]) & (rank[:, :, None] > rank[:, None, :])
    upper = (dominant * score.sigmoid()[:, None, :]).amax(2)
    lower = (dominant.transpose(1, 2) * score.sigmoid()[:, None, :]).amax(2)
    occupied = ((overlap - torch.eye(n, device=ids.device)[None]) * peer).amax(2)
    role = torch.stack(
        [
            (rank >= n).float(),
            upper,
            lower,
            dominant.float().sum(2).log1p(),
            dominant.float().sum(1).log1p(),
            occupied,
            peer.float().sum(2).log1p(),
        ],
        2,
    )
    x = torch.cat([native, boundary, role], 2)
    if x.shape[2] != DIMS['role']:
        raise RuntimeError('Unexpected C prior dimensions')
    return x


class Prior:
    def __init__(self, model):
        self.model = model
        self.w = None
        self.delta = None
        self.x = None

    def capture(self, module, args, out):
        self.x = features(out['pool'])
        if self.w is not None:
            self.delta = self.x @ self.w

    def deliver(self, module, args, out):
        if self.w is not None:
            if self.delta is None or self.delta.shape != out['pred_logits'].shape[:2]:
                raise RuntimeError('Unaligned query prior')
            delta, self.delta = self.delta, None
            return dict(out, pred_logits=out['pred_logits'] + delta[..., None])

    def __enter__(self):
        self.handles = [
            self.model.frontend.register_forward_hook(self.capture),
            self.model.register_forward_hook(self.deliver),
        ]
        return self

    def __exit__(self, *args):
        for h in self.handles:
            h.remove()


def fit(cfg, prior, device):
    loader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
    rank = dist_utils.get_rank()
    loader.generator = torch.Generator().manual_seed(rank)
    loader.sampler.seed = 0
    loader.set_epoch(85)
    loader.sampler.set_epoch(85)
    dist_utils.setup_seed(rank)
    if len(loader) != 404 or loader.batch_size != 2:
        raise RuntimeError('Unexpected calibration data')
    batches = iter(loader)
    ids, rows = [], []
    for step in range(160):
        images, targets = next(batches)
        ids.extend(int(t['image_id']) for t in targets)
        out, _ = model_forward(prior.model, images.to(device), step == 0)
        for j, t in enumerate(targets):
            z = out['pred_logits'][j]
            y = hit_credit(out['pred_boxes'][j], z, t['boxes'].to(device), t['labels'].to(device))
            rows.append(torch.cat([z.amax(1, keepdim=True), prior.x[j], y[:, None]], 1))
    traces = dist_utils.all_gather(ids)
    train = {v for trace in traces for v in trace[:256]}
    held = {v for trace in traces for v in trace[256:]}
    if len(train) != 2048 or len(held) != 512 or train & held:
        raise RuntimeError('Training partition mismatch')
    local = torch.stack(rows)
    shards = [torch.empty_like(local) for _ in range(8)]
    torch.distributed.all_gather(shards, local)
    weights = local.new_zeros((DIMS['role'], len(DIMS)))
    report = {}
    if rank == 0:
        train = torch.cat([x[:256] for x in shards]).flatten(0, 1)
        test = torch.cat([x[256:] for x in shards]).flatten(0, 1)
        for k, (name, d) in enumerate(DIMS.items()):
            w, b = fit_logistic(train[:, : d + 1], train[:, -1:].expand(-1, 2))
            weights[:d, k] = rank_weights(w[:, 0])
            pred = test[:, : d + 1] @ w[:, 0] + b[0]
            credit = test[:, -1]
            prior_delta = test[:, 1 : 1 + d] @ weights[:d, k]
            report[name] = dict(
                decoder_coef=float(w[0, 0]),
                heldout_bce=float(F.binary_cross_entropy_with_logits(pred, credit)),
                query_prior_sd=float(prior_delta.std()),
            )
    torch.distributed.broadcast(weights, 0)
    return weights, report


@torch.no_grad()
def run(args):
    dist_utils.setup_distributed(seed=0)
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    cfg, model, meta = build_model(args)
    model.to(device).eval()
    frozen = snapshot_frozen_state(model)
    criterion = cfg.criterion.to(device).eval()
    ref = json.loads(args.reference_report.read_text())['cases']['level']['metrics12']
    main = dist_utils.is_main_process()
    if dist_utils.get_world_size() != 8 or meta['epoch'] != 85 or criterion.weight_dict.get('loss_ddf', 0.0):
        raise RuntimeError('Need the same frozen detector')
    if main:
        args.output.mkdir(exist_ok=False)
        write_json(args.output / 'settings.json', dict(meta, features=DIMS, detector_updates=0))
    val = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    cases = {}
    with level_c_selection(model, args.readout), Prior(model) as prior:
        weights, info = fit(cfg, prior, device)
        if main:
            write_json(args.output / 'fit.json', info)
            torch.save(dict(w=weights.cpu(), modes=list(DIMS)), args.output / 'prior.pt')
        images = next(iter(val))[0].to(device)
        orig, _ = model_forward(model, images, True)
        for i, name in enumerate(['level', *DIMS]):
            prior.w = weights[:, i - 1] if i else None
            if i:
                altered, _ = model_forward(model, images, False)
                if (
                    not torch.equal(altered['pred_boxes'], orig['pred_boxes'])
                    or not torch.equal(altered['pred_logits'].argmax(-1), orig['pred_logits'].argmax(-1))
                    or torch.equal(altered['pred_logits'], orig['pred_logits'])
                ):
                    raise RuntimeError('Unexpected prior effect')
            r = evaluate_model(cfg, model, criterion, val, device, 85)
            if (not i and r['metrics12'] != ref) or r['unique_evaluated_images'] != 548:
                raise RuntimeError('Incomplete control or validation')
            r.update(delta_points=[100 * (x - y) for x, y in zip(r['metrics12'], meta['expected_metrics'])])
            cases[name] = r
            if main:
                write_json(args.output / f'{name}.json', r)
    check_frozen_state(model, frozen)
    if main:
        write_json(
            args.output / 'report.json',
            dict(cases=cases, fit=info, frozen_state_exact=True, level_exact=True),
        )
    dist_utils.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for key in ('config', 'checkpoint', 'reference', 'reference-report', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    try:
        parser.add_argument('--readout', type=Path)
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        if torch.distributed.is_initialized():
            os._exit(1)
        raise
