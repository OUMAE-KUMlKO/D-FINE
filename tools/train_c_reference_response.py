"""Paired direct versus measured response to C-selected reference movement."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.misc import dist_utils
from tools.c_coarse_boundary_geometry import CoarseBoundaryGeometryHead
from tools.train_c_local_selection_gradient_pair import model_forward
from tools.train_c_quality_rank_head import (
    build_model, evaluate_model, snapshot_frozen_state, check_frozen_state, write_json,
)

ARMS = ('identity', 'response')
METHOD = 'fixed_selection_terminal_box_gradient_measured_reference_response'
EPOCH, STEPS, LR, H = 85, 200, 1e-4, .125


def projected_gradient(gradient, plus, minus, direction):
    derivative = (plus-minus)/(2*H)
    return (derivative*gradient).sum(-1,keepdim=True)*direction


class ReferenceContext:
    def __init__(self, model, head):
        self.front = model.frontend
        self.head = head
        self.perturb = None
        self.enabled = True
        self.used = 0

    def adjust(self, module, args, readout):
        if self.perturb is not None:
            return readout + self.perturb

    @torch.no_grad()
    def transfer(self, module, args, output):
        self.original = self.result = output
        self.used = 0
        if not self.enabled:
            return
        self.used = 1
        self.inputs = (output['pool']['selected_boundary_evidence'].flatten(2).detach(),
                       output['boxes_unact'].detach(),
                       output['boxes_unact'].new_tensor(args[3].shape[-2:][::-1])*module.feature_stride)
        self.geometry = self.head(*self.inputs)
        if not self.geometry['valid'].all():
            raise RuntimeError('Nonfinite or invalid initial reference')
        self.result = dict(output, boxes_unact=self.geometry['unact'].detach())
        return self.result

    def __enter__(self):
        self.handle = self.front.register_forward_hook(self.transfer, prepend=True)
        self.offset = self.head.readout.register_forward_hook(self.adjust)
        return self

    def __exit__(self, *_):
        self.handle.remove()
        self.offset.remove()
        self.perturb = None


def box_gradient(criterion, output, targets, normalizer):
    with torch.no_grad():
        indices = criterion.matcher(output, targets)['indices']
    boxes = output['pred_boxes'].detach().requires_grad_()
    terms = criterion.loss_boxes(dict(pred_boxes=boxes), targets, indices, normalizer)
    loss = 5*terms['loss_bbox'] + 2*terms['loss_giou']
    return float(loss.detach()), torch.autograd.grad(loss,boxes)[0]


def fixed(ctx):
    p = ctx.original['pool']
    return (p['selected_local'], p['logits'], ctx.original['content'], *ctx.inputs)


def step_pair(model, heads, parallel, optimizers, images, targets, criterion, step, inspect):
    normalizer = images.new_tensor(sum(len(t['labels']) for t in targets))
    torch.distributed.all_reduce(normalizer)
    normalizer = float((normalizer/dist_utils.get_world_size()).clamp_min(1))
    rows = {}
    for arm in ARMS:
        optimizers[arm].zero_grad(set_to_none=True)
        head = heads[arm]
        with ReferenceContext(model,head) as ctx, torch.no_grad():
            out, execution = model_forward(model,images,inspect)
            current = {k:out[k] for k in ('pred_boxes','pred_logits')}
            inputs = ctx.inputs
            movement = float(ctx.geometry['actual_delta_pixels'].abs().mean())
            if step==0 and not torch.equal(ctx.original['boxes_unact'],ctx.result['boxes_unact']):
                raise RuntimeError('Initial references differ from source')
            if arm=='identity':
                same = fixed(ctx)
                first = current
                direction = torch.empty_like(inputs[1]).bernoulli_(.5).mul_(2).sub_(1)
            elif (any(not torch.equal(a,b) for a,b in zip(same,fixed(ctx)))
                  or (step==0 and any(not torch.equal(first[k],current[k]) for k in first))):
                raise RuntimeError('Paired C inputs or initial outputs differ')
            endpoints = []
            for sign in (1,-1):
                ctx.perturb = sign*H*direction
                if arm=='identity':
                    endpoint = head(*inputs)['boxes']
                else:
                    perturbed,_ = model_forward(model,images,inspect)
                    endpoint = perturbed['pred_boxes']
                    if inspect and any(not torch.equal(a,b) for a,b in zip(same,fixed(ctx))):
                        raise RuntimeError('Perturbation changed the original C tuple')
                endpoints.append(endpoint)
            if ctx.used!=1:
                raise RuntimeError('Missing reference intervention')
        loss, gradient = box_gradient(criterion,current,targets,normalizer)
        estimated = projected_gradient(gradient,*endpoints,direction)
        # Only the linear readout is differentiated. Each endpoint already includes
        # the tanh, geometric constraints and (for response) full frozen decoder.
        live = parallel[arm](inputs[0])
        live.backward(estimated)
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True)
        magnitude = float((endpoints[0]-endpoints[1]).abs().mean()*640)
        if inspect and (not norm>0 or not magnitude>0):
            raise RuntimeError('No gradient or endpoint response')
        if inspect and step==0:
            if arm=='identity':
                first_estimate = estimated
            elif torch.equal(first_estimate,estimated):
                raise RuntimeError('The two initial transfer estimates must differ')
        rows[arm] = dict(loss=loss, grad_norm=float(norm), execution=execution,
                         reference_abs_px=movement, endpoint_difference_cxcywh_px=magnitude)
    for opt in optimizers.values():
        opt.step()
    return dict(arms=rows, same_selected_inputs=True)


def run(args):
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected one eight-GPU node')
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    rank = dist_utils.get_rank()
    start = time.monotonic()
    out = args.output.resolve()
    preflight = args.phase == 'preflight'
    attempts = 2 if preflight else STEPS
    cfg, model, meta = build_model(args)
    model.to(device).eval()
    criterion = cfg.criterion.to(device).eval()
    if (meta['epoch'] != EPOCH or round(meta['expected_metrics'][0]*100, 6) != 30.354534
            or criterion.weight_dict.get('loss_ddf', 0.) or criterion.boxes_weight_format is not None
            or criterion.alpha != .75 or criterion.gamma != 2. or any(p.requires_grad for p in model.parameters())):
        raise ValueError('Expected frozen epoch86 EMA, native final VFL and DDF off')
    frozen = snapshot_frozen_state(model)
    meta.update(method=METHOD, arms=list(ARMS), head_parameters=1540, lr=LR, seed=0,
                data_epoch=EPOCH, preflight_steps=2, steps=STEPS, evaluation_steps=[100, 200],
                final_loss='current Hungarian, 5 L1 + 2 GIoU', optimizer='AdamW wd0 clip1',
                model_frozen=True, train_batch=16, val_batch=32, dtype='float32',
                features='original selected C evidence384', perturbation=H,
                intervention='bounded selected references only; compare identity and real terminal response',
                gradient='per-query simultaneous two-sided random direction; approximate',
                num_queries=300, g5_layers=6, ddf_weight=0., full_q=True)
    if preflight:
        if rank == 0:
            out.mkdir(exist_ok=False)
            write_json(out/'settings.json', meta)
    else:
        prev = json.loads((out/'preflight.json').read_text())
        if (not prev['passed'] or prev['successful_updates'] != 2 or len(prev['ranks']) != 8
                or json.loads((out/'settings.json').read_text()) != meta):
            raise RuntimeError('Missing matching preflight')
        if rank == 0:
            with (out/'training_started.json').open('x') as stream:
                json.dump(meta, stream)
    torch.distributed.barrier()
    heads = {arm: CoarseBoundaryGeometryHead().to(device) for arm in ARMS}
    val = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    val.generator = torch.Generator().manual_seed(100000 + rank)

    def evaluate(arm, enabled=True):
        with ReferenceContext(model, heads[arm]) as ctx:
            ctx.enabled = enabled
            result = evaluate_model(cfg, model, criterion, val, device, EPOCH)
            if ctx.used != int(enabled):
                raise RuntimeError('Unexpected reference intervention state')
            result.update(reference_intervention=enabled, arm=arm, coverage_uses_original_pool=True)
            if (preflight or not enabled) and result['metrics12'] != meta['expected_metrics']:
                raise RuntimeError('Initial or disabled path does not restore source metrics')
            return result

    if preflight:
        initial = {arm: evaluate(arm) for arm in ARMS}
        if rank == 0:
            write_json(out/'initial_evaluation.json', dict(cases=initial, source_metrics_exact=True))
    parallel = {arm: torch.nn.parallel.DistributedDataParallel(heads[arm].readout, device_ids=[device.index],
                broadcast_buffers=False) for arm in ARMS}
    opts = {arm: torch.optim.AdamW(heads[arm].parameters(), lr=LR, weight_decay=0.) for arm in ARMS}
    loader = dist_utils.warp_loader(cfg.train_dataloader, shuffle=True)
    loader.generator = torch.Generator().manual_seed(rank)
    loader.sampler.seed = 0
    loader.set_epoch(EPOCH)
    loader.sampler.set_epoch(EPOCH)
    if loader.batch_size != 2 or len(loader) != 404:
        raise ValueError('Expected 404 batches of 16')
    dist_utils.setup_seed(rank)
    iterator = iter(loader)
    evaluations, checks = {}, []
    for step in range(attempts):
        images, targets = next(iterator)
        images = images.to(device)
        targets = [{k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in t.items()} for t in targets]
        row = step_pair(model, heads, parallel, opts, images, targets, criterion, step, preflight)
        row.update(step=step+1, image_ids=[int(t['image_id']) for t in targets])
        if preflight:
            checks.append(row)
        if rank == 0:
            with (out/f'{args.phase}_metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False)+'\n')
            if step == 0 or (step+1) % 20 == 0:
                print('step', step+1, row['arms'], flush=True)
        if not preflight and step+1 in meta['evaluation_steps']:
            cases = {arm: evaluate(arm) for arm in ARMS}
            if rank == 0:
                def delta(arm, ref):
                    return [100*(a-b) for a, b in zip(cases[arm]['metrics12'], ref)]
                comparison = dict(step=step+1, cases=cases,
                    response_minus_identity_points=delta('response', cases['identity']['metrics12']),
                    delta_initial_points={a: delta(a, meta['expected_metrics']) for a in ARMS})
                evaluations[str(step+1)] = comparison
                write_json(out/f'comparison_step_{step+1}.json', comparison)
                for arm in ARMS:
                    torch.save(dict(arm=arm, step=step+1, head=heads[arm].state_dict(),
                        optimizer=opts[arm].state_dict(), initialization=meta), out/f'{arm}_step_{step+1}.pth')
    # One shared frozen detector. OFF bypasses the entire reference update.
    off = None if preflight else evaluate('response', enabled=False)
    check_frozen_state(model, frozen)
    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError('Frozen detector received gradients')
    ranks = dist_utils.all_gather(dict(rank=rank, successful_updates=attempts, skipped_updates=0,
                                      frozen_state_exact=True, checks=checks))
    if rank == 0:
        summary = dict(passed=True, phase=args.phase, successful_updates=attempts, skipped_updates=0,
                       ranks=ranks, elapsed_seconds=time.monotonic()-start, preflight_updates_discarded=True)
        if not preflight:
            summary.update(evaluations=evaluations, off=off, off_metrics_exact=True)
        write_json(out/('preflight.json' if preflight else 'final_comparison.json'), summary)
    dist_utils.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--phase', choices=('preflight', 'train'), required=True)
    try:
        run(parser.parse_args())
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        if torch.distributed.is_initialized():
            os._exit(1)
        raise
