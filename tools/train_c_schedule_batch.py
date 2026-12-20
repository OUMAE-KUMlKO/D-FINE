"""Four-way contrast of W1 admission schedules during wide G5 adaptation."""
import math
import torch

from tools.train_g5_wide_band_pair import (
    BATCHES_PER_EPOCH, capture_torch_rng, restore_torch_rng, same_torch_rng,
    evidence_context, gradient_evidence, paired_optimizer_step,
)
from tools.train_c_level_stage2 import LevelContext, regather, LevelSelection
from tools.c_level_query_prior import admission_pool, load_query_prior
from tools.train_c_w1_pair import verify_members

ARMS=('control','wide','ramp','mixed')

def exposure(arm, batch, rank):
    """For each image, choose one intact 300-query set. Each global batch has 16 images."""
    assert 0 <= batch < 404 and 0 <= rank < 8
    quota={'control':0,'wide':16,'ramp':(16*batch+201)//403,'mixed':8}[arm]
    return [(5*(rank*2+j)+7*batch)%16 < quota for j in range(2)]

def choose_indices(native, fixed, take):
    return torch.where(native.new_tensor(take,dtype=torch.bool)[:,None],fixed,native)


class AdmissionTraining(LevelContext):
    def __init__(self, model, device):
        super().__init__(model, LevelSelection.load('level').to(device))
        self.w = load_query_prior(device, source='W1')
        self.take = None
        self.exposed = 0

    @torch.no_grad()
    def choose(self, module, args, out):
        if args[1].shape[1] != 8400 or args[3].shape[-2:] != (80, 80):
            raise ValueError('Expected 640 input')
        pool = out['pool']
        old = pool['selected_local']
        self.exposed += sum(self.take)
        if not any(self.take):
            verify_members(module,args,out)
            self.calls += 1
            self.raw = None
            return out
        with torch.autocast('cuda', enabled=False):
            p = {k: pool[k].detach().float()
                 for k in ('boxes', 'base_logits', 'logits', 'selected_boundary_evidence')}
            p.update(ids=pool['ids'], selected_local=old)
            selected = self.selector(admission_pool(p, self.raw.detach().float(), self.w))
        selected = choose_indices(old,selected,self.take)
        updated = regather(out, self.raw, selected)
        if self.calls < 2:
            for i,enabled in enumerate(self.take):
                if not enabled:
                    for k in ('content','boxes_unact'):
                        assert torch.equal(updated[k][i],out[k][i])
                    assert torch.equal(updated['pool']['selected_boundary_evidence'][i],
                                       pool['selected_boundary_evidence'][i])
        verify_members(module, args, updated)
        was_selected = torch.zeros_like(pool['ids'], dtype=torch.bool).scatter_(1, old, True)
        self.count += int((~was_selected.gather(1, selected)).sum())
        self.calls += 1
        self.raw = None
        return updated


def train_batch(models, parallel, criteria, optimizers, scalers, images, targets,
                data_epoch, batch, inspect_gradients=False):
    rng_before = capture_torch_rng()
    rows, finite = {}, True
    for arm in ARMS:
        if arm != 'control':
            restore_torch_rng(rng_before)
        optimizer, scaler = optimizers[arm], scalers[arm]
        optimizer.zero_grad(set_to_none=True)
        with evidence_context(models[arm], 'wide', checkpoint_encoding=True) as (cache, band):
            with torch.autocast(device_type='cuda'):
                predictions = parallel[arm](images, targets=targets)
            stats = models[arm].boundary_content.last_stats
            if not stats.get('dn_exact') or stats.get('dn_queries', 0) <= 0 or not stats.get('enabled'):
                raise RuntimeError('Expected the original enabled content bridge and exact nonempty DN prefix')
            with torch.autocast(device_type='cuda', enabled=False):
                losses = criteria[arm](predictions, targets, epoch=data_epoch, step=batch,
                    global_step=data_epoch*BATCHES_PER_EPOCH+batch, epoch_step=BATCHES_PER_EPOCH)
            if not any('aux' in key for key in losses) or not any('dn' in key for key in losses):
                raise RuntimeError('Original auxiliary and DN supervision must both remain present')
            loss = sum(losses.values())
            if not bool(torch.isfinite(loss)):
                raise RuntimeError('Nonfinite full criterion; neither arm has updated this batch')
            scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norms = {}
        for component in ('decoder', 'g5'):
            parameters = [parameter for group in optimizer.param_groups if group['component'] == component
                          for parameter in group['params']]
            norms[component] = float(torch.nn.utils.clip_grad_norm_(parameters, .1))
        finite = finite and all(math.isfinite(value) for value in norms.values())
        rows[arm] = dict(loss=float(loss.detach()), dn_queries=stats['dn_queries'], dn_prefix_exact=True)
        if inspect_gradients:
            execution = dict(cache=cache.report(), cache_count_scope='forward only')
            if band is not None:
                execution.update(wide_band=band.report(), wide_band_count_scope='forward and backward recompute')
                if execution['wide_band']['encode_calls'] <= execution['wide_band']['forwards']:
                    raise RuntimeError('Expected wide-band encoding during backward recomputation')
            rows[arm].update(gradient_evidence(models[arm], norms), execution=execution,
                             loss_keys=sorted(losses))
        if arm == 'control':
            rng_after = capture_torch_rng()
        elif not same_torch_rng(rng_after, capture_torch_rng()):
            raise RuntimeError('Control/wide consumed different CPU/CUDA random trajectories')
        del predictions, losses, loss
    flag = torch.tensor(int(finite), dtype=torch.int32, device=images.device)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
    if len({scalers[a].get_scale() for a in ARMS}) != 1:
        raise RuntimeError('Diverged scaling')
    decision=bool(flag.item())
    for a,b in [('control','wide'),('ramp','mixed')]:
        paired_optimizer_step(dict(control=optimizers[a],shared=optimizers[b]),
                              dict(control=scalers[a],shared=scalers[b]),decision)
    return rows,decision
