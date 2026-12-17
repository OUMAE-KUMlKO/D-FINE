"""Optional inference-only C competition from job 25047. No change to model state."""
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F


def _take(x,idx):
    return x.gather(1,idx.unsqueeze(-1).expand(-1,-1,x.shape[-1]))


def _overlap(boxes,n):
    lo=boxes[...,:2]-boxes[...,2:]/2
    hi=boxes[...,:2]+boxes[...,2:]/2
    area=(hi-lo).clamp_min(0).prod(-1)
    lower=torch.maximum(lo[:,:,None],lo[:,None,:n])
    upper=torch.minimum(hi[:,:,None],hi[:,None,:n])
    inter=(upper-lower).clamp_min(0).prod(-1)
    return inter/(area[:,:,None]+area[:,None,:n]-inter).clamp_min(torch.finfo(boxes.dtype).tiny)


class StaticSelection(nn.Module):
    """Pick the original C tuples to exchange, independently per image."""
    def __init__(self,weight,bias):
        super().__init__()
        self.register_buffer('weight',weight.detach().reshape(36).clone())
        self.register_buffer('bias',bias.detach().reshape(()).clone())

    @classmethod
    def from_readout(cls,path):
        state=torch.load(path,map_location='cpu',weights_only=True)
        index=state['modes'].index('static')
        return cls(state['w'][:,index],state['b'][index])

    @torch.no_grad()
    def forward(self,pool):
        old=pool['selected_local']
        n=old.shape[1]
        if pool['logits'].dtype!=torch.float32 or torch.is_autocast_enabled():
            raise ValueError('Static C selection was validated in FP32')
        order=pool['logits'].amax(-1).argsort(dim=1,descending=True,stable=True)
        boxes=_take(pool['boxes'],order)
        logits=_take(pool['logits'],order)
        score,cls=logits.max(-1)
        prob=score.sigmoid()
        base=_take(pool['base_logits'],order).gather(2,cls.unsqueeze(-1)).squeeze(-1)
        iou=_overlap(boxes,n)
        edges=((cls[:,:,None]==cls[:,None,:n])&(base[:,:,None]<base[:,None,:n])&(iou>=.5)).tril(-1)
        edges=edges&~edges[:,:n].any(-1)[:,None,:]
        covered,owner=(edges*prob[:,None,:n]).max(2)
        discounted=prob*(1-covered)
        chosen=discounted.argsort(dim=1,descending=True,stable=True)[:,:n]
        incoming=chosen>=n
        count=incoming.sum(1,keepdim=True)
        first=incoming.int().argsort(dim=1,descending=True,stable=True)
        additions=order.gather(1,chosen.gather(1,first))

        # Same 36 inputs and stable tie order as the train-only static risk readout.
        eligible=covered[:,:n]>0
        boss=owner[:,:n]
        members=F.one_hot(boss,n).float()*eligible[...,None]
        depth=members.cumsum(1).gather(2,boss[...,None]).squeeze(-1)
        top=logits[:,:n].topk(2,dim=2).values
        rank=torch.arange(n,device=old.device)[None].expand_as(old)
        own=torch.cat([score[:,:n,None],base[:,:n,None],prob[:,:n,None],top[:,:,:1]-top[:,:,1:],
                       (boxes[:,:n,2:]*640).clamp_min(.01).log(),rank[...,None]/n],2)
        relations=torch.stack([iou[:,:n].gather(2,boss[...,None]).squeeze(-1),
            members.sum(1).gather(1,boss).log1p(),depth.log1p(),edges[:,:n].float().sum(2),
            discounted[:,:n],prob[:,:n]/prob.gather(1,boss).clamp_min(1e-7)],2)
        a=pool['selected_boundary_evidence'].flatten(3)
        b=_take(a.flatten(2),boss).reshape_as(a)
        features=torch.cat([own,_take(own,boss),relations,F.cosine_similarity(a,b,dim=3),
                            (a-b).abs().mean(3),a.abs().mean(3),b.abs().mean(3)],2)
        cost=(features@self.weight+self.bias).masked_fill(~eligible,torch.inf)
        low=cost.argsort(dim=1,stable=True)
        dropped=torch.zeros_like(eligible).scatter_(1,low,rank<count)
        additions_index=(dropped.long().cumsum(1)-1).clamp_min(0)
        return torch.where(dropped,additions.gather(1,additions_index),old)


@contextmanager
def static_c_selection(model,readout):
    """Temporarily enable static selection on the full, FP32 C+Q+wide G5 model."""
    front=model.frontend
    if (model.training or front.num_queries!=300 or front.pool_size!=1200 or
            front.content_head is not None or front.content_attention or front.query_gate is not None
            or front.export_boundary_spatial or not front.export_boundary_evidence
            or not front.use_boundary_score or front.selection_penalty):
        raise ValueError('Expected the unmodified C+Q evaluation frontend')
    policy=StaticSelection.from_readout(readout).to(next(model.parameters()).device)
    raw=None

    def capture(module,args):
        nonlocal raw
        raw=args[0].detach()

    def choose(module,args,output):
        nonlocal raw
        pool=output['pool']
        selected=policy(pool)
        evidence=_take(raw,selected).reshape_as(pool['selected_boundary_evidence'])
        raw=None
        return dict(output,content=_take(pool['memory'],selected).detach(),
                    boxes_unact=_take(pool['coarse_unact'],selected).detach(),
                    pool=dict(pool,selected_local=selected,selected_boundary_evidence=evidence))

    handle=front.boundary_encoder.register_forward_pre_hook(capture)
    selection=front.register_forward_hook(choose,prepend=True)
    try:
        yield
    finally:
        selection.remove()
        handle.remove()
