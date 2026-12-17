"""Use otherwise discarded C proposal coordinates as votes for selected reference boxes."""
import torch


def gather(x, indices):
    return x.gather(1, indices[..., None].expand(-1,-1,x.size(-1)))


@torch.no_grad()
def vote(boxes, c_logits, weights, selected):
    """Assign each unselected candidate to at most one overlapping selected query."""
    own = gather(boxes, selected)
    center, half = boxes[...,:2], boxes[...,2:]/2
    left, right = center-half, center+half
    lower = torch.maximum(left[:,None], gather(left,selected)[:,:,None])
    upper = torch.minimum(right[:,None], gather(right,selected)[:,:,None])
    inter = (upper-lower).clamp_min(0).prod(-1)
    union = boxes[...,2:].prod(-1)[:,None]+own[...,2:].prod(-1)[:,:,None]-inter
    best, assignment = (inter/union.clamp_min(1e-9)).max(1)
    eligible = best >= .5
    eligible.scatter_(1, selected, False)
    owners = gather(c_logits,selected).argmax(-1)
    category = owners.gather(1,assignment)
    score = weights.gather(2,category[...,None]).squeeze(-1).sigmoid()
    self_score = gather(weights,selected).gather(2,owners[...,None]).sigmoid()
    mask = torch.arange(selected.size(1),device=boxes.device)[None,:,None] == assignment[:,None]
    mask &= eligible[:,None]
    mass = mask * score[:,None]
    denom = mass.sum(-1,keepdim=True)+self_score
    fused = (mass @ boxes + self_score*own) / denom.clamp_min(1e-12)
    count = mask.sum(-1)
    return torch.where(count[...,None]>0, fused, own), count
