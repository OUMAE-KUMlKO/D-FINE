"""Optional final class-by-class ranking after the C prior. Does not change box coordinates."""
from contextlib import contextmanager
import json
from pathlib import Path

import torch
from tools.c_static_selection import _overlap


def load_claim_rank(device):
    path = Path(__file__).resolve().parents[1] / 'configs/query_research/c_claim_rank_20261219.json'
    return torch.tensor(json.loads(path.read_text())['weight'], dtype=torch.float32, device=device)


def claim_delta(boxes, logits, weight):
    """Use stronger competitors for each label, including non-leading labels."""
    n = boxes.shape[1]
    affinity = (2 * _overlap(boxes, n) - 1).clamp(0, 1)
    img, left, right = (affinity > 0).nonzero(as_tuple=True)
    higher = logits[img, right]
    gap = higher - logits[img, left]
    active = affinity[img, left, right, None] * (gap > 0)
    relative = (logits - logits.amax(2, keepdim=True)).exp()
    pair = torch.stack([active, active * higher.sigmoid(), active * gap.abs().tanh(),
                        active * relative[img, right]], dim=2)
    dest = (img * n + left)[:, None, None].expand_as(pair)
    summary = pair.new_zeros((len(boxes) * n, logits.shape[2], 4))
    summary.scatter_reduce_(0, dest, pair, reduce='amax')
    overlap, rival, margin, label = summary.view(*logits.shape, 4).unbind(-1)
    # Two identical terms occur in the archived fit, and two factors depend only on the recipient.
    x = torch.stack([overlap, rival, margin, overlap * logits.sigmoid(), rival,
                     overlap * relative, label], dim=-1)
    return x @ weight


@contextmanager
def claim_rank(model, observer=None):
    weight = load_claim_rank(next(model.parameters()).device)

    def deliver(module, args, output):
        if module.training or torch.is_autocast_enabled():
            raise RuntimeError('Expected FP32 evaluation')
        z, b = output['pred_logits'], output['pred_boxes']
        if observer is not None:
            observer(z, b)
        return dict(output, pred_logits=z + claim_delta(b, z, weight))

    with model.register_forward_hook(deliver):
        yield
