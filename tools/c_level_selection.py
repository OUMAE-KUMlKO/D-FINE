"""Batched inference for C competition by leader level. The native frontend is unchanged."""

from contextlib import contextmanager
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from tools.c_static_selection import _take, _overlap


def level_limits(pool):
    size = pool.get('image_size', 640)
    p3 = (size // 8) ** 2
    return p3, p3 + (size // 16) ** 2


class LevelSelection(nn.Module):
    def __init__(self, mode, weight=None, bias=None):
        super().__init__()
        if mode not in ('level', 'hybrid', 'discount'):
            raise ValueError('Unknown selection rule')
        self.mode = mode
        if mode != 'discount':
            if weight is None or bias is None:
                raise ValueError('Need the static risk readout')
            self.register_buffer('weight', weight.detach().reshape(36).clone())
            self.register_buffer('bias', bias.detach().reshape(()).clone())

    @classmethod
    def load(cls, mode, path=None):
        if mode == 'discount':
            return cls(mode)
        if path is None:
            config = (
                Path(__file__).resolve().parents[1] / 'configs/query_research/c_level_static_risk_25047.json'
            )
            saved = json.loads(config.read_text())
            return cls(
                mode,
                torch.tensor(saved['weight'], dtype=torch.float32),
                torch.tensor(saved['bias'], dtype=torch.float32),
            )
        state = torch.load(path, map_location='cpu', weights_only=True)
        i = state['modes'].index('static')
        return cls(mode, state['w'][:, i], state['b'][i])

    def risk(self, pool, boxes, logits, score, base, prob, rank, boss, eligible, edges, iou, discounted):
        n = rank.shape[1]
        members = F.one_hot(boss, n).float() * eligible[..., None]
        depth = members.cumsum(1).gather(2, boss[..., None]).squeeze(-1)
        top = logits[:, :n].topk(2, dim=2).values
        own = torch.cat(
            [
                score[:, :n, None],
                base[:, :n, None],
                prob[:, :n, None],
                top[:, :, :1] - top[:, :, 1:],
                (boxes[:, :n, 2:] * pool.get('image_size', 640)).clamp_min(0.01).log(),
                rank[..., None] / n,
            ],
            2,
        )
        relations = torch.stack(
            [
                iou[:, :n].gather(2, boss[..., None]).squeeze(-1),
                members.sum(1).gather(1, boss).log1p(),
                depth.log1p(),
                edges[:, :n].float().sum(2),
                discounted[:, :n],
                prob[:, :n] / prob.gather(1, boss).clamp_min(1e-7),
            ],
            2,
        )
        a = pool['selected_boundary_evidence'].flatten(3)
        b = _take(a.flatten(2), boss).reshape_as(a)
        features = torch.cat(
            [
                own,
                _take(own, boss),
                relations,
                F.cosine_similarity(a, b, dim=3),
                (a - b).abs().mean(3),
                a.abs().mean(3),
                b.abs().mean(3),
            ],
            2,
        )
        return features @ self.weight + self.bias

    @torch.no_grad()
    def forward(self, pool):
        old = pool['selected_local']
        n = old.shape[1]
        if pool['logits'].dtype != torch.float32 or torch.is_autocast_enabled():
            raise ValueError('Expected FP32 C')
        # Rank in C order, preserving deterministic ties for all three policies.
        order = pool['logits'].amax(-1).argsort(dim=1, descending=True, stable=True)
        boxes = _take(pool['boxes'], order)
        logits = _take(pool['logits'], order)
        score, cls = logits.max(-1)
        prob = score.sigmoid()
        base = _take(pool['base_logits'], order).gather(2, cls.unsqueeze(-1)).squeeze(-1)
        iou = _overlap(boxes, n)
        edges = (
            (cls[:, :, None] == cls[:, None, :n]) & (base[:, :, None] < base[:, None, :n]) & (iou >= 0.5)
        ).tril(-1)
        edges = edges & ~edges[:, :n].any(-1)[:, None, :]
        covered, owner = (edges * prob[:, None, :n]).max(2)
        discounted = prob * (1 - covered)
        chosen = discounted.argsort(dim=1, descending=True, stable=True)[:, :n]
        incoming = chosen >= n
        count = incoming.sum(1, keepdim=True)
        first = incoming.int().argsort(dim=1, descending=True, stable=True)
        additions = order.gather(1, chosen.gather(1, first))
        rank = torch.arange(n, device=old.device)[None].expand_as(old)
        boss = owner[:, :n]
        eligible = covered[:, :n] > 0
        ids = pool['ids'].gather(1, old)
        p4, p5 = level_limits(pool)
        layer = (ids >= p4).long() + (ids >= p5).long()
        group = layer.gather(1, boss)
        cross = layer != group
        if self.mode == 'discount':
            cost = discounted[:, :n]
            # Directly use the original top-k membership so ties match the C order.
            preliminary = ~torch.zeros_like(prob, dtype=torch.bool).scatter_(1, chosen, True)[:, :n]
        else:
            risk = self.risk(
                pool, boxes, logits, score, base, prob, rank, boss, eligible, edges, iou, discounted
            )
            cost = risk if self.mode == 'level' else discounted[:, :n]
            low = risk.masked_fill(~eligible, torch.inf).argsort(dim=1, stable=True)
            preliminary = torch.zeros_like(eligible).scatter_(1, low, rank < count)
        # Keep the removal count for each leader level. Cross-level duplicates go first.
        quota = (F.one_hot(group, 3) * preliminary[..., None]).sum(1)
        ranked = cost.argsort(dim=1, stable=True)
        priority = torch.where(eligible, (~cross).long(), 2)
        perm = priority.gather(1, ranked).argsort(dim=1, stable=True)
        ranked = ranked.gather(1, perm)
        keys = group.gather(1, ranked)
        pos = F.one_hot(keys, 3).cumsum(1).gather(2, keys[..., None]).squeeze(-1)
        drop = torch.zeros_like(eligible).scatter_(1, ranked, pos <= quota.gather(1, keys))
        return torch.where(drop, additions.gather(1, (drop.long().cumsum(1) - 1).clamp_min(0)), old)


@contextmanager
def level_c_selection(model, readout=None, mode='level', *, prepare_pool=None):
    """Install on the FP32 640x640 C+Q+wide G5 eval model for the duration of inference."""
    front = model.frontend
    if (
        model.training
        or front.num_queries != 300
        or front.pool_size != 1200
        or front.content_head is not None
        or front.content_attention
        or front.query_gate is not None
        or front.export_boundary_spatial
        or not front.export_boundary_evidence
        or not front.use_boundary_score
        or front.selection_penalty
    ):
        raise ValueError('Expected the original evaluation frontend')
    policy = LevelSelection.load(mode, readout).to(next(model.parameters()).device)
    raw = None

    def capture(module, args):
        nonlocal raw
        raw = args[0].detach()

    def choose(module, args, output):
        nonlocal raw
        if args[1].shape[1] != 8400 or args[3].shape[-2:] != (80, 80):
            raise ValueError('Level boundaries require a 640-square input')
        pool = output['pool']
        # Temporary scores may affect competition only. Gather every decoder input from the original pool.
        selected = policy(pool if prepare_pool is None else prepare_pool(pool, raw))
        evidence = _take(raw, selected).reshape_as(pool['selected_boundary_evidence'])
        raw = None
        return dict(
            output,
            content=_take(pool['memory'], selected).detach(),
            boxes_unact=_take(pool['coarse_unact'], selected).detach(),
            pool=dict(pool, selected_local=selected, selected_boundary_evidence=evidence),
        )

    handle = front.boundary_encoder.register_forward_pre_hook(capture)
    selection = front.register_forward_hook(choose, prepend=True)
    try:
        yield
    finally:
        selection.remove()
        handle.remove()
