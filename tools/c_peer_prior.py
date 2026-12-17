"""Construct a C-derived peer bias once for the first decoder self-attention."""
import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def peer_features(pool, arm):
    key = {'native': 'base_logits', 'boundary': 'logits'}[arm]
    selected = pool['selected_local']

    def gather(name):
        x = pool[name]
        return x.gather(1, selected[..., None].expand(-1, -1, x.shape[-1])).float()

    logits = gather(key)
    confidence = logits.amax(-1)
    z = (confidence - confidence.mean(1, keepdim=True)) / confidence.std(
        1, keepdim=True, unbiased=False).clamp_min(1e-6)
    unit = F.normalize(logits.sigmoid(), dim=-1)
    similarity = unit @ unit.transpose(1, 2)
    center, wh = gather('boxes').chunk(2, -1)
    lo, hi = center - wh/2, center + wh/2
    overlap = (torch.minimum(hi[:, :, None], hi[:, None]) -
               torch.maximum(lo[:, :, None], lo[:, None])).clamp_min(0).prod(-1)
    area = wh.prod(-1)
    iou = overlap / (area[:, :, None] + area[:, None] - overlap).clamp_min(1e-9)
    priority = z[:, None, :].expand_as(similarity)
    return torch.stack((priority, similarity, priority*iou, similarity*iou), -1)


class PeerPrior(nn.Module):
    def __init__(self, num_heads):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(num_heads, 4))

    def forward(self, features):
        return F.linear(features, self.weight).permute(0, 3, 1, 2).flatten(0, 1)


class PeerContext:
    def __init__(self, model, head, arm):
        self.front = model.frontend
        self.attention = model.decoder.decoder.layers[0].self_attn
        self.head = head
        self.arm = arm
        self.enabled = True

    def capture(self, module, args, output):
        self.used = 0
        self.pool = output['pool']
        self.features = self.bias = None
        if self.enabled:
            self.features = peer_features(self.pool, self.arm)
            self.bias = self.head(self.features)

    def inject(self, module, args, kwargs):
        if not self.enabled:
            return
        if kwargs.get('attn_mask') is not None or self.used or self.bias is None:
            raise RuntimeError('Expected one unmasked first self-attention without denoising')
        batch, count = args[0].shape[:2]
        if self.bias.shape != (batch*module.num_heads, count, count):
            raise RuntimeError('Mismatched bias and ordinary queries')
        self.used += 1
        return args, dict(kwargs, attn_mask=self.bias)

    def __enter__(self):
        self.capture_handle = self.front.register_forward_hook(self.capture)
        self.mask_handle = self.attention.register_forward_pre_hook(self.inject, with_kwargs=True)
        return self

    def __exit__(self, *_):
        self.capture_handle.remove()
        self.mask_handle.remove()
        self.pool = self.features = self.bias = None
