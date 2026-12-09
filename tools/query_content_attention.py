"""First-layer attention reweighting from the native, already sampled values."""
import math
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F


class SampleContentMatchHead(nn.Module):
    """Match actual cross-attention query (including position) to sampled content.

    The final 300 queries are ordinary queries; any leading DN queries retain
    their original weights. No additional key/value projection or sampling is used.
    """

    def __init__(self):
        super().__init__()
        self.bilinear = nn.Parameter(torch.zeros(8, 32, 32))
        self.last_stats = {}

    def forward(self, query, sampled, attention_weights):
        batch, queries, channels = query.shape
        if channels != 256 or queries < 300:
            raise ValueError('query must have shape [B,Q,256] with Q >= 300')
        if sampled.shape != (batch * 8, 32, queries, 12):
            raise ValueError('sampled must have shape [B*8,32,Q,12]')
        if attention_weights.shape != (batch, queries, 8, 12):
            raise ValueError('attention_weights must have shape [B,Q,8,12]')
        prefix = queries - 300
        with torch.autocast(device_type=query.device.type, enabled=False):
            q = query[:, prefix:].float().reshape(batch, 300, 8, 32)
            content = sampled.reshape(batch, 8, 32, queries, 12)
            content = content[:, :, :, prefix:].permute(0, 3, 1, 4, 2).float()
            q = F.layer_norm(q, (32,))
            content = F.layer_norm(content, (32,))
            matched = torch.einsum('bqhc,hcd->bqhd', q, self.bilinear.float())
            z = (matched.unsqueeze(-2) * content).sum(-1) / math.sqrt(32)
            delta = .5 * torch.tanh(z)
            original = attention_weights[:, prefix:].float()
            weighted = original * delta.exp()
            mass = original.sum(-1, keepdim=True)
            denominator = weighted.sum(-1, keepdim=True)
            # Divide first: delta == 0 is exactly identity, with a live gradient.
            scale = mass / torch.where(denominator > 0, denominator,
                                       torch.ones_like(denominator))
            corrected = (weighted * scale).to(attention_weights.dtype)
        with torch.no_grad():
            self.last_stats = {
                'weight_delta_abs_mean': (corrected.float() - original).abs().mean().detach(),
                'bias_abs_mean': delta.abs().mean().detach(),
                'bias_abs_max': delta.abs().amax().detach(),
            }
        return torch.cat((attention_weights[:, :prefix], corrected), dim=1)


def _capture_content_query(attention, args, kwargs):
    # The decoder has already added query_pos_embed to this query.
    attention._content_match_query = (
        args[0] if args else kwargs['query']) if attention.content_match_enabled else None


def _content_match_core(attention, value, value_spatial_shapes, sampling_locations,
                        attention_weights, num_points_list):
    query = attention._content_match_query
    attention._content_match_query = None
    if not attention.content_match_enabled:
        return attention._content_match_original_core(
            value, value_spatial_shapes, sampling_locations, attention_weights, num_points_list)
    if query is None:
        raise RuntimeError('enabled content matching requires the attention forward query')

    # Same operations/order as frozen deformable_attention_core_func_v2(default).
    bs, n_head, c, _ = value[0].shape
    _, len_q, _, _, _ = sampling_locations.shape
    sampling_grids = 2 * sampling_locations - 1
    sampling_grids = sampling_grids.permute(0, 2, 1, 3, 4).flatten(0, 1)
    sampling_locations_list = sampling_grids.split(num_points_list, dim=-2)
    sampling_value_list = []
    for level, (h, w) in enumerate(value_spatial_shapes):
        value_l = value[level].reshape(bs * n_head, c, h, w)
        sampling_grid_l = sampling_locations_list[level]
        sampling_value_l = F.grid_sample(
            value_l, sampling_grid_l, mode='bilinear', padding_mode='zeros', align_corners=False)
        sampling_value_list.append(sampling_value_l)

    sampled = torch.concat(sampling_value_list, dim=-1)
    corrected = attention.content_match_head(query, sampled, attention_weights)
    attn_weights = corrected.permute(0, 2, 1, 3).reshape(
        bs * n_head, 1, len_q, sum(num_points_list))
    weighted_sample_locs = sampled * attn_weights
    output = weighted_sample_locs.sum(-1).reshape(bs, n_head * c, len_q)
    with torch.no_grad():
        original_weights = attention_weights.permute(0, 2, 1, 3).reshape(
            bs * n_head, 1, len_q, sum(num_points_list))
        original_output = (sampled * original_weights).sum(-1).reshape_as(output)
        relative = (output.float() - original_output.float()).norm()
        relative = relative / original_output.float().norm().clamp_min(1e-12)
        attention.content_match_head.last_stats['output_relative_l2'] = relative.detach()
    return output.permute(0, 2, 1)


def install_content_match(model):
    """Install on the first cross-attention instance, disabled; return its head.

    Top-level hooks and a bound core keep DDP and EMA deepcopy references local
    to each attention instance. Only the head's bilinear parameter is persistent.
    """
    attention = model.decoder.decoder.layers[0].cross_attn
    if (attention.method != 'default' or attention.embed_dim != 256
            or attention.num_heads != 8 or attention.head_dim != 32
            or list(attention.num_points_list) != [3, 6, 3]):
        raise ValueError('content matching requires default attention, dim=256, heads=8, points=[3, 6, 3]')
    if hasattr(attention, 'content_match_head'):
        return attention.content_match_head
    attention.content_match_head = SampleContentMatchHead().to(
        device=next(attention.parameters()).device)
    attention.content_match_enabled = False
    attention._content_match_query = None
    attention._content_match_original_core = attention.ms_deformable_attn_core
    attention.ms_deformable_attn_core = MethodType(_content_match_core, attention)
    attention.register_forward_pre_hook(_capture_content_query, with_kwargs=True)
    return attention.content_match_head
