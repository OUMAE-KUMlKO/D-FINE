"""Training-only ranking pairs for qualified, unselected C pool positives."""

import torch
from torch import nn
from torch.nn import functional as F


def _iou(boxes, targets):
    boxes = torch.cat((boxes[:, :2] - boxes[:, 2:] / 2,
                       boxes[:, :2] + boxes[:, 2:] / 2), -1)
    targets = torch.cat((targets[:, :2] - targets[:, 2:] / 2,
                         targets[:, :2] + targets[:, 2:] / 2), -1)
    lower = torch.maximum(boxes[:, None, :2], targets[None, :, :2])
    upper = torch.minimum(boxes[:, None, 2:], targets[None, :, 2:])
    intersection = (upper - lower).clamp_min(0).prod(-1)
    union = ((boxes[:, 2:] - boxes[:, :2]).clamp_min(0).prod(-1)[:, None]
             + (targets[:, 2:] - targets[:, :2]).clamp_min(0).prod(-1)[None] - intersection)
    return intersection / union.clamp_min(torch.finfo(intersection.dtype).tiny)


def _final_coverage(boxes, logits, gt_boxes, gt_labels):
    """Return per-GT coverage and per-query contribution after native budgets."""
    classes = logits.shape[-1]
    top = logits.sigmoid().flatten().topk(min(300, logits.numel())).indices
    queries, labels = top // classes, top % classes
    keep = torch.zeros_like(labels, dtype=torch.bool)
    for label in labels.unique():
        positions = torch.where(labels == label)[0]
        keep[positions[:100]] = True
    matches = ((_iou(boxes, gt_boxes)[queries] >= .5)
               & (labels[:, None] == gt_labels[None]) & keep[:, None])
    contributed = torch.zeros(len(boxes), dtype=torch.bool, device=boxes.device)
    contributed[queries[matches.any(-1)]] = True
    return matches.any(0), contributed


@torch.no_grad()
def build_qualified_missed_pairs(pool, outputs, targets, indices):
    """Build detached pair indices using this forward's original pool matching.

    At most one legal selected negative is chosen per image, shared by all of
    that image's qualified positives. GT is used only during training.
    """
    logits, boxes = pool['logits'].detach(), pool['boxes'].detach()
    result = {key: [] for key in ('batch_indices', 'pos_pool_indices', 'pos_labels', 'neg_pool_indices')}
    for batch, (target, matching) in enumerate(zip(targets, indices)):
        source, destination = (value.detach().to(device=logits.device) for value in matching)
        if not source.numel():
            continue
        gt_boxes, gt_labels = target['boxes'].detach(), target['labels'].detach()
        selected = pool['selected_local'][batch].detach()
        if len(selected) != outputs['pred_boxes'].shape[1]:
            raise ValueError('Final query order must match the selected C candidates')
        covered, contributors = _final_coverage(outputs['pred_boxes'][batch].detach(),
            outputs['pred_logits'][batch].detach(), gt_boxes, gt_labels)
        selected_mask = torch.zeros(logits.shape[1], dtype=torch.bool, device=logits.device)
        selected_mask[selected] = True
        matched_mask = torch.zeros_like(selected_mask)
        matched_mask[source] = True
        paired_iou = _iou(boxes[batch, source], gt_boxes)[torch.arange(len(source), device=logits.device), destination]
        positive_mask = (~selected_mask[source] & (paired_iou >= .5)
                         & (logits[batch, source].argmax(-1) == gt_labels[destination])
                         & ~covered[destination])
        positives = source[positive_mask]
        negatives = selected[~matched_mask[selected] & ~contributors]
        if not positives.numel() or not negatives.numel():
            continue
        scores = logits[batch, negatives].amax(-1)
        negative = negatives[scores.argmin()]
        result['batch_indices'].append(torch.full_like(positives, batch))
        result['pos_pool_indices'].append(positives)
        result['pos_labels'].append(gt_labels[destination[positive_mask]])
        result['neg_pool_indices'].append(negative.expand_as(positives))
    return {key: torch.cat(value) if value else torch.empty(0, device=logits.device, dtype=torch.long)
            for key, value in result.items()}


def qualified_missed_ranking_loss(logits, pairs, normalizer):
    """Unweighted pair sum; the runner applies the fixed auxiliary weight0.1."""
    if not pairs['batch_indices'].numel():
        return logits.sum() * 0
    batch = pairs['batch_indices']
    positive = logits[batch, pairs['pos_pool_indices'], pairs['pos_labels']]
    negative = logits[batch, pairs['neg_pool_indices']].max(-1).values
    if isinstance(normalizer, torch.Tensor):
        normalizer = normalizer.detach().clamp_min(1)
    else:
        normalizer = max(float(normalizer), 1.)
    return F.softplus(negative - positive).sum() / normalizer


class CScoreMLP(nn.Module):
    """References the original C scoring modules; never register this on model."""
    def __init__(self, frontend):
        super().__init__()
        self.boundary_encoder = frontend.boundary_encoder
        self.fusion = frontend.fusion
        self.delta_projection = frontend.delta_projection

    def forward(self, evidence, base_logits, classifier_weight):
        with torch.autocast(device_type=evidence.device.type, enabled=False):
            encoded = self.boundary_encoder(evidence.detach().float())
            delta = self.delta_projection(self.fusion(encoded))
            return base_logits.detach().float() + F.linear(delta, classifier_weight.detach().float(), bias=None)


class CScoreCapture:
    """Capture real C inputs; shadow MLP calls must not replace the actual pool."""
    def __init__(self, model):
        self.model, self.frontend = model, model.frontend
        self._handles = []
        self._clear()

    def _clear(self):
        self._inside = False
        self._evidence = self.pool = None

    def _prepare(self, _module, _args):
        self._clear()
        self._inside = True

    def _capture_evidence(self, _module, args):
        if self._inside:
            self._evidence = args[0].detach()

    def _capture_pool(self, _module, _args, output):
        self.pool = {key: value.detach() if isinstance(value, torch.Tensor) else value
                     for key, value in output['pool'].items()}
        self._inside = False

    def inputs(self):
        if self.pool is None or self._evidence is None:
            raise RuntimeError('Run the actual model forward before shadow C scoring')
        return self._evidence, self.pool['base_logits'], self.model.decoder.enc_score_head.weight.detach()

    def __enter__(self):
        if self._handles:
            raise RuntimeError('C score capture is already active')
        self._clear()
        self._handles = [self.frontend.register_forward_pre_hook(self._prepare),
                         self.frontend.boundary_encoder.register_forward_pre_hook(self._capture_evidence),
                         self.frontend.register_forward_hook(self._capture_pool)]
        return self

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles = []
        self._clear()

    def __exit__(self, *_):
        self.close()
