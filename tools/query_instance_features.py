"""Detached final-instance keys supervise the first decoder layer's features."""

from contextlib import contextmanager

import torch
from torch.nn import functional as F


def _paired_iou(boxes, targets):
    """Elementwise IoU for normalized cxcywh boxes, evaluated without gradients."""
    lo = torch.maximum(boxes[:, :2] - boxes[:, 2:] / 2,
                       targets[:, :2] - targets[:, 2:] / 2)
    hi = torch.minimum(boxes[:, :2] + boxes[:, 2:] / 2,
                       targets[:, :2] + targets[:, 2:] / 2)
    intersection = (hi - lo).clamp_min(0).prod(-1)
    union = boxes[:, 2:].prod(-1) + targets[:, 2:].prod(-1) - intersection
    return intersection / union.clamp_min(1e-8)


def _unit_features(features):
    # Compute in float32 even under AMP; constant vectors stay finite.
    features = features.float()
    return F.normalize(F.layer_norm(features, (features.shape[-1],)), dim=-1, eps=1e-6)


def instance_feature_loss(early, late, early_predictions, final_predictions,
                          targets, early_indices, final_indices):
    """Return (unnormalized loss, eligible count, detached additive statistics).

    Inputs contain only ordinary matching queries. Each index pair maps query
    slots to actual target indices; slots may differ between decoder layers.
    Final keys must have IoU >= .5 and correct top-1 class. Early anchors must
    have IoU >= .3 and a reliable final key whose IoU is at least as high.
    Only other reliable instances of the same class and image are negatives.
    The caller divides the summed loss by the (possibly distributed) count.
    """
    loss_sum = early.sum() * 0
    stats = {name: early.new_zeros((), dtype=torch.float32) for name in (
        'consistency_sum', 'contrast_sum', 'positive_cosine_sum',
        'hardest_negative_cosine_sum', 'margin_sum', 'anchor_count',
        'anchors_with_negatives', 'teacher_key_count', 'early_iou_sum',
        'final_iou_sum', 'different_slot_count',
    )}
    for image, target in enumerate(targets):
        with torch.no_grad():
            early_queries, early_gt = (index.to(early.device) for index in early_indices[image])
            final_queries, final_gt = (index.to(early.device) for index in final_indices[image])
            gt_boxes = target['boxes'].detach().to(device=early.device, dtype=torch.float32)
            gt_labels = target['labels'].detach().to(early.device)
            final_boxes = final_predictions['pred_boxes'][image].detach().float()
            final_iou = _paired_iou(final_boxes[final_queries], gt_boxes[final_gt])
            final_classes = final_predictions['pred_logits'][image].detach().argmax(-1)
            reliable = (final_iou >= .5) & (final_classes[final_queries] == gt_labels[final_gt])
            key_queries = final_queries[reliable]
            key_gt = final_gt[reliable]
            key_iou = final_iou[reliable]
            stats['teacher_key_count'] += reliable.sum().float()
            if key_queries.numel() == 0 or early_queries.numel() == 0:
                continue
            early_boxes = early_predictions['pred_boxes'][image].detach().float()
            early_iou = _paired_iou(early_boxes[early_queries], gt_boxes[early_gt])
            same_gt = early_gt[:, None] == key_gt[None, :]
            positive_key = same_gt.long().argmax(-1)
            eligible = same_gt.any(-1) & (early_iou >= .3) & (key_iou[positive_key] >= early_iou)
            anchor_queries = early_queries[eligible]
            anchor_gt = early_gt[eligible]
            positive_key = positive_key[eligible]
            if anchor_queries.numel() == 0:
                continue
            allowed = gt_labels[anchor_gt, None] == gt_labels[key_gt][None, :]
            negatives = allowed & (anchor_gt[:, None] != key_gt[None, :])
            has_negative = negatives.any(-1)

        anchors = _unit_features(early[image, anchor_queries])
        keys = _unit_features(late[image, key_queries].detach())
        cosine = anchors @ keys.transpose(0, 1)
        positive_cosine = cosine.gather(1, positive_key[:, None]).squeeze(1)
        consistency = 1 - positive_cosine
        logits = (cosine / .1).masked_fill(~allowed, -torch.inf)
        contrast = F.cross_entropy(logits, positive_key, reduction='none')
        loss_sum = loss_sum + consistency.sum() + contrast.sum()

        with torch.no_grad():
            hardest_negative = cosine.detach().masked_fill(~negatives, -torch.inf).max(-1).values
            stats['consistency_sum'] += consistency.detach().sum()
            stats['contrast_sum'] += contrast.detach().sum()
            stats['positive_cosine_sum'] += positive_cosine.detach().sum()
            stats['hardest_negative_cosine_sum'] += hardest_negative[has_negative].sum()
            stats['margin_sum'] += (positive_cosine.detach()[has_negative]
                                    - hardest_negative[has_negative]).sum()
            stats['anchor_count'] += eligible.sum().float()
            stats['anchors_with_negatives'] += has_negative.sum().float()
            stats['early_iou_sum'] += early_iou[eligible].sum()
            stats['final_iou_sum'] += key_iou[positive_key].sum()
            stats['different_slot_count'] += (anchor_queries != key_queries[positive_key]).sum().float()
    return loss_sum, stats['anchor_count'], stats


class InstanceFeatureCapture:
    """Temporarily capture the first/final layer outputs, excluding DN queries."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.early = None
        self.late = None

    def _early_hook(self, module, args, output):
        self.early = output[:, -300:]

    def _late_hook(self, module, args, output):
        self.late = output[:, -300:].detach()

    @contextmanager
    def attached(self, model):
        """Clear at entry and remove hooks on exit; retain outputs until clear()."""
        self.clear()
        layers = model.decoder.decoder.layers
        handles = []
        try:
            handles.append(layers[0].register_forward_hook(self._early_hook))
            handles.append(layers[-1].register_forward_hook(self._late_hook))
            yield self
        finally:
            for handle in handles:
                handle.remove()
