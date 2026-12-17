"""Independent final-quality residual for C's candidate ranking only."""

import torch
from torch import nn
from torch.nn import functional as F

from src.zoo.dfine.box_ops import box_cxcywh_to_xyxy, box_iou


class CQualityRankHead(nn.Module):
    def __init__(self, evidence_dim, hidden_dim=256, mode='boundary_linear', num_classes=10,
                 normal=3):
        super().__init__()
        self.mode = mode
        self.class_aware = mode == 'joint_class_mlp'
        self.raw_evidence = mode == 'joint_raw_mlp'
        if mode == 'boundary_linear':
            self.projection = nn.Linear(evidence_dim, 1)
            output_projection = self.projection
        elif mode in ('joint_mlp', 'joint_class_mlp', 'joint_raw_mlp'):
            self.memory_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)
            input_dim = 4 * normal * evidence_dim if self.raw_evidence else evidence_dim
            if self.raw_evidence:
                self.evidence_norm = nn.LayerNorm(input_dim, elementwise_affine=False)
            self.projection = nn.Sequential(nn.Linear(input_dim + hidden_dim, 32),
                                            nn.GELU(), nn.Linear(32, num_classes if self.class_aware else 1))
            output_projection = self.projection[-1]
        else:
            raise ValueError(f'Unknown independent ranking mode: {mode}')
        nn.init.zeros_(output_projection.weight)
        nn.init.zeros_(output_projection.bias)
        self.enabled = True

    def forward(self, base_scores, fused_evidence, pool_memory=None):
        with torch.autocast(device_type=fused_evidence.device.type, enabled=False):
            inputs = fused_evidence.detach().float()
            if self.raw_evidence:
                inputs = self.evidence_norm(inputs)
            if self.mode in ('joint_mlp', 'joint_class_mlp', 'joint_raw_mlp'):
                if pool_memory is None:
                    raise ValueError('Joint ranking requires candidate memory')
                inputs = torch.cat((inputs, self.memory_norm(pool_memory.detach().float())), dim=-1)
            residual = self.projection(inputs)
            if not self.class_aware:
                residual = residual.squeeze(-1)
            return base_scores.detach().float() + residual


def install_quality_rank_head(model_or_frontend, mode='boundary_linear'):
    frontend = getattr(model_or_frontend, 'frontend', model_or_frontend)
    if not frontend.use_boundary_score:
        raise ValueError('Independent quality ranking requires C boundary scoring')
    if not hasattr(frontend, 'quality_rank_head'):
        frontend.quality_rank_head = CQualityRankHead(
            frontend.evidence_dim, hidden_dim=frontend.hidden_dim, mode=mode,
            num_classes=frontend.num_classes, normal=frontend.normal).to(
                device=frontend.delta_projection.weight.device, dtype=torch.float32)
    elif frontend.quality_rank_head.mode != mode:
        raise ValueError('A different independent ranking mode is already installed')
    return frontend.quality_rank_head


def scalar_quality_vfl(logits, quality, positive, num_boxes, alpha=.75, gamma=2):
    """Scalar VFL over already-selected queries; no unselected negatives."""
    with torch.autocast(device_type=logits.device.type, enabled=False):
        logits = logits.float()
        quality = quality.detach().to(logits)
        positive = positive.detach().to(logits)
        weight = alpha * logits.detach().sigmoid().pow(gamma) * (1 - positive) + quality
        return F.binary_cross_entropy_with_logits(
            logits, quality, weight=weight, reduction='sum') / num_boxes


@torch.no_grad()
def final_quality_targets(outputs, targets, indices):
    """Use the final one-to-one matching in ordinary-query order."""
    boxes = outputs['pred_boxes'].detach().float()
    quality = boxes.new_zeros(boxes.shape[:2])
    positive = torch.zeros(boxes.shape[:2], dtype=torch.bool, device=boxes.device)
    for batch, ((src, dst), target) in enumerate(zip(indices, targets)):
        src, dst = src.to(boxes.device), dst.to(boxes.device)
        target_boxes = target['boxes'].detach().to(boxes)[dst]
        quality[batch, src] = box_iou(box_cxcywh_to_xyxy(boxes[batch, src]),
                                     box_cxcywh_to_xyxy(target_boxes))[0].diag()
        positive[batch, src] = True
    return quality, positive
