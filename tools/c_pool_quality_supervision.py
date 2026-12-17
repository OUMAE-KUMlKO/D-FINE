"""Class-agnostic quality supervision for every candidate in C's original pool."""

import torch

from tools.c_quality_rank_head import final_quality_targets, scalar_quality_vfl


def pool_quality_targets(pool, targets, indices):
    """Return detached BxP IoU/positive targets from the original pool matching.

    P is the complete pool (1200 in this experiment), including unselected
    matches. A matched candidate with zero IoU remains positive, so its scalar
    VFL weight is zero rather than the focal background-negative weight.
    """
    return final_quality_targets({'pred_boxes': pool['boxes']}, targets, indices)


def pool_quality_vfl(selection_scores, quality, positive, num_boxes, alpha=.75, gamma=2):
    """Full-pool scalar VFL, normalized by the caller's all-rank mean GT count.

    Scores are the actual C-max-plus-residual selection logits. No selected
    gather, final-decoder targets, or class-label modification is performed.
    """
    if selection_scores.shape != quality.shape or selection_scores.shape != positive.shape:
        raise ValueError('Selection scores and quality/positive targets must cover the same full pool')
    normalizer = torch.as_tensor(num_boxes, device=selection_scores.device,
                                 dtype=torch.float32).detach().clamp_min(1)
    return scalar_quality_vfl(selection_scores, quality, positive, normalizer, alpha=alpha, gamma=gamma)
