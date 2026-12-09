"""Matched-mass interventions on deformable attention's existing sample points."""

import torch


def build_interventions(
    locations,
    weights,
    matched_boxes,
    eligible,
    all_gt_boxes,
    strength=0.5,
    points_per_level=(3, 6, 3),
):
    """Return neighbor/background removal arms without renormalizing weights.

    ``locations`` is [B, Q, H, P, 2], ``weights`` is [B, Q, H, P],
    and ``matched_boxes`` is normalized xyxy [B, Q, 4]. ``eligible`` is
    [B, Q]; the caller determines small-object status and the fixed coarse
    Hungarian IoU threshold. ``all_gt_boxes`` contains one [G, 4] tensor per
    image, also in normalized xyxy coordinates.

    Image and box boundaries are inclusive. The matched target takes priority
    over overlapping GTs; out-of-image points are never changed. Returned masks
    include eligibility, and ``removed_mass`` has shape [B, Q, H, L]. Each arm
    removes ``strength * min(neighbor_mass, background_mass)`` independently
    for every eligible query, head, and level. Inputs are never modified.
    """
    if not 0 <= strength <= 1:
        raise ValueError('strength must be between 0 and 1')
    if locations.ndim != 5 or locations.shape[-1] != 2:
        raise ValueError('locations must have shape [B, Q, H, P, 2]')
    if weights.shape != locations.shape[:-1]:
        raise ValueError('weights must match locations shape [B, Q, H, P]')
    batch, queries = weights.shape[:2]
    if matched_boxes.shape != (batch, queries, 4) or eligible.shape != (batch, queries):
        raise ValueError('matched_boxes and eligible must match batch/query dimensions')
    if len(all_gt_boxes) != batch:
        raise ValueError('all_gt_boxes must contain one tensor per image')
    if not points_per_level or any(count <= 0 for count in points_per_level):
        raise ValueError('points_per_level must contain positive point counts')
    if sum(points_per_level) != weights.shape[-1]:
        raise ValueError('points_per_level must partition all sample points')
    if locations.device != weights.device:
        raise ValueError('locations and weights must be on the same device')

    with torch.no_grad():
        own_boxes = matched_boxes.to(device=locations.device, dtype=locations.dtype)
        inside_image = ((locations >= 0) & (locations <= 1)).all(dim=-1)
        inside_target = (
            (locations >= own_boxes[:, :, None, None, :2])
            & (locations <= own_boxes[:, :, None, None, 2:])
        ).all(dim=-1)
        inside_any_gt = torch.zeros_like(inside_image)
        for image_index, boxes in enumerate(all_gt_boxes):
            if boxes.ndim != 2 or boxes.shape[-1] != 4:
                raise ValueError('each all_gt_boxes tensor must have shape [G, 4]')
            if boxes.shape[0] == 0:
                continue
            boxes = boxes.to(device=locations.device, dtype=locations.dtype)
            points = locations[image_index].reshape(-1, 2)
            inside_any_gt[image_index] = (
                (points[:, None, 0] >= boxes[None, :, 0])
                & (points[:, None, 1] >= boxes[None, :, 1])
                & (points[:, None, 0] <= boxes[None, :, 2])
                & (points[:, None, 1] <= boxes[None, :, 3])
            ).any(dim=-1).reshape(inside_image[image_index].shape)
        changeable = (
            inside_image & ~inside_target
            & eligible.to(device=locations.device, dtype=torch.bool)[:, :, None, None]
        )
        neighbor_mask = changeable & inside_any_gt
        background_mask = changeable & ~inside_any_gt

    neighbor_parts, background_parts, removed_parts = [], [], []
    start = 0
    for count in points_per_level:
        stop = start + count
        level_weights = weights[..., start:stop]
        level_neighbor = neighbor_mask[..., start:stop]
        level_background = background_mask[..., start:stop]
        neighbor_weights = level_weights * level_neighbor
        background_weights = level_weights * level_background
        neighbor_mass = neighbor_weights.sum(dim=-1)
        background_mass = background_weights.sum(dim=-1)
        removed = strength * torch.minimum(neighbor_mass, background_mass)
        removed_parts.append(removed)
        for mask, region_weights, mass, parts in (
            (level_neighbor, neighbor_weights, neighbor_mass, neighbor_parts),
            (level_background, background_weights, background_mass, background_parts),
        ):
            denominator = torch.where(mass > 0, mass, torch.ones_like(mass))
            reduction = region_weights * (removed / denominator).unsqueeze(-1)
            parts.append(torch.where(
                mask & (removed > 0).unsqueeze(-1),
                level_weights - reduction,
                level_weights,
            ))
        start = stop

    return {
        'neighbor': torch.cat(neighbor_parts, dim=-1),
        'background': torch.cat(background_parts, dim=-1),
        'removed_mass': torch.stack(removed_parts, dim=-1),
        'neighbor_mask': neighbor_mask,
        'background_mask': background_mask,
    }
