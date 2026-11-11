"""Evaluation-only selection using existing directed same-instance relations.

After selecting a candidate j, every remaining i loses at most ``strength``
score units, according to its strongest valid i->j relation to the selected
set. No candidate is discarded and no model parameter or base score is changed.
"""

import math

import torch


@torch.no_grad()
def select_relation_soft(score, relation_logits, neighbor_indices, neighbor_valid,
                         strength: float, num_queries: int = 300):
    """Return distinct pool indices [B,Q], breaking score ties by pool index.

    ``score`` is the existing class-logit + 0.5 * representative-logit score.
    Relation tensors have shape [B,M,K]; invalid/padded edges never contribute.
    The sequential loop stays on the input device without per-step host reads.
    """
    if score.ndim != 2 or relation_logits.ndim != 3:
        raise ValueError("Expected score [B,M] and relations [B,M,K]")
    if (relation_logits.shape[:2] != score.shape
            or neighbor_indices.shape != relation_logits.shape
            or neighbor_valid.shape != relation_logits.shape
            or relation_logits.shape[-1] == 0):
        raise ValueError("Relation and neighbor tensor dimensions must agree")
    if not math.isfinite(strength) or strength < 0:
        raise ValueError("strength must be finite and nonnegative")
    if not 0 < num_queries <= score.shape[1]:
        raise ValueError("num_queries must be between one and the pool size")
    if strength == 0:
        return score.argsort(dim=1, descending=True, stable=True)[:, :num_queries]

    probability = relation_logits.sigmoid().masked_fill(~neighbor_valid, 0)
    penalty = torch.zeros_like(score)
    chosen = torch.zeros_like(score, dtype=torch.bool)
    selected = torch.empty((score.shape[0], num_queries), dtype=torch.long, device=score.device)
    for step in range(num_queries):
        adjusted = (score - strength * penalty).masked_fill(chosen, -torch.inf)
        current = adjusted.argmax(dim=1)
        selected[:, step] = current
        chosen.scatter_(1, current[:, None], True)
        if step + 1 < num_queries:
            incoming = probability.masked_fill(
                neighbor_indices != current[:, None, None], 0).amax(dim=-1)
            penalty = torch.maximum(penalty, incoming)
    return selected


def replace_frontend_selection(output, selected):
    """Gather selection-only decoder inputs without mutating the native output.

    Content and references retain the native detach semantics; encoder outputs
    remain gathers of the original candidate predictions. This helper does not
    alter the candidate pool, scores, model parameters, or training flags.
    """
    def gather(values):
        return values.gather(1, selected[..., None].expand(-1, -1, values.shape[-1]))

    pool = dict(output["pool"])
    content = gather(pool["memory"]).detach()
    references = gather(pool["coarse_unact"]).detach()
    pool.update(selected_local=selected, delta_content=torch.zeros_like(content),
                delta_box=torch.zeros_like(references))
    result = dict(output)
    result.update(content=content, boxes_unact=references,
                  enc_logits=gather(pool["logits"]), enc_boxes=gather(pool["boxes"]), pool=pool)
    return result
