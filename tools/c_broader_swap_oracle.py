"""Diagnostic GT swaps that also allow initially inaccurate/misclassified candidates."""
import torch

from tools.c_qualified_missed_ranking import _final_coverage, _iou
from tools.diagnose_c_qualified_swap_oracle import plan_qualified_swaps


@torch.no_grad()
def plan_broader_swaps(pool, output, targets, indices, padding):
    selected, qualified_records = plan_qualified_swaps(pool, output, targets, indices, padding)
    records = []
    for batch, (target, original) in enumerate(zip(targets, qualified_records)):
        native_selected = pool['selected_local'][batch]
        scores = pool['logits'][batch].amax(-1)
        source, destination = (value.detach().to(selected.device) for value in indices[batch])
        covered, contributors = _final_coverage(output['pred_boxes'][batch], output['pred_logits'][batch],
                                                target['boxes'], target['labels'])
        matched = torch.zeros_like(scores, dtype=torch.bool)
        matched[source] = True
        chosen = torch.zeros_like(matched)
        chosen[native_selected] = True
        eligible = source[~chosen[source] & ~covered[destination]]
        extra = eligible[~torch.isin(eligible, original['positive_pool'])]
        extra = extra[scores[extra].argsort(descending=True, stable=True)]
        slots = torch.where(~matched[native_selected] & ~contributors)[0]
        slots = slots[~torch.isin(slots, original['slots'])]
        slots = slots[scores[native_selected[slots]].argsort(stable=True)]
        potential = 0 if padding[batch] else len(extra)
        count = 0 if padding[batch] else min(len(extra), len(slots))
        extra, slots = extra[:count], slots[:count]
        gt_map = torch.full_like(scores, -1, dtype=torch.long)
        gt_map[source] = destination
        record = dict(slots=torch.cat((original['slots'], slots)),
            positive_pool=torch.cat((original['positive_pool'], extra)),
            negative_pool=torch.cat((original['negative_pool'], native_selected[slots])),
            gt_indices=torch.cat((original['gt_indices'], gt_map[extra])))
        old_count = original['slots'].numel()
        record['qualified'] = torch.arange(len(record['slots']), device=selected.device) < old_count
        positives, gt = record['positive_pool'], record['gt_indices']
        record['coarse_iou'] = _iou(pool['boxes'][batch, positives], target['boxes'][gt]).diag()
        record['c_class_correct'] = pool['logits'][batch, positives].argmax(-1) == target['labels'][gt]
        record.update(potential_extra_count=potential, dropped_extra_count=potential-count)
        selected[batch, slots] = extra
        if len(selected[batch].unique()) != selected.shape[1]:
            raise RuntimeError('Broad swaps must preserve unique candidate identities and query count')
        if not torch.equal(selected[batch, original['slots']], original['positive_pool']):
            raise RuntimeError('Additional swaps displaced an original qualified oracle candidate')
        records.append(record)
    return selected, records
