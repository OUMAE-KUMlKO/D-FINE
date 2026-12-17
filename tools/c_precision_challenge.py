"""GT-only paired substitutions for already covered, imprecise small objects."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.c_qualified_missed_ranking import _iou

BASE = Path('/cluster/home/zzy/D-FINE/output')
NATIVE = BASE/'c_native_class_ranking_20261217/results/records.pt'
QUALIFIED = BASE/'c_qualified_swap_oracle_retry_20261217/results/records.pt'


def budget_matrix(predictions, top, classes, gt, labels):
    category = top % classes
    keep = torch.zeros_like(category, dtype=torch.bool)
    for c in category.unique():
        keep[torch.where(category == c)[0][:100]] = True
    return _iou(predictions, gt)[top//classes] * ((category[:,None] == labels) & keep[:,None])


def challenge(boxes, logits, selected, matched, predictions, top, gt, labels, small):
    counts = Counter()
    if not len(gt):
        return [], counts
    classes = logits.shape[-1]
    final = budget_matrix(predictions, top, classes, gt, labels)
    best, position = final.max(0)
    owner = top[position] // classes
    hits = torch.zeros(len(selected), len(gt), dtype=torch.bool)
    q, g = torch.where(final >= .5)
    hits[top[q]//classes, g] = True
    eligible = small & (best >= .5) & (best < .75)
    overlap = _iou(boxes, gt)
    selected_iou = overlap[selected].amax(0)
    outside = overlap.clone()
    outside[selected] = -1
    counts['eligible'] = int(eligible.sum())
    counts['outside75'] = int((eligible & (outside.amax(0) >= .75)).sum())
    counts['inside75'] = int((eligible & (selected_iou >= .75)).sum())
    counts['owner75'] = int((eligible & (overlap[selected[owner],torch.arange(len(gt))] >= .75)).sum())
    # A challenger can represent only its highest-IoU GT, even in a crowd.
    outside.masked_fill_(overlap.argmax(1)[:,None] != torch.arange(len(gt)), -1)
    quality, candidate = outside.max(0)
    valid = eligible & (quality > selected_iou) & (quality > best) & (hits[owner].sum(1) == 1)
    targets = torch.where(valid)[0]
    counts['qualified_before_spare'] = len(targets)
    spare = torch.where(~torch.isin(selected, matched) & ~hits.any(1))[0]
    spare = spare[logits[selected[spare]].amax(-1).argsort(stable=True)]
    targets = targets[(quality-best)[targets].argsort(descending=True,stable=True)][:len(spare)]
    spare = spare[:len(targets)]
    positive, incumbent = candidate[targets], owner[targets]
    assert len(positive.unique()) == len(incumbent.unique()) == len(targets)
    assert not torch.isin(positive,selected).any() and not torch.isin(incumbent,spare).any()
    counts['paired'] = len(targets)
    counts['incoming75'] = int((quality[targets] >= .75).sum())
    counts['incoming_class_correct'] = int((logits[positive].argmax(-1)==labels[targets]).sum())
    return torch.stack([targets, positive, incumbent, spare],1).tolist(), counts


def prepare(output):
    native, cached = [torch.load(p, map_location='cpu', weights_only=False)['images'] for p in (NATIVE, QUALIFIED)]
    assert native.keys() == cached.keys() and len(native)==548
    total, actions = Counter(), {}
    for image_id, a in native.items():
        b = cached[image_id]
        pool, pred = a['pool'], a['modes']['original']
        for x,y in [(pool['ids'], b['pool_ids']), (pool['boxes'], b['pool_boxes']),
                    (pred['selected_local'], b['selected_original']), (a['gt_labels'],b['gt_labels']),
                    (a['gt_boxes'],b['gt_boxes']), (pred['pred_boxes'],b['final']['original']['pred_boxes']),
                    (pred['pred_logits'],b['final']['original']['pred_logits'])]:
            assert torch.equal(x,y)
        rows, counts = challenge(pool['boxes'],pool['logits'],pred['selected_local'],a['matched_pool_local'],
                                 pred['pred_boxes'],b['final']['original']['top300_indices'],
                                 a['gt_boxes'],a['gt_labels'],b['gt_small'])
        if rows:
            actions[image_id] = rows
        total.update(counts)
    report = dict(counts=dict(total, images_with_actions=len(actions)), inputs=[str(NATIVE),str(QUALIFIED)],
                  columns=['gt_index','incoming_pool','incumbent_slot','spare_slot'], actions=actions)
    print(report['counts'])
    output.write_text(json.dumps(report,separators=(',',':'))+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    prepare(parser.parse_args().output)
