"""Recombine 24669 cached final predictions by encoder ID before class-query Top300."""
import json
from pathlib import Path

import torch
from faster_coco_eval import COCO
from c_qualified_oracle_ap_20261217 import METRICS, evaluate

ROOT = Path('/cluster/home/zzy/D-FINE/output/c_query_contribution_diagnostic_20261215/results')


def check_alignment():
    def record(pool, slots, values):
        x = torch.tensor(values).float().unsqueeze(1)
        return dict(pool_ids=torch.tensor(pool), selected_local=torch.tensor(slots),
                    logits=x, boxes=x + 100)
    on = record([31, 42, 50, 6], [3, 1, 2], [6, 42, 50])
    off = record([50, 6, 42, 31], [0, 3, 1], [500, 310, 60])
    logits, boxes, n = align(on, off)
    assert n == 2 and logits[:, 0].tolist() == [60, 42, 500]
    assert boxes[:, 0].tolist() == [160, 142, 600] and on['logits'][0].item() == 6


def align(on, off):
    left, right = [r['pool_ids'][r['selected_local']] for r in (on, off)]
    assert left.unique().numel() == right.unique().numel() == left.numel() == right.numel()
    left_idx, right_idx = torch.where(left[:, None] == right[None])
    logits, boxes = on['logits'].clone(), on['boxes'].clone()
    logits[left_idx] = off['logits'][right_idx]
    boxes[left_idx] = off['boxes'][right_idx]
    return logits, boxes, left_idx.numel()


def final(logits, boxes):
    indices = logits.sigmoid().flatten().topk(300).indices
    return dict(pred_logits=logits, pred_boxes=boxes, top300_indices=indices)


def delta(new, old):
    return [100 * (x - y) for x, y in zip(new, old)]


def main():
    check_alignment()
    report = json.loads((ROOT / 'report.json').read_text())
    coco = COCO(report['metadata']['annotations'])
    on, off = [torch.load(ROOT / f'{mode}_records.pt', map_location='cpu', weights_only=False)
               for mode in ('on', 'off')]
    assert len(on) == 548 and on.keys() == off.keys() == set(coco.getImgIds())
    retained = 0
    records = {}
    changed = dict(on=0, off=0)
    for image_id, a in on.items():
        b = off[image_id]
        logits, boxes, count = align(a, b)
        retained += count
        cases = dict(on=final(a['logits'], a['boxes']), off=final(b['logits'], b['boxes']),
                     R_off_logits=final(logits, a['boxes']), R_off_boxes=final(a['logits'], boxes),
                     R_off_both=final(logits, boxes))
        for mode, original in [('on', a), ('off', b)]:
            saved = original['prediction_query'] * 10 + original['prediction']['labels']
            changed[mode] += int(not torch.equal(saved.sort().values,
                                                 cases[mode]['top300_indices'].sort().values))
        records[image_id] = dict(final=cases)
    assert retained == 92288
    scores, errors = {}, {}
    for mode in cases:
        scores[mode] = evaluate(records, coco, mode)
        if mode in ('on', 'off'):
            errors[mode] = delta(scores[mode], report['cases'][mode]['metrics12'])
            assert max(map(abs, errors[mode])) <= 1e-5, errors
        print(mode, [round(x * 100, 6) for x in scores[mode][:4]], flush=True)
    output = dict(source=str(ROOT), annotations=report['metadata']['annotations'],
                  checkpoint=report['metadata']['checkpoint'], component=report['metadata']['component'],
                  images=len(records), retained=retained, promoted=300 * len(records) - retained,
                  protocol='ON query IDs and positions held fixed. Replace shared IDs with OFF final '
                           'outputs by encoder ID. Recompute FP32 sigmoid, class-query Top300 and '
                           'original-size boxes on CPU for all arms, then COCO bbox maxDets 1/10/100.',
                  limitation='Output recombination requires both cached contexts. It neither runs a '
                             'single modified decoder nor identifies a particular layer or mechanism.',
                  metric_names=METRICS, metrics12=scores,
                  delta_vs_on_points={k: delta(v, scores['on']) for k, v in scores.items()},
                  cpu_minus_gpu_points=errors, cpu_tolerance_points=1e-5,
                  images_with_changed_top300_membership_vs_gpu=changed)
    Path(__file__).with_suffix('.json').write_text(json.dumps(output, indent=2) + '\n')
    print('errors', errors, 'changed', changed)
    for mode, values in output['delta_vs_on_points'].items():
        print(mode, [round(x, 6) for x in values[:4]])


if __name__ == '__main__':
    main()
