"""Conditional concordance of C and native logits with COCO matches at close final scores."""
import contextlib
import io
import json
from pathlib import Path
import sys

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = Path('/cluster/home/zzy/D-FINE/output')
CONTRIB = ROOT / 'c_query_contribution_diagnostic_20261215'
NATIVE = ROOT / 'c_native_class_ranking_20261217/results/records.pt'
sys.path.insert(0, str(CONTRIB / 'analysis_source'))
from c_query_contribution_stats import _predictions

GEOM = ROOT / 'c_coarse_geometry_transfer_retry_20261217/results/records.pt'
NAMES = ('final', 'native_max', 'c_max', 'native_class', 'c_class',
         'native_final_iou', 'geometry_final_iou', 'geometry_native_iou', 'geometry_iou_gain')


def same_box_iou(x, y):
    a, b = x[:,:2], y[:,:2]
    w, h = x[:,2:]/2, y[:,2:]/2
    inter = (torch.minimum(a+w,b+h)-torch.maximum(a-w,b-h)).clamp_min(0).prod(-1)
    return inter/(4*(w.prod(-1)+h.prod(-1))-inter).clamp_min(1e-9)


def adjacent(scores, gap=.01):
    # Fix disjoint pairs before looking at matches. No pairing across classes or images.
    i = 0
    while i + 1 < len(scores):
        if scores[i] - scores[i+1] <= gap:
            yield i, i+1
            i += 2
        else:
            i += 1


def main():
    assert list(adjacent([.9, .7, .699, .698, .697, .5])) == [(1, 2), (3, 4)]
    orig = torch.load(CONTRIB/'results/on_records.pt', map_location='cpu', weights_only=False)
    records = torch.load(NATIVE, map_location='cpu', weights_only=False)['images']
    assert len(orig) == 548 and records.keys() == orig.keys()
    geom = torch.load(GEOM, map_location='cpu', weights_only=False)['images']
    groups, logits, agreement = {}, {}, {}
    for image_id, on in orig.items():
        row = records[image_id]
        mode = row['modes']['original']
        ids = on['pool_ids'][on['selected_local']]
        assert torch.equal(mode['selected_ids'], ids)
        assert torch.equal(mode['pred_logits'], on['logits']) and torch.equal(mode['pred_boxes'], on['boxes'])
        g = geom[image_id]
        assert torch.equal(g['selected_ids'], ids) and torch.equal(g['coarse_boxes_original'], row['pool']['boxes'])
        old, new = [g['coarse_boxes_'+k][g['selected_local']] for k in ('original', 'geometry')]
        before, after = [same_box_iou(x,on['boxes']) for x in (old,new)]
        agreement[image_id] = torch.stack([before,after,same_box_iou(old,new),after-before],1).numpy()
        groups[image_id] = dict.fromkeys(ids.tolist(), 'on')
        logits[image_id] = np.stack([row['pool'][k][mode['selected_local']].numpy()
                                     for k in ('base_logits', 'logits')], -1)
    annotations = json.loads((CONTRIB/'results/report.json').read_text())['metadata']['annotations']
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(annotations)
        dt = gt.loadRes(_predictions(orig, groups))
        ev = COCOeval(gt, dt, 'bbox')
        ev.params.iouThrs = np.array([.5, .75])
        ev.params.areaRng = [[0., 1e10], [0., 1024.]]
        ev.params.areaRngLbl = ['all', 'small']
        ev.params.maxDets = [100]
        ev.evaluate()
    summary = {}
    for row in ev.evalImgs:
        if not row or len(row['dtIds']) < 2:
            continue
        im, cat = int(row['image_id']), int(row['category_id'])
        size = 'small' if row['aRng'][1] == 1024 else 'all'
        for i, j in adjacent(row['dtScores']):
            q = [dt.anns[row['dtIds'][k]]['query_index'] for k in (i,j)]
            pair = logits[im][q]
            values = np.column_stack((np.array(row['dtScores'])[[i,j]], pair.max(1), pair[:,cat], agreement[im][q]))
            for t, threshold in enumerate(ev.params.iouThrs):
                if row['dtIgnore'][t,[i,j]].any():
                    continue
                matched = row['dtMatches'][t,[i,j]] > 0
                if matched.sum() != 1:
                    continue
                wins = (np.sign(values[int(matched[1])] - values[int(matched[0])]) + 1) / 2
                summary.setdefault(f'{size}@{threshold}', []).append((im, wins))
    report = dict(images=len(records), sources=[str(CONTRIB),str(NATIVE),str(GEOM)],
        protocol='COCO maxDets100, same image/class, descending greedy disjoint adjacent pairs, '
                 'final probability gap <=0.01 before considering TP/FP, ignore excluded, one TP and one FP. '
                 'Fraction scoring TP higher, ties count half. Class refers to the final detection class.',
        limitation='Conditional association only. COCO matching itself uses the final ordering. No new AP or model forward.',
        rows={})
    for key, rows in sorted(summary.items()):
        wins = np.stack([w for _,w in rows])
        report['rows'][key] = dict(pairs=len(rows), images=len(set(i for i,_ in rows)),
            win_rate=dict(zip(NAMES,wins.mean(0).tolist())),
            c_max_better=int((wins[:,2]>wins[:,1]).sum()), native_max_better=int((wins[:,2]<wins[:,1]).sum()))
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['rows']))


if __name__ == '__main__':
    main()
