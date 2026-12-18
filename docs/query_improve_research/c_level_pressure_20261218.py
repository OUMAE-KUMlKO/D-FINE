"""Splice complete native and level predictions by pre-decoder evidence only."""
import contextlib
import io
import json
from pathlib import Path
import torch
import yaml
from faster_coco_eval import COCO
from c_static_split_20261217 import evaluate, difference, postprocess
from c_residual_competition_20261218 import CACHE, NATIVE, SOURCE, iou_by_slot


def main():
    val = torch.load(CACHE, map_location='cpu', weights_only=False)
    cfg = yaml.safe_load(Path(val['initialization']['config']).read_text())
    coco = COCO(cfg['val_dataloader']['dataset']['ann_file'])
    pools = torch.load(NATIVE, map_location='cpu', weights_only=False)['images']
    rows = torch.load(SOURCE/'records.pt', map_location='cpu', weights_only=False)['level']
    ids = sorted(rows)
    assert len(ids) == 548 and rows.keys() == pools.keys() == val['images'].keys()
    data = {}
    for i in ids:
        r, s, p = val['images'][i], rows[i], pools[i]['pool']
        old = s['original']
        assert torch.equal(old, r['selected_local'])
        before = r['final']['original']
        wh = coco.imgs[i]['width'], coco.imgs[i]['height']
        pre, post = [iou_by_slot(t, r).amax(0) for t in (before,s)]
        small = r['gt_small']
        score = p['logits'][old].amax(-1).sigmoid()
        data[i] = dict(native=postprocess(before,*wh), level=postprocess(s,*wh),
            cutoff=score[-1].item(), swaps=len(s['incoming']), gt=len(small),
            net50=int((((post>=.5).int()-(pre>=.5).int())*small).sum()),
            net75=int((((post>=.75).int()-(pre>=.75).int())*small).sum()))
    def replay(changed):
        with contextlib.redirect_stdout(io.StringIO()):
            return evaluate({i:data[i]['level' if i in changed else 'native'] for i in ids},ids,coco)['metrics']
    baseline = replay(set())
    level = replay(set(ids))
    assert abs(baseline[0]-30.354534)<1e-5 and abs(level[0]-30.434916)<1e-5
    result = dict(native=baseline,level=level,fields=['AP','AP50','AP75','APs'])
    for feature in ('cutoff','swaps'):
        by_value = sorted(ids, key=lambda i:data[i][feature])
        for name, group in [('low',by_value[:274]),('high',by_value[274:])]:
            delta = difference(replay(set(group)),baseline)
            row = dict(delta=delta,minimum=data[group[0]][feature],maximum=data[group[-1]][feature],
                       **{k:sum(data[i][k] for i in group) for k in ('gt','swaps','net50','net75')})
            result[feature+'_'+name] = row
            print(feature, name, row, flush=True)
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
