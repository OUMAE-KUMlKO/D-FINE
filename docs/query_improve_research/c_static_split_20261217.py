"""Descriptive paired image split and per-category AP for the frozen 25047 static selection."""
from pathlib import Path
import contextlib
import io
import json
import torch
import yaml
import numpy as np
from faster_coco_eval import COCO
from faster_coco_eval.utils.pytorch import FasterCocoEvaluator
from c_reference_response_20261217 import CACHE
from c_qualified_oracle_ap_20261217 import postprocess

SOURCE=Path('/cluster/home/zzy/D-FINE/output/c_coverage_risk_20261217/results')


def evaluate(records,ids,coco):
    evaluator=FasterCocoEvaluator(coco,['bbox'])
    evaluator.world_size=1
    for start in range(0,len(ids),32):
        evaluator.update({i:records[i] for i in ids[start:start+32]})
    evaluator.synchronize_between_processes()
    evaluator.accumulate()
    evaluator.summarize()
    result=evaluator.coco_eval['bbox']
    p=result.eval['precision']
    categories={}
    for j,key in enumerate(result.params.catIds):
        vals=[]
        for t,a in [(slice(None),0),(0,0),(5,0),(slice(None),1)]:
            arr=p[t,:,j,a,-1]
            vals.append(100*float(arr[arr>=0].mean()) if (arr>=0).any() else None)
        categories[coco.cats[key]['name']]=vals
    return dict(metrics=(np.asarray(result.stats)[:4]*100).tolist(),categories=categories)


def difference(a,b):
    return [x-y if x is not None and y is not None else None for x,y in zip(a,b)]


def main():
    source=torch.load(CACHE,map_location='cpu',weights_only=False)
    cfg=yaml.safe_load(Path(source['initialization']['config']).read_text())
    coco=COCO(cfg['val_dataloader']['dataset']['ann_file'])
    static=torch.load(SOURCE/'records.pt',map_location='cpu',weights_only=False)['static']
    reported=json.loads((SOURCE/'report.json').read_text())['cases']
    records=dict(original={},static={})
    for im,row in source['images'].items():
        assert torch.equal(static[im]['original'],row['selected_local'])
        wh=coco.imgs[im]['width'],coco.imgs[im]['height']
        records['original'][im]=postprocess(row['final']['original'],*wh)
        records['static'][im]=postprocess(static[im],*wh)
    ids=sorted(static)
    assert len(ids)==548
    shuffle=np.random.default_rng(0).permutation(ids).tolist()
    output={}
    for key,index in [('full',ids),('A',sorted(shuffle[:274])),('B',sorted(shuffle[274:]))]:
        with contextlib.redirect_stdout(io.StringIO()):
            base,test=[evaluate(rows,index,coco) for rows in records.values()]
        changes=difference(test['metrics'],base['metrics'])
        by_class={name:difference(vals,base['categories'][name]) for name,vals in test['categories'].items()}
        output[key]=dict(images=len(index),original=base,static=test,delta_points=changes,class_delta=by_class)
        print(key,[round(v,6) for v in changes],flush=True)
        if key=='full':
            for name,delta in by_class.items():
                print(name,[round(v,4) if v is not None else None for v in delta],flush=True)
            for name,row in [('original',base),('static',test)]:
                err=difference(row['metrics'],[100*v for v in reported[name]['metrics12'][:4]])
                output[key][name]['replay_error']=err
                assert max(map(abs,err))<1e-5,err
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(source=str(SOURCE),native=str(CACHE),
        fields=['AP','AP50','AP75','APs'],splits=output,method='Original GPU top300. Paired, sorted image IDs '
        'shuffled by numpy default_rng(0), then split once in two. Re-evaluate each half separately. Same '
        'validation data, descriptive variation only. No independence or statistical significance claim.'),
        ensure_ascii=False,indent=2)+'\n')


if __name__=='__main__':
    main()
