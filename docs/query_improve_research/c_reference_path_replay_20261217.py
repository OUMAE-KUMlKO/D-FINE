"""Separate boxes and scores for the 25040 paired endpoint outputs, without additional forward passes."""
from pathlib import Path
import json

import torch
import yaml
from faster_coco_eval import COCO
from c_qualified_oracle_ap_20261217 import evaluate
from c_reference_response_20261217 import CACHE

ROOT=Path('/cluster/home/zzy/D-FINE/output/c_reference_paths_20261217/results')


def main():
    views=torch.load(ROOT/'records.pt',map_location='cpu',weights_only=False)
    previous=json.loads((ROOT/'report.json').read_text())
    source=torch.load(CACHE,map_location='cpu',weights_only=False)
    meta=source['initialization']
    config=yaml.safe_load(Path(meta['config']).read_text())
    coco=COCO(config['val_dataloader']['dataset']['ann_file'])
    old=json.loads(Path(__file__).with_name('c_reference_gate_replay_20261217.json').read_text())
    baseline=old['metrics']['original']
    assert len(source['images'])==548 and all(v.keys()==source['images'].keys() for v in views.values())
    records={}
    for image_id,row in source['images'].items():
        native=row['final']['original']
        variants={mode:group[image_id] for mode,group in views.items()}
        variants['joint']=row['final']['geometry']
        cases={}
        for mode,alt in variants.items():
            ids=alt['pred_logits'].sigmoid().flatten().topk(300).indices
            if mode!='joint':
                cases[mode]=dict(alt,top300_indices=ids)
            cases[mode+'_boxes']=dict(native,pred_boxes=alt['pred_boxes'])
            cases[mode+'_scores']=dict(native,pred_logits=alt['pred_logits'],top300_indices=ids)
        records[image_id]=dict(final=cases)
    metrics={name:evaluate(records,coco,name) for name in cases}
    errors={mode:max(abs(a-b)*100 for a,b in zip(metrics[mode],previous['cases'][mode]['metrics12']))
            for mode in views}
    print('endpoint_error',errors,flush=True)
    delta={k:[100*(x-y) for x,y in zip(values,baseline)] for k,values in metrics.items()}
    print('deltas',{k:[round(x,6) for x in v[:4]] for k,v in delta.items()})
    by_metric={mode:[100*(a-b) for a,b in zip(metrics[mode],previous['cases'][mode]['metrics12'])]
               for mode in views}
    print('per_metric',by_metric)
    primary={mode:max(map(abs,vals[:4]))<1e-5 for mode,vals in by_metric.items()}
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(images=len(records),
        sources=[str(ROOT),str(CACHE)],endpoint_error_points=errors,endpoint_differences_points=by_metric,
        all12_within_tolerance={m:v<1e-5 for m,v in errors.items()},primary4_within_tolerance=primary,
        delta_points=delta,metrics=metrics,
        method='Retain baseline query/class indices when only boxes change, recompute when scores change. '
               'Fixed-slot mixed outputs from two detector passes, not deployable AP or an additive breakdown.'),
        indent=2)+'\n')
    assert all(primary.values())


if __name__=='__main__':
    main()
