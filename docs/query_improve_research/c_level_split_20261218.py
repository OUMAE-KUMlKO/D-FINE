"""Compare 25052 with the archived 25047 paired splits. No refit or new inference."""
from pathlib import Path
import contextlib
import io
import json
import torch
import yaml
from faster_coco_eval import COCO
import numpy as np
from c_static_split_20261217 import evaluate,difference,postprocess
from c_residual_competition_20261218 import SOURCE


def main():
    settings=json.loads((SOURCE/'settings.json').read_text())
    cfg=yaml.safe_load(Path(settings['config']).read_text())
    coco=COCO(cfg['val_dataloader']['dataset']['ann_file'])
    level=torch.load(SOURCE/'records.pt',map_location='cpu',weights_only=False)['level']
    prior=json.loads(Path(__file__).with_name('c_static_split_20261217.json').read_text())['splits']
    data={i:postprocess(p,coco.imgs[i]['width'],coco.imgs[i]['height']) for i,p in level.items()}
    ids=sorted(data)
    assert len(ids)==548
    shuffle=np.random.default_rng(0).permutation(ids).tolist()
    results={}
    for name,index in [('full',ids),('A',sorted(shuffle[:274])),('B',sorted(shuffle[274:]))]:
        with contextlib.redirect_stdout(io.StringIO()):
            test=evaluate(data,index,coco)
        if name=='full':
            expected=json.loads((SOURCE/'report.json').read_text())['cases']['level']['metrics12'][:4]
            error=difference(test['metrics'],[x*100 for x in expected])
            assert max(map(abs,error))<1e-5
        diff={k:difference(test['metrics'],prior[name][k]['metrics']) for k in ('static','original')}
        results[name]=dict(level=test,delta_points=diff,images=len(index))
        print(name,{k:[round(x,6) for x in v] for k,v in diff.items()},flush=True)
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(source=str(SOURCE),splits=results,
        error=error,fields=['AP','AP50','AP75','APs'],reference='c_static_split_20261217.json',
        method='Same split by sorted IDs and numpy default_rng(0), paired descriptive check only.'),
        indent=2)+'\n')


if __name__=='__main__':
    main()
