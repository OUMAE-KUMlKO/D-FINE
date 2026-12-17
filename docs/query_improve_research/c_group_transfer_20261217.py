"""Separate C membership changes from retained predictions at original evaluation budget."""
from collections import Counter
import json
from pathlib import Path
import torch
import yaml
from faster_coco_eval import COCO
from c_reference_response_20261217 import CACHE, budget_matrix
from c_retained_context_replay_20261217 import evaluate, delta, final

ROOT=Path('/cluster/home/zzy/D-FINE/output/c_group_backup_20261217/results')


def covered(pred,row,changed):
    top=pred['top300_indices']
    iou=budget_matrix(pred['pred_boxes'],top,10,row['gt_boxes'],row['gt_labels'])
    return iou.amax(0),(iou*(~changed[top//10])[:,None]).amax(0)


def main():
    native=torch.load(CACHE,map_location='cpu',weights_only=False)
    val=native['initialization']
    coco=COCO(yaml.safe_load(Path(val['config']).read_text())['val_dataloader']['dataset']['ann_file'])
    cases=json.loads((ROOT/'report.json').read_text())['cases']
    views=torch.load(ROOT/'records.pt',map_location='cpu',weights_only=False)
    stats,records={},{}
    for im,row in native['images'].items():
        small=row['gt_small']
        base=row['final']['original']
        preds={}
        for mode,view in views.items():
            test=view[im]
            assert torch.equal(test['original'],row['selected_local'])
            changed=test['original']!=test['selected']
            assert not torch.isin(test['selected'][changed],test['original']).any()
            old,retained_old=covered(base,row,changed)
            new,retained_new=covered(test,row,changed)
            for t in (.5,.75):
                st=stats.setdefault(f'{mode}_{t}',Counter())
                gain=(old<t)&(new>=t)&small
                lost=(old>=t)&(new<t)&small
                st['gained']+=int(gain.sum())
                st['gained_only_from_new']+=int((gain&(retained_new<t)).sum())
                st['lost']+=int(lost.sum())
                st['lost_only_old_hit_removed']+=int((lost&(retained_old<t)).sum())
                st['net']+=int(gain.sum()-lost.sum())
            preds[mode]=test
            logits,boxes=[torch.where(changed[:,None],test[k],base[k]) for k in ('pred_logits','pred_boxes')]
            preds[mode+'_members']=final(logits,boxes)
            if mode=='coarse':
                preds[mode+'_retained_scores']=final(test['pred_logits'],boxes)
                preds[mode+'_retained_boxes']=final(logits,test['pred_boxes'])
        records[im]=dict(final=preds)
    print('small',stats,flush=True)
    metrics={k:evaluate(records,coco,k) for k in preds}
    diffs={k:delta(metrics[k],cases[k]['metrics12']) for k in views}
    deltas={k:delta(m,val['expected_metrics']) for k,m in metrics.items()}
    print('endpoints',{k:max(map(abs,v[:4])) for k,v in diffs.items()})
    print('delta',{k:[round(x,6) for x in v[:4]] for k,v in deltas.items()})
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(source=str(ROOT),baseline=str(CACHE),
        stats=stats,metrics=metrics,delta_points=deltas,endpoint_errors=diffs,definition='Members takes new '
        'slot predictions from the real new pass and original outputs for retained slots. Retained scores '
        'or boxes also take that component from the new pass. Recompute Top300 for each composite. '
        'Only endpoints are real forwards. Coverage counts use category budgets but no one-to-one match.'),
        indent=2)+'\n')
    assert all(max(map(abs,v[:4]))<1e-5 for v in diffs.values())


if __name__=='__main__':
    main()
