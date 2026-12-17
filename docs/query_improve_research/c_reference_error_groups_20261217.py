"""Use fixed original query matches to contrast edge MAE with object-level IoU transfer."""
from pathlib import Path
import json
import torch
from c_reference_path_replay_20261217 import ROOT, CACHE
from c_reference_response_20261217 import edges, budget_matrix
from tools.c_qualified_missed_ranking import _iou


def main():
    paths=torch.load(ROOT/'records.pt',map_location='cpu',weights_only=False)
    source=torch.load(CACHE,map_location='cpu',weights_only=False)['images']
    allrows=[]
    for image_id,row in source.items():
        pred=row['final']['original']
        top=pred['top300_indices']
        gt=row['gt_boxes']
        best,where=budget_matrix(pred['pred_boxes'],top,10,gt,row['gt_labels']).max(0)
        valid=row['gt_small']&(best>=.5)
        q=(top//10)[where[valid]]
        truth=gt[valid]
        threshold=torch.arange(10)*.05+.5
        base=pred['pred_boxes'][q]
        vals=[best[valid],truth[:,2:].prod(1).sqrt()*640,row['gt_labels'][valid].float()]
        for box in (paths['attention'][image_id]['pred_boxes'][q],paths['coordinate'][image_id]['pred_boxes'][q],
                    row['final']['geometry']['pred_boxes'][q]):
            iou=_iou(box,truth).diag()
            delta=(edges(box)-edges(truth)).abs()-(edges(base)-edges(truth)).abs()
            hits=((iou[:,None]>=threshold).int()-(best[valid,None]>=threshold).int()).sum(1)
            vals.extend([iou-best[valid],delta.mean(1),hits.float()])
        allrows.append(torch.stack(vals,1))
    x=torch.cat(allrows)
    assert len(x)==19241
    result={}
    groups={'all':x[:,0]>=.5,'imprecise':x[:,0]<.75,'precise':x[:,0]>=.75,
            'under8':x[:,1]<8,'8to16':(x[:,1]>=8)&(x[:,1]<16),'over16':x[:,1]>=16}
    for group,mask in groups.items():
        r=x[mask]
        result[group]=dict(n=int(mask.sum()))
        for j,name in enumerate(('attention','coordinate','joint')):
            gain,mae,hits=r[:,3+3*j:6+3*j].T
            result[group][name]=dict(mean_iou_delta=float(gain.mean()),mae_delta=float(mae.mean()),
                                      more=int((gain>0).sum()),less=int((gain<0).sum()),threshold_net=int(hits.sum()))
        print(group,len(r),[(round(v['mean_iou_delta'],5),round(v['mae_delta'],5),v['threshold_net'])
                             for v in list(result[group].values())[1:]])
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(groups=result,
        definition='Per GT, fixed original budgeted best slot. Size uses sqrt(area) in 640 input. '
                   'Net counts thresholds .50 through .95 equally per object, no rematching; not COCO AP.'),indent=2)+'\n')


if __name__=='__main__':
    main()
