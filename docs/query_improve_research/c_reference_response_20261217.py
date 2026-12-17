"""Empirical effect of 24963 initial-reference displacements on the same final query."""
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.c_precision_challenge import BASE, budget_matrix

CACHE=BASE/'c_coarse_geometry_transfer_retry_20261217/results/records.pt'


def edges(boxes):
    half=boxes[:,2:]/2
    return torch.cat([boxes[:,:2]-half,boxes[:,:2]+half],1)*640


def describe(parts):
    x,y,coarse,final=torch.cat(parts,0).double().unbind(1)
    def dot(a,b):
        return float((a*b).mean())
    def cosine(a,b):
        return dot(a,b)/(dot(a,a)*dot(b,b))**.5
    return dict(n=len(x),initial_rms_px=dot(x,x)**.5,final_rms_px=dot(y,y)**.5,
                movement_cos=cosine(x,y), projected_response=dot(x,y)/dot(x,x),
                start_end_error_cos=cosine(coarse,final),
                correction_coarse_error_cos=cosine(x,coarse),correction_terminal_error_cos=cosine(x,final),
                actual_terminal_motion_error_cos=cosine(y,final),
                initial_mae_before=float(coarse.abs().mean()),initial_mae_after=float((coarse-x).abs().mean()),
                terminal_mae_before=float(final.abs().mean()),terminal_mae_after=float((final-y).abs().mean()))


def main():
    images=torch.load(CACHE,map_location='cpu',weights_only=False)['images']
    groups={k:[] for k in ('detected_small','imprecise_small','precise_small','detected_other')}
    for row in images.values():
        native,geo=[row['final'][k] for k in ('original','geometry')]
        top=native['top300_indices']
        best,where=budget_matrix(native['pred_boxes'],top,10,row['gt_boxes'],row['gt_labels']).max(0)
        q=(top//10)[where]
        pos=row['selected_local'][q]
        original,shifted=[edges(row['coarse_boxes_'+k][pos]) for k in ('original','geometry')]
        before,after=[edges(x['pred_boxes'][q]) for x in (native,geo)]
        gt=edges(row['gt_boxes'])
        values=torch.stack((shifted-original,after-before,gt-original,gt-before),1)
        hit,small=best>=.5,row['gt_small']
        for key,mask in [('detected_small',hit&small),('imprecise_small',hit&small&(best<.75)),
                         ('precise_small',small&(best>=.75)),('detected_other',hit&~small)]:
            groups[key].append(values[mask])
    result={k:describe(v) for k,v in groups.items()}
    print(result['detected_small'],result['imprecise_small'])
    Path(__file__).with_suffix('.json').write_text(json.dumps(dict(source=str(CACHE),images=len(images),
        protocol='Fixed original highest-IoU class-budgeted slot per covered GT; slots can repeat. '
                 'Normalized boxes expressed as 640-pixel edges. Cosines pool all edge components. '
                 'Joint reference intervention, descriptive only.',groups=result),indent=2)+'\n')


if __name__=='__main__':
    main()
