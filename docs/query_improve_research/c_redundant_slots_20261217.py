"""Same-count C set pre-screen. All matches, GT and final outputs are diagnostics only."""
from pathlib import Path
from collections import Counter
import json
import torch
from c_reference_response_20261217 import CACHE, budget_matrix
from tools.c_precision_challenge import NATIVE
from tools.evaluate_c_redundant_slots import plans, allocate, _iou


def main(competition=False):
    select=allocate if competition else plans
    a,b=[torch.load(path,map_location='cpu',weights_only=False)['images'] for path in (NATIVE,CACHE)]
    assert a.keys()==b.keys() and len(a)==548
    stats={}
    for im,row in a.items():
        p=row['pool']
        ref=b[im]
        old=ref['selected_local']
        assert torch.equal(old,row['modes']['original']['selected_local'])
        assert torch.equal(p['boxes'],ref['coarse_boxes_original'])
        cases=select(p['boxes'],ref['coarse_boxes_geometry'],p['base_logits'],p['logits'],old)
        final=ref['final']['original']
        gt,labels,small=ref['gt_boxes'],ref['gt_labels'],ref['gt_small']
        top=final['top300_indices']
        budget=budget_matrix(final['pred_boxes'],top,10,gt,labels)
        iou=_iou(p['boxes'],gt)
        c_iou=iou*(p['logits'].argmax(1)[:,None]==labels)
        first,first_c=[t[old].amax(0) for t in (iou,c_iou)]
        source,dest=row['matched_pool_local'],row['matched_gt']
        assert len({int((order!=old).sum()) for name,order in cases.items() if name!="coarse"})==1
        for mode,order in cases.items():
            st=stats.setdefault(mode,Counter())
            changed=order!=old
            st['changes']+=int(changed.sum())
            st['images']+=int(changed.any())
            remaining=budget*(~changed[top//10])[:,None]
            st['displaced_matched_small']+=int((torch.isin(source,old[changed])&small[dest]).sum())
            st['added_matched_small']+=int((torch.isin(source,order[changed])&small[dest]).sum())
            second,second_c=[t[order].amax(0) for t in (iou,c_iou)]
            for tau in (.5,.75):
                loss=(budget.amax(0)>=tau)&(remaining.amax(0)<tau)
                st[f'final_alone_{tau}']+=int(loss.sum())
                st[f'final_alone_small_{tau}']+=int((small&loss).sum())
                for suffix,base,new in [('box',first,second),('class',first_c,second_c)]:
                    st[f'{suffix}_small_gained_{tau}']+=int((small&(base<tau)&(new>=tau)).sum())
                    st[f'{suffix}_small_lost_{tau}']+=int((small&(base>=tau)&(new<tau)).sum())
    print(json.dumps(stats,indent=2))
    out=Path(__file__).with_suffix('.json')
    if competition:
        out=out.with_name('c_coverage_competition_20261217.json')
    out.write_text(json.dumps(dict(records=[str(NATIVE),str(CACHE)],
        images=len(a),cases=stats,definition='Final alone removes the old slots at fixed native budgets. '
        'Newly selected slots have not run through the decoder. Not AP.'),indent=2)+'\n')


if __name__=='__main__':
    import sys
    main("--competition" in sys.argv)
