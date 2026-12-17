"""Does 24963 move sampling edges toward the assigned small GT, including outside Top300?"""
from pathlib import Path
import json
import torch

ROOT = Path('/cluster/home/zzy/D-FINE/output')


def edges(x):
    a, b = x[..., :2], x[..., 2:] / 2
    return torch.cat([a-b, a+b], -1)


def main():
    src = ROOT/'c_native_class_ranking_20261217/results/records.pt'
    geom = ROOT/'c_coarse_geometry_transfer_retry_20261217/results/records.pt'
    base, shifted = [torch.load(p, map_location='cpu', weights_only=False)['images'] for p in (src, geom)]
    assert len(base) == 548 and base.keys() == shifted.keys()
    rows = {'selected': [], 'unselected': [], 'rank301_400': []}
    for i, record in base.items():
        other = shifted[i]
        orig, moved = other['coarse_boxes_original'], other['coarse_boxes_geometry']
        assert torch.equal(orig, record['pool']['boxes']) and torch.equal(record['pool']['ids'],other['pool_ids'])
        assert torch.equal(other['gt_boxes'], record['gt_boxes']) and torch.equal(other['gt_labels'],record['gt_labels'])
        rank = record['pool']['logits'].amax(-1).argsort(descending=True,stable=True).argsort()+1
        assert torch.equal(rank[other['selected_local']], torch.arange(1,301))
        q, gt = record['matched_pool_local'], record['matched_gt']
        mask = other['gt_small'][gt]
        q, gt = q[mask], gt[mask]
        target = edges(other['gt_boxes'][gt])
        # Pair adjacent areas within each image. Same multiset of movements but no self donors.
        order = orig[:,2:].prod(-1).argsort(stable=True)
        donor = order[order.argsort() ^ 1]
        shuffled = orig + (moved-orig)[donor]
        errors = []
        for boxes in (orig, moved, shuffled):
            a = edges(boxes[q])
            b = target
            mae = (a-b).abs().mean(-1)*640
            inter = (torch.minimum(a[:,2:],b[:,2:])-torch.maximum(a[:,:2],b[:,:2])).clamp_min(0).prod(-1)
            iou = inter/(boxes[q,2:].prod(-1)+other['gt_boxes'][gt,2:].prod(-1)-inter)
            errors.append(torch.stack([mae,iou],-1))
        metrics = torch.stack(errors,1)
        for k, keep in [('selected',rank[q]<=300),('unselected',rank[q]>300),
                        ('rank301_400',(rank[q]>300)&(rank[q]<=400))]:
            rows[k].append(metrics[keep])
    data = {}
    for k, batches in rows.items():
        v = torch.cat(batches).double()
        data[k] = dict(n=len(v), edge_mae_px=v[:,:,0].mean(0).tolist(), mean_iou=v[:,:,1].mean(0).tolist(),
                       iou50=(v[:,:,1]>=.5).sum(0).tolist(), iou75=(v[:,:,1]>=.75).sum(0).tolist())
    report = dict(sources=[str(src),str(geom)], images=len(base), group='pool Hungarian matches to small GT',
        order=['original','aligned','adjacent_area_swapped'], results=data,
        interpretation='Teacher geometry and boundary position only. No prediction change or AP inference.')
    Path(__file__).with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(data)


if __name__ == '__main__':
    main()
