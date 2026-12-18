"""Optional 25135 image-level calibration on the original FP32 Top300 outputs."""
from contextlib import contextmanager
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from tools.c_static_selection import _take


def describe(p):
    z,c=p['base_logits'].max(-1)
    ids=z.argsort(1,descending=True)
    base=z.gather(1,ids)
    corr=(p['logits'].gather(2,c[...,None]).squeeze(2)-z).gather(1,ids)
    def bands(x):
        return [x[:,:30].mean(1),x[:,30:300].mean(1),x[:,300:].mean(1)]
    size=(_take(p['boxes'],ids[:,:300])[:,:,2:]*640).clamp_min(.01).log().mean((1,2))
    p3=(p['ids'].gather(1,ids[:,:300])<6400).float().mean(1)
    e=p['selected_boundary_evidence']
    contrast=(1-F.cosine_similarity(e[:,:,:,0],e[:,:,:,-1],dim=-1)).mean((1,2))
    changed=(c!=p['logits'].argmax(-1)).float().mean(1)
    return torch.stack(bands(base)+[size,p3]+bands(corr)+[contrast,changed],1)

def recalibrate(results,shift):
    if len(results)!=len(shift):
        raise RuntimeError('Mismatched batch')
    adjusted=[]
    for r,d in zip(results,shift):
        s=r['scores'].double()
        probability=(s/(s+(1-s)*(-d.double()).exp())).float()
        if not torch.isfinite(probability).all() or (probability[1:]>probability[:-1]).any():
            raise RuntimeError('Invalid within-image order')
        adjusted.append(dict(r,scores=probability))
    return adjusted


@contextmanager
def scene_confidence(model, postprocessor, mode='native'):
    """Use inside W1 admission on an eval model. Call postprocessor once per forward."""
    path = Path(__file__).resolve().parents[1] / 'configs/query_research/c_scene_confidence_25135.json'
    rule = json.loads(path.read_text())[mode]
    offset = None

    def capture(module, args, output):
        nonlocal offset
        x = describe(output['pool'])
        w = x.new_tensor(rule['weight'])
        offset = (x[:, :len(w)] - x.new_tensor(rule['mu'])) @ w

    def apply(module, args, results):
        nonlocal offset
        if offset is None:
            raise RuntimeError('Expected one C forward before postprocessing')
        calibrated = recalibrate(results, offset)
        offset = None
        return calibrated

    with model.frontend.register_forward_hook(capture), postprocessor.register_forward_hook(apply):
        yield
