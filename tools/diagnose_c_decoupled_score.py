#!/usr/bin/env python3
"""Check C-only gradient isolation and native encoder gradient changes, without updates."""
import argparse
import json
import os
from pathlib import Path
import random
import sys

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.core import YAMLConfig
from src.misc import dist_utils
from tools.c_decoupled_score import CDecoupledScoreContext
from tools.diagnose_c_shared_training import prepare_sample, gradient_relation
from tools.evaluate_c_reranking_strength import write_json
from tools.query_boundary_content_live import install_boundary_content
from tools.train_c_native_anchor_pair import training_mode
from tools.train_query_full80 import criterion_fp32_inputs
from tools.train_g5_cache_adaptation_pair import (
    capture_torch_rng, restore_torch_rng, snapshot_frozen_state, check_frozen_state,
)
from tools.train_g5_wide_evidence_full120 import freeze_unused_encoders, wide_training_context, validate_cache_counts

SCORE_PREFIXES=('frontend.boundary_encoder.','frontend.fusion.','frontend.delta_projection.')
NATIVE_PREFIXES=('decoder.enc_output.','decoder.enc_score_head.')


def flatten(values,params):
    return torch.cat([torch.zeros_like(p).flatten() if value is None else value.detach().flatten()
                      for value,p in zip(values,params)]).double()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('config','checkpoint','reference','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--evidence-grad',choices=('stopped','live'),default='stopped')
    parser.add_argument('--projection-roundoff-only',action='store_true')
    args=parser.parse_args()
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size()!=8:raise ValueError('Expected one full eight-GPU node')
    rank=dist_utils.get_rank();device=torch.device('cuda',int(os.environ['LOCAL_RANK']))
    if rank==0:args.output.mkdir(parents=True,exist_ok=False)
    torch.distributed.barrier()
    cfg=YAMLConfig(str(args.config));cfg.yaml_cfg['HGNetv2']['pretrained']=False
    model=cfg.model;install_boundary_content(model)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    if checkpoint['epoch']!=85 or len(checkpoint['ema']['module'])!=1284:
        raise ValueError('Expected the same epoch86 full-model EMA')
    model.load_state_dict(checkpoint['ema']['module'],strict=True);del checkpoint
    if freeze_unused_encoders(model)!=249920:raise RuntimeError('Unexpected inactive G5 encoders')
    frozen=snapshot_frozen_state(model)
    model.float().to(device);training_mode(model)
    criterion=cfg.criterion.to(device).train()
    criterion.register_forward_pre_hook(criterion_fp32_inputs,with_kwargs=True)
    active=[(name,p) for name,p in model.named_parameters() if p.requires_grad]
    score=tuple(p for name,p in active if name.startswith(SCORE_PREFIXES))
    native=tuple(p for name,p in active if name.startswith(NATIVE_PREFIXES))
    projection=tuple(model.frontend.projection.parameters())
    allowed=SCORE_PREFIXES+(('frontend.projection.','backbone.','encoder.') if args.evidence_grad=='live' else ())
    if sum(p.numel() for p in score)!=20832:raise RuntimeError('C scoring parameter set changed')
    for key in ('img_folder','ann_file'):
        cfg.yaml_cfg['val_dataloader']['dataset'][key]=cfg.yaml_cfg['train_dataloader']['dataset'][key]
    dataset=cfg.val_dataloader.dataset
    chosen=random.Random(0).sample(range(len(dataset)),32)
    if args.projection_roundoff_only:chosen=chosen[:8]
    rows=[]
    for index in chosen[rank::8]:
        images,target,small=prepare_sample(dataset,index,device)
        rng=capture_torch_rng();original=None
        if not rows:
            with torch.no_grad(),wide_training_context(model,checkpoint_encoding=False):
                output=model(images,targets=[target])
                losses=criterion(output,[target],epoch=85,step=0,global_step=85*404,epoch_step=404)
                original=dict(pred_logits=output['pred_logits'].cpu(),pred_boxes=output['pred_boxes'].cpu(),
                    losses={key:value.detach().cpu() for key,value in losses.items()})
            del output,losses;restore_torch_rng(rng)
        with CDecoupledScoreContext(model,criterion,weight=1.,detach_evidence=args.evidence_grad=='stopped') as context:
            with wide_training_context(model,checkpoint_encoding=False) as execution:
                output=model(images,targets=[target])
                losses=criterion(output,[target],epoch=85,step=0,global_step=85*404,epoch_step=404)
                if original is not None:
                    if not all(torch.equal(output[key].detach().cpu(),original[key]) for key in ('pred_logits','pred_boxes')):
                        raise RuntimeError('Gradient routing changed the original forward')
                    if losses.keys()!=original['losses'].keys() or any(not torch.equal(value.detach().cpu(),original['losses'][key])
                            for key,value in losses.items() if key!='loss_vfl_enc_0'):
                        raise RuntimeError('Gradient routing changed another original loss')
                isolated=torch.autograd.grad(context.last_isolated,tuple(p for _,p in active),allow_unused=True,retain_graph=True)
                leaking=[name for (name,_),g in zip(active,isolated) if g is not None and not name.startswith(allowed)]
                if leaking:raise RuntimeError(f'C supervision escaped the scoring MLP: {leaking}')
                c_new=flatten([g for (name,_),g in zip(active,isolated) if name.startswith(SCORE_PREFIXES)],score)
                c_old=flatten(torch.autograd.grad(context.last_original_corrected,score,allow_unused=True,retain_graph=True),score)
                if not torch.allclose(c_new,c_old,rtol=1e-5,atol=1e-7):
                    raise RuntimeError('The C scoring gradient changed under FP32 isolation')
                projection_error=None;projection_roundoff=None
                if args.evidence_grad=='live':
                    p_new=flatten([g for (name,_),g in zip(active,isolated) if name.startswith('frontend.projection.')],projection)
                    p_old=flatten(torch.autograd.grad(context.last_original_corrected,projection,allow_unused=True,retain_graph=True),projection)
                    p_repeat=flatten(torch.autograd.grad(context.last_original_corrected,projection,allow_unused=True,retain_graph=True),projection)
                    projection_roundoff=dict(new_norm=float(p_new.norm()),old_norm=float(p_old.norm()),
                        new_vs_old_max_abs=float((p_new-p_old).abs().max()),
                        repeat_max_abs=float((p_repeat-p_old).abs().max()),
                        relative_l2=float((p_new-p_old).norm()/p_old.norm().clamp(min=1e-30)),
                        repeat_relative_l2=float((p_repeat-p_old).norm()/p_old.norm().clamp(min=1e-30)),
                        cosine=gradient_relation(p_new,p_old)['cosine'])
                    tolerance=min(1e-4,max(1e-5,5*projection_roundoff['repeat_relative_l2']))
                    projection_roundoff.update(relative_l2_tolerance=tolerance,
                        preserved=(projection_roundoff['relative_l2']<=tolerance and
                                   projection_roundoff['cosine']>=1-1e-8))
                    projection_error=float((p_new-p_old).abs().max())
                n_old=flatten(torch.autograd.grad(context.last_original_corrected,native,allow_unused=True,retain_graph=True),native)
                n_new=flatten(torch.autograd.grad(context.last_native,native,allow_unused=True,retain_graph=True),native)
                if not all(bool(torch.isfinite(g).all()) and float(g.norm())>0 for g in (c_new,n_old,n_new)):
                    raise RuntimeError('Missing or nonfinite required gradient')
                rows.append(dict(image_id=int(target['image_id']),gt_count=len(small),small_gt_count=int(small.sum()),
                    score_gradient_max_abs=float((c_new-c_old).abs().max()),direct_c_gradient_isolated=True,
                    native_gradient_relation=gradient_relation(n_old,n_new),
                    native_relative_change=float((n_new-n_old).norm()/n_old.norm()),
                    native_norm_ratio=float(n_new.norm()/n_old.norm()),losses=dict(context.last_stats),
                    boundary_projection_gradient_max_abs=projection_error,
                    boundary_projection_roundoff=projection_roundoff,
                    original_forward_and_other_losses_exact=original is not None,
                    execution=validate_cache_counts(execution.report())))
        del output,losses,isolated,c_new,c_old,n_old,n_new,images,target
    check_frozen_state(model,frozen)
    if any(p.grad is not None for p in model.parameters()):raise RuntimeError('Probe must not accumulate gradients')
    shards=dist_utils.all_gather(rows)
    if rank==0:
        rows=[row for shard in shards for row in shard]
        count=len(chosen)
        if len(rows)!=count or len({r['image_id'] for r in rows})!=count:raise RuntimeError('Unexpected distinct image count')
        summary=dict(images=count,gt_count=sum(r['gt_count'] for r in rows),small_gt_count=sum(r['small_gt_count'] for r in rows),
            mean_native_gradient_cosine=sum(r['native_gradient_relation']['cosine'] for r in rows)/count,
            mean_native_relative_change=sum(r['native_relative_change'] for r in rows)/count,
            mean_native_norm_ratio=sum(r['native_norm_ratio'] for r in rows)/count,
            max_score_gradient_difference=max(r['score_gradient_max_abs'] for r in rows))
        changed=summary['mean_native_gradient_cosine']<.98 or summary['mean_native_relative_change']>.1
        projection_preserved=(args.evidence_grad=='stopped' or all(
            r['boundary_projection_roundoff']['preserved'] for r in rows))
        if args.evidence_grad=='live':
            summary.update(max_projection_relative_l2=max(r['boundary_projection_roundoff']['relative_l2'] for r in rows),
                max_repeated_projection_relative_l2=max(r['boundary_projection_roundoff']['repeat_relative_l2'] for r in rows),
                projection_checks_failed=sum(not r['boundary_projection_roundoff']['preserved'] for r in rows))
        report=dict(passed=True,proceed_to_short_pair=changed and projection_preserved and not args.projection_roundoff_only,
            projection_roundoff_only=args.projection_roundoff_only,summary=summary,per_image=rows,updates=0,
            initialization=dict(checkpoint=str(args.checkpoint.resolve()),component='ema.module',epoch=85),
            isolated_parameters=20832 if args.evidence_grad=='stopped' else None,
            score_mlp_parameters=20832,all_c_gradients_isolated=True,all_c_parameter_gradients_preserved=True,
            evidence_gradient_route=args.evidence_grad,allowed_isolated_parameter_prefixes=list(allowed),
            boundary_projection_gradient_preserved=args.evidence_grad=='live' and projection_preserved and not args.projection_roundoff_only,
            model_mode='train with original DN/aux; frozen BN; no optimizer')
        write_json(args.output/'report.json',report)
        print(json.dumps(dict(proceed_to_short_pair=changed,summary=summary)),flush=True)
    dist_utils.cleanup()


if __name__=='__main__':main()
