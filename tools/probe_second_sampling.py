#!/usr/bin/env python3
"""Discard three second-layer head updates after identity and real-gradient checks."""
import argparse
import json
import math
import os
from pathlib import Path
import sys

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.preflight_boundary_score import FrontendCapture, audit_frontend, audit_training_output, require, validate_losses
from tools.probe_boundary_first_sampling import audit_sampling_observation
from tools.probe_query_attention import scaled_localization_gradients
from tools.train_boundary_query import criterion_inputs, guard_raw_losses

PREFIX='second_sampling_head.'


class SecondObserver:
    def __init__(self,detached=False):
        self.detached=detached
        self.clear()

    def clear(self):
        self.events={}
        self.layers={}

    def __call__(self,event,payload):
        if event not in ('sampling_input','second_attention','pre_boxes','layer_boxes'):
            return
        if self.detached:
            payload={k:v.detach().cpu().clone() if isinstance(v,torch.Tensor) else v for k,v in payload.items()}
        if event=='layer_boxes':
            index=int(payload['layer_index'])
            require(index not in self.layers,'Duplicate second-head layer observation')
            self.layers[index]=payload
        else:
            require(event not in self.events,f'Duplicate {event} observation')
            self.events[event]=payload


def frozen_snapshot(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items() if not k.startswith(PREFIX)}


def assert_frozen_state(model,reference):
    state=model.state_dict()
    for key,value in reference.items():
        require(torch.equal(state[key].detach().cpu(),value),f'Frozen state changed: {key}')
    return True


def localization_gradient_report(losses,weight,scaler):
    groups=dict(pre_boxes=('loss_bbox_pre','loss_giou_pre'),
                first_g5=('loss_bbox_aux_0','loss_giou_aux_0'),
                second_g5=('loss_bbox_aux_1','loss_giou_aux_1'),
                final=('loss_bbox','loss_giou'))
    report={}
    for name,keys in groups.items():
        loss=sum(losses[key] for key in keys)
        gradient=None
        method={'method':'loss_does_not_require_grad'}
        if loss.requires_grad:
            gradients,method=scaled_localization_gradients(loss,{'weight':weight},scaler)
            gradient=gradients['weight']
        require(gradient is None or bool(torch.isfinite(gradient).all()),f'Nonfinite {name} localization gradient')
        norm=0. if gradient is None else float(gradient.norm())
        if name in ('pre_boxes','first_g5'):
            require(norm==0.,f'Earlier {name} unexpectedly trains second head')
        else:
            require(math.isfinite(norm) and norm>0.,f'Missing {name} localization gradient to second head')
        report[name]=dict(loss_keys=keys,norm=norm,diagnostic=method)
    return report


@torch.no_grad()
def check_initial_identity(model,samples):
    previous_enabled=model.second_sampling_enabled
    previous_observer=model.second_sampling_observer
    parameters=list(model.parameters())
    flags=[p.requires_grad for p in parameters]
    results=[]
    try:
        model.eval().requires_grad_(False)
        for enabled in (False,True):
            observer=SecondObserver(detached=True)
            model.second_sampling_enabled=enabled
            model.second_sampling_observer=observer
            output=model(samples)
            results.append((observer,{k:output[k].detach().cpu().clone() for k in ('pred_boxes','pred_logits')}))
        off,on=results
        for event,keys in (
            ('sampling_input',('evidence','content','boxes_unact','selected_indices','delta_pixels')),
            ('second_attention',('original_locations','locations','attention_weights','output'))):
            for key in keys:
                require(torch.equal(off[0].events[event][key],on[0].events[event][key]),f'Zero head changed {event}.{key}')
        for index in range(6):
            require(torch.equal(off[0].layers[index]['boxes'],on[0].layers[index]['boxes']),f'Zero head changed layer {index}')
        for key in off[1]:
            require(torch.equal(off[1][key],on[1][key]),f'Zero head changed final {key}')
        require(not bool(on[0].events['sampling_input']['delta_pixels'].count_nonzero()),'Initial second displacement is nonzero')
        return dict(passed=True,all_six_layers_exact=True,final_predictions_exact=True,
                    selection_content_coarse_evidence_exact=True,input_shape=list(samples.shape))
    finally:
        model.second_sampling_enabled=previous_enabled
        model.second_sampling_observer=previous_observer
        for parameter,flag in zip(parameters,flags):parameter.requires_grad_(flag)


def run(config,checkpoint,report):
    from src.misc import dist_utils
    from tools.train_second_sampling import build_model,set_head_training_mode

    require(int(os.environ.get('WORLD_SIZE',1))==1,'Preflight requires one GPU process')
    device=torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    dist_utils.setup_seed(0)
    torch.backends.cudnn.benchmark=False
    cfg,model,provenance=build_model(config,checkpoint)
    cfg.yaml_cfg['train_dataloader'].update(total_batch_size=2,num_workers=0,shuffle=False)
    loader=cfg.train_dataloader
    loader.set_epoch(84)
    iterator=iter(loader)
    samples,targets=next(iterator)
    require(tuple(samples.shape)==(2,3,640,640),'Expected stage2 batch2/640 preflight')
    model.to(device)
    frozen=frozen_snapshot(model)
    report.update(checkpoint_load=provenance,seed=0,steps=[],transient_state_discarded=True,
                  trained_weights_saved=False,training_input_shape=list(samples.shape),
                  amp_initial_scale=256,bn_policy='eval',head_lr=1e-4)
    report['initial_identity']=check_initial_identity(model,samples.to(device))
    set_head_training_mode(model)
    criterion=cfg.criterion.to(device).train()
    guard_raw_losses(criterion)
    weight=model.second_sampling_head.projection.weight
    trainable=[name for name,p in model.named_parameters() if p.requires_grad]
    require(trainable==['second_sampling_head.projection.weight'],'Only second head projection may be trainable')
    optimizer=torch.optim.AdamW([weight],lr=1e-4,weight_decay=1.25e-4,betas=(.9,.999))
    scaler=torch.cuda.amp.GradScaler(init_scale=256,growth_interval=2000)
    capture,observer=FrontendCapture(),SecondObserver()
    handle=model.frontend.register_forward_hook(capture)
    model.second_sampling_observer=observer
    torch.cuda.reset_peak_memory_stats(device)
    try:
        for step in range(3):
            if step:samples,targets=next(iterator)
            samples=samples.to(device)
            targets=[{key:value.to(device) if isinstance(value,torch.Tensor) else value for key,value in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            capture.clear();observer.clear()
            with torch.cuda.amp.autocast():output=model(samples,targets=targets)
            with torch.cuda.amp.autocast(enabled=False):
                losses=criterion(criterion_inputs(output),targets,epoch=84,step=step,global_step=step)
            validate_losses(losses)
            audit=dict(audit_frontend(capture.result),**audit_training_output(output,capture.result))
            inputs,attention=observer.events['sampling_input'],observer.events['second_attention']
            require(inputs['evidence'].shape==(2,300,4,3,32),'Unexpected shared boundary evidence shape')
            require(not inputs['evidence'].requires_grad,'Frozen C evidence must not require gradients')
            sampling=audit_sampling_observation(inputs,attention)
            require(sampling['dn_queries']>0,'Preflight must include original DN slots')
            gradients=localization_gradient_report(losses,weight,scaler)
            before=weight.detach().clone()
            total=sum(losses.values())
            scaler.scale(total).backward();scaler.unscale_(optimizer)
            norm=float(weight.grad.detach().float().norm()) if weight.grad is not None else 0.
            require(math.isfinite(norm) and norm>0.,'Second-head total gradient missing or nonfinite')
            torch.nn.utils.clip_grad_norm_([weight],.1)
            calls=[]
            step_hook=optimizer.register_step_post_hook(lambda *args:calls.append(True))
            try:scaler.step(optimizer);scaler.update()
            finally:step_hook.remove()
            require(len(calls)==1,'AMP skipped a real preflight optimizer update')
            change=float((weight.detach()-before).abs().max())
            require(math.isfinite(change) and change>0.,'Second projection did not update')
            report['steps'].append(dict(step=step,loss=float(total.detach()),optimizer_updated=True,
                localization=gradients,total_gradient_norm=norm,parameter_max_change=change,
                amp_scale=scaler.get_scale(),sampling=sampling,**audit))
            capture.clear();observer.clear()
            del output,losses,total,inputs,attention,before
        report.update(passed=assert_frozen_state(model,frozen),frozen_state_unchanged=True,
                      actual_optimizer_updates=3,peak_allocated_mib=torch.cuda.max_memory_allocated(device)/1024**2)
    finally:
        model.second_sampling_observer=None
        handle.remove()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=dict(passed=False,config=str(args.config.resolve()),checkpoint=str(args.checkpoint.resolve()))
    try:run(args.config,args.checkpoint,report)
    except Exception as error:
        report.update(passed=False,error=f'{type(error).__name__}: {error}')
        raise
    finally:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print(json.dumps(report,allow_nan=False),flush=True)


if __name__=='__main__':main()
