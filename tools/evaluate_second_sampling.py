#!/usr/bin/env python3
"""Second-layer-only ON/OFF with a fixed 84-epoch baseline and four-stage geometry."""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.evaluate_boundary_first_sampling import (
    DiagnosticLoader,SamplingCapture,compare_sampling,summarize_sampling,_cpu,PIXEL_TOLERANCE,
)
from tools.evaluate_query_content_ablation import METRIC_TOLERANCE,metric_vector
from tools.query_content_geometry import image_geometry_record,normalized_target,summarize_geometry

STAGES=('pre_boxes','first_g5','second_g5','final')


def load_component(model,checkpoint_path,component):
    checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    if component=='ema':
        state=checkpoint.get('ema',{}).get('module')
        expected=checkpoint.get('metrics')
    elif component=='model':
        state=checkpoint.get('model')
        expected=checkpoint.get('raw_metrics')
    else:raise ValueError('Expected component ema or model')
    if not isinstance(state,dict):raise ValueError('Expected complete selected model state')
    model.load_state_dict(state,strict=True)
    metric_vector(expected or {})
    return dict(component='ema.module' if component=='ema' else 'model',
        epoch=checkpoint.get('epoch',checkpoint.get('last_epoch')),expected_metrics=expected,
        strict_load=True,state_tensors=len(state),reproduction_required=True)


def compare_second_sampling(on,off,input_size_hw):
    checks,values=compare_sampling(on,off,input_size_hw)
    checks.update({key+'_equal':torch.equal(on[key],off[key]) for key in ('pre_boxes','first_g5')})
    return checks,values


def stage_geometry_records(targets,input_size_hw,coarse,off,on,indices):
    return [dict(image_id=int(target['image_id'].item()),stages={
        stage:image_geometry_record(int(target['image_id'].item()),target,input_size_hw,
                                    coarse[i],off[stage][i],on[stage][i],indices[i])
        for stage in STAGES}) for i,target in enumerate(targets)]


class SecondSamplingCapture(SamplingCapture):
    def observe(self,event,payload):
        if event=='second_attention':event='first_attention'
        super().observe(event,payload)
        if event=='layer_boxes' and payload['layer_index']==1:
            self.current['second_g5']=_cpu(payload['boxes'])

    def finish(self,_module,_inputs,output):
        index=self.comparison_batches if self.disabled else len(self.reference)
        if self.disabled:self.comparison_batches+=1
        try:
            current=self.current
            current['final']=_cpu(output['pred_boxes'])
            current['image_ids']=[int(t['image_id'].item()) for t in self.loader.targets]
            current['input_size_hw']=self.loader.input_size_hw
            common=current.pop('common')
            if not self.disabled:
                device=common['pred_boxes'].device
                targets=[{key:value.to(device) for key,value in normalized_target(t,self.loader.input_size_hw).items()}
                         for t in self.loader.targets]
                current['indices']=[tuple(_cpu(v) for v in pair) for pair in self.matcher(common,targets)['indices']]
                self.matcher_calls+=1
                current['coarse']=_cpu(common['pred_boxes'])
                self.reference.append(current)
            else:
                reference=self.reference[index]
                if reference['image_ids']!=current['image_ids'] or reference['input_size_hw']!=current['input_size_hw']:
                    raise ValueError('ON/OFF images or sizes differ')
                checks,values=compare_second_sampling(reference,current,self.loader.input_size_hw)
                self.batch_checks.append(checks)
                records=stage_geometry_records(self.loader.targets,self.loader.input_size_hw,
                    reference['coarse'],current,reference,reference['indices'])
                height,width=self.loader.input_size_hw
                small=reference['coarse'][...,2]*width*reference['coarse'][...,3]*height<32**2
                for i,record in enumerate(records):
                    record['sampling']={key:value[i].tolist() for key,value in values.items()}
                    record['predicted_small']=small[i].tolist()
                self.records.extend(records)
        except Exception as error:
            self.errors.append(f'batch {index}: {type(error).__name__}: {error}')
            if not self.disabled:self.reference.append(None)
        finally:self.current={}


def metric_deviations(actual,expected):
    return [abs(a-b) for a,b in zip(metric_vector(actual),metric_vector(expected))]


@torch.no_grad()
def run(args,report):
    from src.core import YAMLConfig
    from src.misc import dist_utils
    from src.solver.det_engine import evaluate

    reference=json.loads(Path(args.reference_ablation).read_text())
    if (reference.get('passed') is not True or reference.get('checkpoint_load',{}).get('epoch')!=83
            or reference['checkpoint_load'].get('component')!='ema.module'):
        raise ValueError('Expected verified sampling84 EMA baseline report')
    expected_off=reference['enabled_metrics']
    metric_vector(expected_off)
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size()!=8:raise ValueError('Expected eight GPU validation processes')
    device=torch.device('cuda',int(os.environ['LOCAL_RANK']))
    cfg=YAMLConfig(args.config)
    cfg.yaml_cfg['HGNetv2']['pretrained']=False
    if cfg.yaml_cfg['DFINECriterion']['weight_dict']['loss_ddf']!=0:raise ValueError('DDF must remain off')
    if cfg.yaml_cfg['val_dataloader']['total_batch_size']!=32:raise ValueError('Expected validation batch32')
    model=cfg.model
    loaded=load_component(model,args.checkpoint,args.component)
    if (getattr(model,'second_sampling_head',None) is None or not model.first_sampling_enabled
            or model.frontend.num_queries!=300 or model.frontend.content_head is not None):
        raise ValueError('Expected first+second sampling, 300 queries and no content head')
    model.float().to(device).eval().requires_grad_(False)
    criterion=cfg.criterion.to(device).eval()
    loader=DiagnosticLoader(dist_utils.warp_loader(cfg.val_dataloader,shuffle=False))
    if len(loader.loader.dataset)!=548:raise ValueError('Expected complete 548-image validation set')
    postprocessor=cfg.postprocessor.to(device)
    capture=SecondSamplingCapture(loader,criterion.matcher)
    handles=[model.frontend.register_forward_hook(capture.frontend),
             model.decoder.query_pos_head.register_forward_hook(capture.qpos),
             model.register_forward_hook(capture.finish)]
    previous_enabled,previous_observer=model.second_sampling_enabled,model.second_sampling_observer
    model.second_sampling_observer=capture.observe
    report.update(checkpoint_load=loaded,world_size=8,precision='FP32',total_batch_size=32,
        metric_tolerance=METRIC_TOLERANCE,pixel_tolerance=PIXEL_TOLERANCE,
        first_sampling_preserved=True,reference_checkpoint=reference['checkpoint'],
        inference_uses_gt=False,max_sampling_delta_pixels=model.second_sampling_head.max_pixels,
        assignment='One coarse-query Hungarian assignment per ON batch, reused across ON/OFF and all four stages',
        stage_definitions=dict(pre_boxes='First decoder pre-box before G5',first_g5='After first G5 layer',
                               second_g5='After second G5 layer',final='Final decoder boxes'),
        coordinate_system='Geometry errors in original-image pixels; sampling displacements in input pixels',
        gt_area_source='Original annotation area; small <1024')
    try:
        model.second_sampling_enabled=True
        enabled,_=evaluate(model,criterion,postprocessor,loader,cfg.evaluator,device,loaded['epoch'],use_wandb=False)
        enabled_ids=list(loader.image_ids)
        deviations=metric_deviations(enabled,loaded['expected_metrics'])
        reproduced=all(dist_utils.all_gather(max(deviations)<=METRIC_TOLERANCE))
        report.update(enabled_metrics=enabled,enabled_metric_deviations=deviations,enabled_matches_checkpoint=reproduced)
        if not reproduced:raise RuntimeError('ON failed to reproduce saved component metrics')
        capture.begin_disabled();model.second_sampling_enabled=False
        disabled,_=evaluate(model,criterion,postprocessor,loader,cfg.evaluator,device,loaded['epoch'],use_wandb=False)
        off_deviations=metric_deviations(disabled,expected_off)
        off_reproduced=all(dist_utils.all_gather(max(off_deviations)<=METRIC_TOLERANCE))
        report.update(disabled_metrics=disabled,disabled_metric_deviations=off_deviations,
                      disabled_matches_source_baseline=off_reproduced)
        if not off_reproduced:raise RuntimeError('OFF no longer reproduces sampling84 baseline')
        local=capture.result();local.update(rank=dist_utils.get_rank(),image_order_equal=enabled_ids==loader.image_ids)
        gathered=dist_utils.all_gather(local)
        unique={};observed=0
        for item in gathered:
            for record in item['records']:
                observed+=1;unique.setdefault(record['image_id'],record)
        ordered=[unique[key] for key in sorted(unique)]
        checks=dict(all_audits_passed=all(x['passed'] and x['image_order_equal'] for x in gathered),
                    full_validation_images=len(unique)==548,
                    expected_gt_count=sum(x['stages']['final']['total_gt'] for x in ordered)==38759)
        delta=[100*(a-b) for a,b in zip(metric_vector(enabled),metric_vector(disabled))]
        report.update(checks=checks,enabled_minus_disabled=dict(zip(('AP','AP50','AP75','APs'),delta[:4]),all_12=delta),
            delta_units='percentage points',unique_images=len(unique),evaluated_samples=observed,
            padding_samples_removed=observed-len(unique),
            rank_audits=[{key:value for key,value in x.items() if key!='records'} for x in gathered])
        if not all(checks.values()):raise RuntimeError('Second-layer sampling or fixed-pair audit failed')
        if dist_utils.is_main_process():
            report['geometry']={stage:summarize_geometry([r['stages'][stage] for r in ordered]) for stage in STAGES}
            report['sampling']=summarize_sampling(ordered)
            report['sampling']['attention_definition']='Second cross-attention output before residual/normalization; relative L2 vs second-head OFF'
            report['sampling']['displacement_definition']='Second-layer stride8 actual ON minus OFF locations times input [width,height]'
            pairs=Path(args.output).with_suffix('.pairs.json.gz');pairs.parent.mkdir(parents=True,exist_ok=True)
            with gzip.open(pairs,'wt',encoding='utf-8') as stream:json.dump(ordered,stream,allow_nan=False,separators=(',',':'))
            report['fixed_pair_records']=str(pairs.resolve())
        report['passed']=True
    finally:
        for handle in handles:handle.remove()
        model.second_sampling_enabled=previous_enabled
        model.second_sampling_observer=previous_observer


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--component',choices=('ema','model'),default='ema')
    parser.add_argument('--reference-ablation',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    report=dict(passed=False,checkpoint=str(Path(args.checkpoint).resolve()),config=str(Path(args.config).resolve()),
        component=args.component,reference_ablation=str(Path(args.reference_ablation).resolve()),seed=0,
        interpretation='Only second decoder stride8 sampling offsets ON/OFF; original first sampling and all C/G5 weights retained')
    failed=False
    try:run(args,report)
    except Exception as error:
        failed=True;report.update(passed=False,error=f'{type(error).__name__}: {error}');raise
    finally:
        if int(os.environ.get('RANK',0))==0:
            p=Path(args.output);p.parent.mkdir(parents=True,exist_ok=True)
            p.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
            print(json.dumps(dict(passed=report['passed'],output=str(p),error=report.get('error'))),flush=True)
        if failed and torch.distributed.is_initialized():torch.distributed.destroy_process_group()


if __name__=='__main__':main()
