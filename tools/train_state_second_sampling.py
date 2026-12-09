#!/usr/bin/env python3
"""One-epoch current-state-conditioned second sampler on frozen AP30.303356 raw."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.core import YAMLConfig
from src.misc import dist_utils
from tools.evaluate_boundary_first_sampling import DiagnosticLoader, summarize_sampling
from tools.evaluate_second_sampling import SecondSamplingCapture, STAGES
from tools.evaluate_query_content_ablation import metric_vector
from tools.probe_query_attention import scaled_localization_gradients
from tools.query_content_geometry import summarize_geometry
from tools.run_first_g5_replacement import to_device
from tools.train_boundary_query import criterion_inputs, guard_raw_losses, require_finite, write_json
from tools.train_sampling_g5_gate import TrainableEMA
from tools.train_second_sampling import (assert_base_unchanged, snapshot_base,
    evaluate_model, reference_deviations, set_head_training_mode, step_optimizer)

PREFIX = 'second_sampling_head.'
EXPECTED_KEYS = {PREFIX+'input_projection.weight', PREFIX+'input_projection.bias', PREFIX+'projection.weight'}


def build_model(config, checkpoint_path):
    cfg = YAMLConfig(str(config))
    data = cfg.yaml_cfg
    data['HGNetv2']['pretrained'] = False
    options = data['DFINEBoundaryScore']
    if (not options.get('second_sampling_stateful') or not options.get('second_sampling')
            or not options.get('first_sampling') or data['DFINECriterion']['weight_dict']['loss_ddf'] != 0
            or data['DFINETransformer'].get('pre_reference_grad', False)
            or data['train_dataloader']['total_batch_size'] != 16
            or data['val_dataloader']['total_batch_size'] != 32 or cfg.epochs != 1):
        raise ValueError('Expected one-epoch state-conditioned second sampler and original detach/batches')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = cfg.model
    source = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if (source.get('checkpoint_role') != 'final_box_sampling_frozen_base_long_training'
            or source.get('epoch') != 5 or source.get('completed_epochs') != 6
            or source.get('source_epoch') != 83 or source.get('objective') != 'final_boxes'
            or abs(metric_vector(source['raw_metrics'])[0]-.30303355622558886) > 1e-10):
        raise ValueError('Expected 23181 epoch6 best_raw model; not source84/EMA/replacement')
    existing, expected = source['model'], model.state_dict()
    if set(expected)-set(existing) != EXPECTED_KEYS or set(existing)-set(expected):
        raise ValueError('Only the three new state-head tensors may be absent')
    for key, value in existing.items():
        if value.shape != expected[key].shape or value.dtype != expected[key].dtype:
            raise ValueError(f'Original source tensor changed: {key}')
    loaded = model.load_state_dict(existing, strict=False)
    if set(loaded.missing_keys) != EXPECTED_KEYS or loaded.unexpected_keys:
        raise ValueError('Unexpected source loading result')
    selected = {}
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in EXPECTED_KEYS)
        if parameter.requires_grad:
            selected[name] = parameter
    if (sum(p.numel() for p in selected.values()) != 44608
            or model.second_sampling_head.projection.weight.count_nonzero()
            or not model.refiner.first_layer_enabled or not model.first_sampling_enabled
            or not model.second_sampling_enabled or not model.second_sampling_stateful
            or model.frontend.content_head is not None or model.first_weight_enabled
            or model.decoder.num_queries != 300 or model.decoder.num_layers != 6):
        raise ValueError('Expected zero-start state head, original first sampling and all G5 layers')
    return cfg, model, dict(source_checkpoint=str(Path(checkpoint_path).resolve()),
        checkpoint_component='model', expected_metrics=source['raw_metrics'],
        source_completed_epochs=90, original_tensors=len(existing),
        new_keys=sorted(EXPECTED_KEYS), trainable_parameters=44608, old_tensors_strict=True)


def objective(model, criterion, samples, targets, step):
    with torch.cuda.amp.autocast():
        output = model(samples, targets=targets)
    with torch.cuda.amp.autocast(enabled=False):
        losses = criterion(criterion_inputs(output), targets, epoch=90,
                           step=step, global_step=step, epoch_step=404)
        require_finite(losses, 'criterion_losses')
    return output, losses, sum(losses.values())


def make_optimizer(selected):
    return torch.optim.AdamW(list(selected.values()), lr=1e-4,
                            weight_decay=1.25e-4, betas=(.9, .999))


def preflight(model, criterion, loader, selected, frozen, device):
    initial = {key: p.detach().clone() for key,p in selected.items()}
    optimizer = make_optimizer(selected)
    scaler = torch.cuda.amp.GradScaler(init_scale=256., growth_interval=10000)
    set_head_training_mode(model)
    criterion.train()
    loader.set_epoch(90); loader.sampler.set_epoch(90)
    iterator, records = iter(loader), []
    for step in range(2):
        samples, targets = to_device(*next(iterator), device)
        optimizer.zero_grad(set_to_none=True)
        output, losses, loss = objective(model, criterion, samples, targets, step)
        grads, method = scaled_localization_gradients(losses['loss_bbox']+losses['loss_giou'], selected, scaler)
        norms = {}
        for key, gradient in grads.items():
            if gradient is None or not torch.isfinite(gradient).all():
                raise RuntimeError(f'Invalid localization gradient: {key}')
            norms[key] = float(gradient.norm())
        if norms[PREFIX+'projection.weight'] <= 0 or (step and norms[PREFIX+'input_projection.weight'] <= 0):
            raise RuntimeError('Missing actual final-localization gradient to the state head')
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        norm = float(torch.nn.utils.clip_grad_norm_(list(selected.values()), .1))
        if not math.isfinite(norm):
            raise RuntimeError('Nonfinite probe backward gradient')
        calls=[]
        handle=optimizer.register_step_post_hook(lambda *unused:calls.append(True))
        try:
            scaler.step(optimizer);scaler.update()
        finally:
            handle.remove()
        if len(calls)!=1:
            raise RuntimeError('Probe optimizer skipped')
        records.append(dict(step=step+1, localization_gradient_norms=norms,
                            measurement=method, backward_norm=norm, actual_update=True))
        del output, losses, loss, grads, samples, targets
    del iterator
    changes={key:float((p.detach()-initial[key]).abs().max()) for key,p in selected.items()}
    if any(value<=0 or not math.isfinite(value) for value in changes.values()):
        raise RuntimeError('A new head tensor failed to update')
    assert_base_unchanged(model, frozen)
    with torch.no_grad():
        for key,p in selected.items():p.copy_(initial[key])
    model.zero_grad(set_to_none=True)
    return dict(passed=True, steps=records, changes=changes, discarded_updates=True, frozen_unchanged=True)


def ablation(model, criterion, postprocessor, loader, evaluator, device, expected, output):
    """Normal AP passes also collect fixed C-query/GT geometry at four stages."""
    diagnostic_loader=DiagnosticLoader(loader)
    capture=SecondSamplingCapture(diagnostic_loader,criterion.matcher)
    handles=[model.frontend.register_forward_hook(capture.frontend),
             model.decoder.query_pos_head.register_forward_hook(capture.qpos),
             model.register_forward_hook(capture.finish)]
    model.second_sampling_observer=capture.observe
    try:
        on=evaluate_model(model,criterion,postprocessor,diagnostic_loader,evaluator,device,90,enabled=True)
        on_ids=list(diagnostic_loader.image_ids)
        capture.begin_disabled()
        off=evaluate_model(model,criterion,postprocessor,diagnostic_loader,evaluator,device,90,enabled=False)
        reference_deviations(off,expected)
        local=capture.result()
        local['image_order_equal']=on_ids==diagnostic_loader.image_ids
        gathered=dist_utils.all_gather(local)
        if not all(item['passed'] and item['image_order_equal'] for item in gathered):
            raise RuntimeError('ON/OFF geometry audit failed: '+str([x['errors'] for x in gathered]))
        unique={}
        for item in gathered:
            for row in item['records']:unique.setdefault(row['image_id'],row)
        rows=[unique[key] for key in sorted(unique)]
        if len(rows)!=548:raise RuntimeError('Incomplete validation geometry')
        delta=[100*(a-b) for a,b in zip(metric_vector(on),metric_vector(off))]
        report=dict(passed=True,enabled_metrics=on,disabled_metrics=off,
            disabled_matches_source=True,delta_pp=delta,unique_images=548,
            original_first_sampling_and_all_six_g5_preserved=True,
            geometry={stage:summarize_geometry([row['stages'][stage] for row in rows]) for stage in STAGES},
            sampling=summarize_sampling(rows),
            assignment='One common C-coarse Hungarian assignment; same pairs across four stages and ON/OFF')
        if dist_utils.is_main_process():
            write_json(output,report)
            with gzip.open(output.with_suffix('.pairs.json.gz'),'wt') as handle:
                json.dump(rows,handle,allow_nan=False)
        return on,off
    finally:
        model.second_sampling_observer=None
        for handle in handles:handle.remove()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--checkpoint',required=True)
    parser.add_argument('--output-dir',required=True)
    args=parser.parse_args()
    dist_utils.setup_distributed(seed=0)
    failed=False
    output=Path(args.output_dir)
    try:
        if dist_utils.get_world_size()!=8:raise ValueError('Expected one eight-GPU node')
        rank=dist_utils.get_rank();device=torch.device('cuda',int(os.environ['LOCAL_RANK']))
        if dist_utils.is_main_process():
            output.mkdir(parents=True,exist_ok=False)
            write_json(output/'status.json',dict(status='initializing'))
        torch.distributed.barrier()
        cfg,raw,provenance=build_model(args.config,args.checkpoint)
        frozen=snapshot_base(raw)
        if cfg.sync_bn:raw=nn.SyncBatchNorm.convert_sync_batchnorm(raw)
        raw.to(device)
        selected={k:p for k,p in raw.named_parameters() if p.requires_grad}
        criterion=cfg.criterion.to(device)
        guard_raw_losses(getattr(criterion,'base_criterion',criterion))
        postprocessor=cfg.postprocessor.to(device)
        train_loader=dist_utils.warp_loader(cfg.train_dataloader,shuffle=True)
        val_loader=dist_utils.warp_loader(cfg.val_dataloader,shuffle=False)
        if len(train_loader)!=404 or len(train_loader.dataset)!=6471 or len(val_loader.dataset)!=548:
            raise ValueError('Unexpected original train/validation split or batch sizes')
        for loader,offset in ((train_loader,0),(val_loader,100000)):
            loader.generator=torch.Generator().manual_seed(offset+rank)
            loader.sampler.seed=offset
        initial={}
        for enabled in (True,False):
            metrics=evaluate_model(raw,criterion,postprocessor,val_loader,cfg.evaluator,device,89,enabled=enabled)
            reference_deviations(metrics,provenance['expected_metrics'])
            initial['on' if enabled else 'off']=metrics
        assert_base_unchanged(raw,frozen)
        if dist_utils.is_main_process():write_json(output/'initial_validation.json',dict(passed=True,**initial))
        model=dist_utils.warp_model(raw,find_unused_parameters=False)
        probe=preflight(model,criterion,train_loader,selected,frozen,device)
        if dist_utils.is_main_process():write_json(output/'preflight.json',probe)
        dist_utils.setup_seed(0)
        train_loader.generator.manual_seed(rank)
        val_loader.generator.manual_seed(100000+rank)
        optimizer=make_optimizer(selected)
        scaler=torch.cuda.amp.GradScaler(init_scale=256.,growth_interval=10000)
        ema=TrainableEMA(raw,selected,decay=.99)
        provenance.update(epochs=1,data_epochs=[90],seed=0,world_size=8,total_batch_size=16,
            validation_batch_size=32,learning_rate=1e-4,weight_decay=1.25e-4,clip_max_norm=.1,
            ema_decay=.99,amp_init_scale=256.,amp_growth_interval=10000,
            objective='all_original_weighted_losses',trainable_keys=list(selected),
            old_parameters_and_bn_frozen=True,original_matching_and_detach=True,
            initialization='zero output projection; unchanged 1272 source tensors')
        if dist_utils.is_main_process():write_json(output/'provenance.json',provenance)
        set_head_training_mode(model);criterion.train()
        train_loader.set_epoch(90);train_loader.sampler.set_epoch(90)
        updates=skips=clipped=0;loss_sums={}
        for step,(samples,targets) in enumerate(train_loader):
            samples,targets=to_device(samples,targets,device)
            optimizer.zero_grad(set_to_none=True)
            predictions,losses,loss=objective(model,criterion,samples,targets,step)
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            norm=float(torch.nn.utils.clip_grad_norm_(list(selected.values()),.1))
            if not math.isfinite(norm):raise RuntimeError('Nonfinite formal gradient')
            clipped+=int(norm>.1)
            stepped=step_optimizer(scaler,optimizer,ema,model)
            updates+=int(stepped);skips+=int(not stepped)
            if not stepped:raise RuntimeError('AMP skipped an update')
            for key,value in dist_utils.reduce_dict(losses).items():
                loss_sums[key]=loss_sums.get(key,0.)+float(value.detach())
            if dist_utils.is_main_process() and (step==0 or (step+1)%100==0):
                progress=dict(status='training',epoch=1,step=step+1,optimizer_updates=updates,
                    skipped_updates=skips,gradient_norm=norm,loss=float(loss.detach()),
                    initial_validation_passed=True,preflight_passed=True)
                write_json(output/'status.json',progress)
                print(json.dumps(progress),flush=True)
        if any(c!=(404,0,404) for c in dist_utils.all_gather((updates,skips,ema.updates))):
            raise RuntimeError('Update accounting mismatch')
        assert_base_unchanged(raw,frozen);assert_base_unchanged(ema.module,frozen)
        raw_metrics,_=ablation(raw,criterion,postprocessor,val_loader,cfg.evaluator,device,
                               provenance['expected_metrics'],output/'raw_ablation.json')
        ema_metrics,_=ablation(ema.module,criterion,postprocessor,val_loader,cfg.evaluator,device,
                               provenance['expected_metrics'],output/'ema_ablation.json')
        assert_base_unchanged(raw,frozen);assert_base_unchanged(ema.module,frozen)
        if dist_utils.is_main_process():
            state=dict(checkpoint_role='state_conditioned_second_sampling',model=raw.state_dict(),
                ema=ema.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),
                raw_metrics=raw_metrics,metrics=ema_metrics,epoch=0,completed_epochs=1,
                source_checkpoint=provenance['source_checkpoint'],source_component='model',
                second_sampling_stateful=True,first_g5_enabled=True,
                optimizer_updates=updates,skipped_updates=skips,trainable_keys=list(selected))
            torch.save(state,output/'last.pth')
            write_json(output/'status.json',dict(status='completed',completed_epochs=1,
                optimizer_updates=updates,skipped_updates=skips,ema_updates=ema.updates,
                clipped_steps=clipped,frozen_unchanged=True,initial_validation_passed=True,
                preflight_passed=True,raw_metrics=raw_metrics,metrics=ema_metrics,
                train={k:v/404 for k,v in loss_sums.items()}))
    except BaseException as error:
        failed=True
        if dist_utils.is_main_process() and output.exists():
            path=output/'status.json';status=json.loads(path.read_text()) if path.exists() else {}
            status.update(status='failed',error=f'{type(error).__name__}: {error}')
            write_json(path,status)
        raise
    finally:
        if failed:torch.distributed.destroy_process_group()
        else:dist_utils.cleanup()


if __name__=='__main__':
    main()
