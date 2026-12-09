#!/usr/bin/env python3
"""Source/best/last raw sampler geometry and classification on one fixed assignment."""
import argparse
from contextlib import contextmanager
import gzip
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.diagnose_pre_reference_grad import ReferenceCapture, canonical_records, summarize_comparison
from tools.evaluate_boundary_first_sampling import DiagnosticLoader, STAGES, _cpu, stage_geometry_records
from tools.evaluate_query_condition_sampling import compare_conditions, metric_difference
from tools.evaluate_query_content_ablation import metric_vector
from tools.probe_tangent_sampling import _compare_frontend
from tools.query_content_geometry import normalized_target, IOU_EPS, _distribution, _change_rates, _percent
from tools.train_pre_reference_grad import HEAD_WEIGHT, build_model

COMPARISONS = {'best_minus_source':('best','source'), 'last_minus_source':('last','source'),
               'last_minus_best':('last','best')}


def load_raw(path, source, source_checkpoint, epoch):
    checkpoint = torch.load(path,map_location='cpu',weights_only=False)
    if (checkpoint.get('checkpoint_role') != 'final_box_sampling_frozen_base_long_training'
            or checkpoint.get('epoch') != epoch or checkpoint.get('completed_epochs') != epoch+1
            or checkpoint.get('source_epoch') != 83 or checkpoint.get('trainable_keys') != [HEAD_WEIGHT]
            or checkpoint.get('objective') != 'final_boxes' or checkpoint.get('pre_reference_grad') is not False
            or Path(checkpoint.get('source_checkpoint','')).resolve() != Path(source_checkpoint).resolve()):
        raise ValueError(f'Expected raw final-box-only epoch{epoch} checkpoint on source84 EMA')
    state = checkpoint['model']
    if set(state) != set(source):
        raise ValueError('Checkpoint state keys differ from source')
    for key,expected in source.items():
        actual = state[key]
        if (not isinstance(actual,torch.Tensor) or actual.shape != expected.shape
                or actual.dtype != expected.dtype or (key != HEAD_WEIGHT and not torch.equal(actual,expected))):
            raise ValueError(f'Changed protected source tensor: {key}')
    weight = state[HEAD_WEIGHT]
    if not torch.isfinite(weight).all() or torch.equal(weight,source[HEAD_WEIGHT]):
        raise ValueError('Expected finite changed We')
    metric_vector(checkpoint['raw_metrics'])
    return weight.clone(),dict(checkpoint=str(Path(path).resolve()),component='model',epoch=epoch,
        completed_epochs=epoch+1,source_epoch=83,objective='final_boxes',pre_reference_grad=False,
        all_non_we_tensors_equal_source=True,strict_state_keys=True,
        referenced_raw_metrics=checkpoint['raw_metrics'],ap_recomputed=False)


def classification_record(logits, target_labels, indices):
    """Rank each matched GT class among all queries; sigmoid ties favor lower query ID."""
    logits = logits.detach().float().cpu()
    if logits.ndim != 2 or not torch.isfinite(logits).all():
        raise ValueError('Expected finite final query/class logits')
    query,gt = [value.detach().long().cpu() for value in indices]
    labels = target_labels.detach().long().cpu()[gt]
    probabilities = logits.sigmoid()
    order = torch.argsort(probabilities,dim=0,descending=True,stable=True)
    ranks = order.argsort(dim=0)+1
    predicted = logits.argmax(-1)[query]
    return dict(gt_labels=labels.tolist(),gt_class_score=probabilities[query,labels].tolist(),
        gt_class_rank=ranks[query,labels].tolist(),predicted_labels=predicted.tolist(),
        top1_correct=(predicted==labels).tolist())


class FinalCapture(ReferenceCapture):
    def snapshot(self, model, samples, weight):
        self.current = {}
        model.first_sampling_head.projection.weight.copy_(weight)
        output = model(samples)
        self.current['final'] = _cpu(output['pred_boxes'])
        self.current['final_logits'] = _cpu(output['pred_logits'])
        if self.errors:
            raise ValueError(str(self.errors))
        return self.current


@contextmanager
def observe_model(model,loader,matcher):
    previous = model.first_sampling_observer
    capture = FinalCapture(loader,matcher)
    handles = [model.frontend.register_forward_hook(capture.frontend),
               model.decoder.query_pos_head.register_forward_hook(capture.qpos)]
    model.first_sampling_observer = capture.observe
    try:
        yield capture
    finally:
        for handle in handles:
            handle.remove()
        model.first_sampling_observer = previous


@torch.no_grad()
def triplet_batch(model,capture,samples,targets,weights):
    snapshots = {name:capture.snapshot(model,samples,weights[name]) for name in ('source','best','last')}
    checks = {}
    for name in ('best','last'):
        _compare_frontend(snapshots['source']['frontend_state'],snapshots[name]['frontend_state'])
        current,_ = compare_conditions(snapshots[name],snapshots['source'],capture.loader.input_size_hw)
        checks.update({name+'_'+key:value for key,value in current.items()})
        checks[name+'_frontend_all_exported_tensors_equal'] = True
    if not all(checks.values()):
        raise ValueError(f'Protected C input / sampling coordinate audit failed: {checks}')
    common = snapshots['source']['common']
    normalized = [{key:value.to(samples.device) for key,value in
        normalized_target(target,capture.loader.input_size_hw).items()} for target in targets]
    indices = capture.matcher(common,normalized)['indices']
    capture.matcher_calls += 1
    coarse = _cpu(common['pred_boxes'])
    comparisons = {name:stage_geometry_records(targets,capture.loader.input_size_hw,coarse,
        snapshots[before],snapshots[after],indices) for name,(after,before) in COMPARISONS.items()}
    records = [dict(image_id=int(target['image_id'].item()),
        source_final_iou=comparisons['best_minus_source'][i]['stages']['final']['off_iou'],
        comparisons={name:rows[i] for name,rows in comparisons.items()},
        classification={name:classification_record(current['final_logits'][i],target['labels'],indices[i])
            for name,current in snapshots.items()}) for i,target in enumerate(targets)]
    capture.current = {}
    return records,checks


def summarize_classification(records,comparison):
    after,before = COMPARISONS[comparison]
    source_iou = torch.tensor([v for row in records for v in row['source_final_iou']],dtype=torch.float64)
    final = [row['comparisons'][comparison]['stages']['final'] for row in records]
    areas = torch.tensor([v for row in final for v in row['matched_gt_area']],dtype=torch.float64)
    iou_delta = torch.tensor([b-a for row in final for a,b in zip(row['off_iou'],row['on_iou'])],dtype=torch.float64)
    values = {side:{key:torch.tensor([v for row in records for v in row['classification'][name][key]],dtype=torch.float64)
        for key in ('gt_class_score','gt_class_rank','top1_correct')} for side,name in (('off',before),('on',after))}
    if any(len(value)!=len(source_iou) for side in values.values() for value in side.values()):
        raise ValueError('Classification and fixed geometry pair counts differ')

    def summarize(mask):
        n = int(mask.sum())
        off,on = ({key:value[mask] for key,value in values[side].items()} for side in ('off','on'))
        score_delta = on['gt_class_score']-off['gt_class_score']
        rank_delta = on['gt_class_rank']-off['gt_class_rank']
        improved_iou = iou_delta[mask]>IOU_EPS
        disagreement = improved_iou & (score_delta<0)
        off_correct,on_correct = int(off['top1_correct'].sum()),int(on['top1_correct'].sum())
        return dict(matched_pairs=n,off_gt_class_score=_distribution(off['gt_class_score']),
            on_gt_class_score=_distribution(on['gt_class_score']),gt_class_score_delta=_distribution(score_delta),
            score_change=_change_rates(score_delta,0.),
            off_gt_class_rank=_distribution(off['gt_class_rank']),on_gt_class_rank=_distribution(on['gt_class_rank']),
            gt_class_rank_delta=_distribution(rank_delta),rank_change=_change_rates(rank_delta,0.,False),
            off_top1_correct_percent=_percent(off_correct,n),on_top1_correct_percent=_percent(on_correct,n),
            top1_correct_change_pp=_percent(on_correct-off_correct,n),
            iou_improved_score_decreased=dict(count=int(disagreement.sum()),iou_improved_count=int(improved_iou.sum()),
                percent_of_all_pairs=_percent(int(disagreement.sum()),n),
                percent_of_iou_improved=_percent(int(disagreement.sum()),int(improved_iou.sum()))))

    sizes = {'overall':torch.ones(len(source_iou),dtype=torch.bool),'small':areas<1024}
    quality = {'lt_0_5':source_iou<.5,'0_5_to_0_75':(source_iou>=.5)&(source_iou<.75),'ge_0_75':source_iou>=.75}
    return dict(groups={name:summarize(mask) for name,mask in sizes.items()},
        source_final_iou_strata={size:{name:summarize(mask&qmask) for name,qmask in quality.items()}
            for size,mask in sizes.items()},
        delta_definition='on minus off; higher GT-class score and lower same-class rank are better',
        denominator_definition='Same fixed matched query/GT pairs as geometry; not COCO AP, postprocessor rank or a new assignment',
        score_decrease_epsilon=0.,iou_improvement_epsilon=IOU_EPS)


@torch.no_grad()
def run(args,report):
    from src.misc import dist_utils
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size()!=8:
        raise ValueError('Expected eight GPU processes')
    device = torch.device('cuda',int(os.environ['LOCAL_RANK']))
    cfg,model,provenance = build_model(args.config,args.source_checkpoint,pre_reference_grad=False)
    if cfg.yaml_cfg['val_dataloader']['total_batch_size']!=32 or getattr(model,'requires_gt',False):
        raise ValueError('Expected validation batch32 and inference without GT')
    source = model.state_dict()
    weights = {'source':source[HEAD_WEIGHT].clone()}
    loaded = {}
    for name,path,epoch in (('best',args.best_checkpoint,5),('last',args.last_checkpoint,39)):
        weights[name],loaded[name] = load_raw(path,source,args.source_checkpoint,epoch)
    del source
    weights = {name:weight.to(device) for name,weight in weights.items()}
    model.float().to(device).eval().requires_grad_(False)
    matcher = cfg.criterion.to(device).eval().matcher
    loader = DiagnosticLoader(dist_utils.warp_loader(cfg.val_dataloader,shuffle=False))
    if len(loader.loader.dataset)!=548:
        raise ValueError('Expected all 548 validation images')
    records,batch_checks = [],[]
    with observe_model(model,loader,matcher) as capture:
        for index,(samples,targets) in enumerate(loader):
            current,checks = triplet_batch(model,capture,samples.to(device),targets,weights)
            records.extend(current); batch_checks.append(checks)
            if index%5==0:
                print(json.dumps(dict(batch=index+1,batches=len(loader),triplet_images=len(records))),flush=True)
        local = dict(records=records,rank=dist_utils.get_rank(),batches=len(batch_checks),
            matcher_calls=capture.matcher_calls,passed=bool(batch_checks) and len(batch_checks)==capture.matcher_calls,
            input_invariants={key:all(row[key] for row in batch_checks) for key in batch_checks[0]})
    gathered = dist_utils.all_gather(local)
    ordered,observed = canonical_records(gathered)
    checks = dict(all_rank_audits_passed=all(row['passed'] and all(row['input_invariants'].values()) for row in gathered),
        full_validation_images=len(ordered)==548,
        expected_gt_count=sum(row['comparisons']['best_minus_source']['stages']['final']['total_gt'] for row in ordered)==38759)
    report.update(source_checkpoint_load=provenance,raw_checkpoint_loads=loaded,checks=checks,
        world_size=8,precision='FP32',total_batch_size=32,unique_images=len(ordered),evaluated_samples=observed,
        padding_samples_removed=observed-len(ordered),deduplication='First occurrence in gathered rank order',
        assignment='One source C-coarse Hungarian assignment per batch, shared by three weights, all stages and classification',
        rank_audits=[{key:value for key,value in row.items() if key!='records'} for row in gathered],
        stage_definitions=dict(pre_boxes='First decoder pre-box before G5',first_g5='After first G5 layer',final='Final decoder boxes'),
        geometry_units='Original-image pixels for four edges; original annotation area for GT sizes',
        classification_definitions=dict(score='Sigmoid of final FP32 logits for the fixed matched GT class',
            rank='Descending GT-class sigmoid score among all 300 queries in the same image; 1 is best; ties favor lower query index',
            top1='Argmax final class logits for the fixed query; class ties favor lower class index',
            interpretation='No confidence filtering or rematching; these ranks are not COCO AP or flattened postprocessor ranks'),
        inference_uses_gt=False,original_first_sampling_always_enabled=True,pre_reference_grad=False,ap_recomputed=False)
    if not all(checks.values()):
        raise ValueError('Triplet full-validation audit failed')
    if dist_utils.is_main_process():
        metrics = {'source':provenance['expected_metrics'],**{name:loaded[name]['referenced_raw_metrics'] for name in ('best','last')}}
        report['referenced_metrics'] = metrics
        report['referenced_metric_differences'] = {name:metric_difference(metrics[after],metrics[before])
            for name,(after,before) in COMPARISONS.items()}
        report['geometry'] = {name:summarize_comparison(ordered,name) for name in COMPARISONS}
        report['classification'] = {name:summarize_classification(ordered,name) for name in COMPARISONS}
        pairs = Path(args.output).with_name('pairs.json.gz')
        pairs.parent.mkdir(parents=True,exist_ok=True)
        with gzip.open(pairs,'wt',encoding='utf-8') as stream:
            json.dump(ordered,stream,allow_nan=False,separators=(',',':'))
        report['fixed_pair_records'] = str(pairs.resolve())
    report['passed'] = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config','source-checkpoint','best-checkpoint','last-checkpoint','output'):
        parser.add_argument('--'+name,required=True)
    args = parser.parse_args()
    report = dict(passed=False,ap_recomputed=False)
    try:
        run(args,report)
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        if int(os.environ.get('RANK',0))==0:
            path = Path(args.output)
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__=='__main__':
    main()
