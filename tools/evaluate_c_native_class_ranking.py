#!/usr/bin/env python3
"""One frozen-checkpoint counterfactual: C max-class versus native-class ranking."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.misc import dist_utils
from tools.evaluate_c_reranking_strength import build_model, RecordingLoader, write_json
from tools.evaluate_c_native_anchor_pair import evaluate_model
from tools.train_g5_cache_adaptation_pair import snapshot_frozen_state, check_frozen_state

MODES = ('original', 'native_class')
GROUPS = ('all', 'class_flipped', 'consistent')


def check_source(model, criterion, metadata):
    if metadata['epoch'] != 85 or round(100*metadata['expected_metrics'][0], 6) != 30.354534:
        raise ValueError('Expected the same epoch86 best EMA with AP30.354534')
    front = model.frontend
    if (getattr(front, 'rank_by_native_class', False) or front.selection_penalty != 0
            or any(getattr(front, name, None) is not None
                   for name in ('quality_rank_head', 'fine_evidence_head', 'query_gate', 'content_head'))
            or any(parameter.requires_grad for parameter in model.parameters())
            or len(model.state_dict()) != 1284 or criterion.weight_dict.get('loss_ddf', 0.) != 0.):
        raise ValueError('Expected the unchanged frozen C+Q+six-wide-G5 model without other scoring interventions')


def normalized_targets(targets, image_size, device):
    """Validation uses resized pixel XYXY boxes; leave evaluator targets untouched."""
    height, width = image_size
    result = []
    for target in targets:
        xyxy = target['boxes'].as_subclass(torch.Tensor).to(device=device, dtype=torch.float32)
        boxes = torch.cat(((xyxy[:, :2]+xyxy[:, 2:])/2, xyxy[:, 2:]-xyxy[:, :2]), dim=-1)
        boxes = boxes / boxes.new_tensor([width, height, width, height])
        result.append(dict(boxes=boxes, labels=target['labels'].to(device=device, dtype=torch.int64)))
    return result


class CandidateRecorder:
    def __init__(self, model, criterion):
        self.model, self.criterion = model, criterion
        self.targets = self.mode = self.image_size = None
        self.records = {}
        self.handles = []

    def capture_input(self, _module, inputs):
        self.image_size = tuple(inputs[0].shape[-2:])
        if self.image_size != (640, 640) or self.targets is None:
            raise RuntimeError('Expected the full fixed640 validation loader with aligned targets')

    def capture_pool(self, _module, _inputs, output):
        pool = output['pool']
        base, corrected = pool['base_logits'], pool['logits']
        if base.shape[1:] != (1200, 10) or pool['selected_local'].shape[1] != 300:
            raise RuntimeError('Expected VisDrone C pool1200 and 300 selected queries')
        native_class, c_class = base.argmax(-1), corrected.argmax(-1)
        cmax = corrected.amax(-1)
        native_score = corrected.gather(-1, native_class[..., None]).squeeze(-1)
        flipped = native_class != c_class
        if (bool((native_score > cmax).any())
                or not torch.equal(native_score[~flipped], cmax[~flipped])):
            raise RuntimeError('Only class-flipped candidates may lose ranking score')
        scores = cmax if self.mode == 'original' else native_score
        selected = scores.argsort(dim=1, descending=True, stable=True)[:, :300]
        if (not torch.equal(pool['selection_scores'], scores)
                or not torch.equal(pool['selected_local'], selected)):
            raise RuntimeError('Actual selected indices do not follow the declared ranking formula')
        targets = normalized_targets(self.targets, self.image_size, corrected.device)
        # Establish the correspondence once from original C logits and coarse boxes.
        matching = (self.criterion.matcher(dict(pred_logits=corrected, pred_boxes=pool['boxes']),
                                            targets)['indices'] if self.mode == 'original' else None)
        for i, target in enumerate(self.targets):
            image_id = int(target['image_id'])
            current = {name: pool[name][i].detach().cpu() for name in ('ids', 'boxes', 'base_logits', 'logits')}
            if len(current['ids'].unique()) != 1200:
                raise RuntimeError('Pool candidate identities must be unique within each image')
            if self.mode == 'original':
                source, destination = (value.detach().cpu() for value in matching[i])
                self.records[image_id] = dict(pool=current,
                    native_class=native_class[i].detach().cpu(), c_class=c_class[i].detach().cpu(),
                    cmax_score=cmax[i].detach().cpu(), native_class_score=native_score[i].detach().cpu(),
                    matched_pool_local=source, matched_gt=destination,
                    gt_labels=targets[i]['labels'].detach().cpu(), gt_boxes=targets[i]['boxes'].detach().cpu(),
                    modes={})
            record = self.records[image_id]
            if (any(not torch.equal(value, record['pool'][key]) for key, value in current.items())
                    or not torch.equal(targets[i]['labels'].cpu(), record['gt_labels'])
                    or not torch.equal(targets[i]['boxes'].cpu(), record['gt_boxes'])):
                raise RuntimeError('Pool identities/boxes/logits or GT changed between ranking modes')
            local = selected[i].detach().cpu()
            record['modes'][self.mode] = dict(selected_local=local, selected_ids=current['ids'][local])

    def capture_final(self, _module, _inputs, output):
        if output['pred_boxes'].shape[1:] != (300, 4):
            raise RuntimeError('Final predictions must retain the original 300-query order')
        for i, target in enumerate(self.targets):
            record = self.records[int(target['image_id'])]['modes'][self.mode]
            record.update({name: output[name][i].detach().cpu() for name in ('pred_logits', 'pred_boxes')})

    def __enter__(self):
        self.handles = [self.model.register_forward_pre_hook(self.capture_input),
                        self.model.frontend.register_forward_hook(self.capture_pool),
                        self.model.register_forward_hook(self.capture_final)]
        return self

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.targets = None


def masks(flipped):
    return dict(all=torch.ones_like(flipped, dtype=torch.bool), class_flipped=flipped, consistent=~flipped)


def aggregate_records(records):
    selected = {mode: {group: dict(selected=0, matched_selected=0, unmatched_selected=0,
        matched_not_selected=0, base_correct=0, c_correct=0, final_correct=0, gt_score_sum=0.)
        for group in GROUPS} for mode in MODES}
    common = {group: dict(retained=0, matched=0, unmatched=0, original_correct=0, native_class_correct=0,
                         original_gt_score_sum=0., native_class_gt_score_sum=0.) for group in GROUPS}
    pool_counts = {group: dict(candidates=0, matched=0, unmatched=0) for group in GROUPS}
    changes = dict(score_decreased=0, flipped_without_score_decrease=0, score_drop_sum=0.,
                   original_selected_consistent=0, original_selected_consistent_retained=0,
                   retained=0, original_only=0, native_class_only=0)
    for record in records.values():
        if set(record['modes']) != set(MODES):
            raise RuntimeError('Each unique image needs both ranking modes')
        ids = record['pool']['ids']
        flipped = record['native_class'] != record['c_class']
        groups = masks(flipped)
        mapping = torch.full((1200,), -1, dtype=torch.int64)
        mapping[record['matched_pool_local']] = record['matched_gt']
        matched = mapping >= 0
        drop = record['cmax_score'] - record['native_class_score']
        changes['score_decreased'] += int((drop > 0).sum())
        changes['flipped_without_score_decrease'] += int((flipped & (drop == 0)).sum())
        changes['score_drop_sum'] += float(drop.sum())
        for group, mask in groups.items():
            pool_counts[group]['candidates'] += int(mask.sum())
            pool_counts[group]['matched'] += int((mask & matched).sum())
            pool_counts[group]['unmatched'] += int((mask & ~matched).sum())
        for mode in MODES:
            case = record['modes'][mode]
            local = case['selected_local']
            for group, mask in groups.items():
                counts = selected[mode][group]
                eligible = mask[local]
                positive = eligible & matched[local]
                counts['selected'] += int(eligible.sum())
                counts['matched_selected'] += int(positive.sum())
                counts['unmatched_selected'] += int((eligible & ~matched[local]).sum())
                counts['matched_not_selected'] += int((mask & matched).sum())-int(positive.sum())
                pool_local = local[positive]
                labels = record['gt_labels'][mapping[pool_local]]
                final = case['pred_logits'][positive]
                counts['base_correct'] += int((record['native_class'][pool_local] == labels).sum())
                counts['c_correct'] += int((record['c_class'][pool_local] == labels).sum())
                counts['final_correct'] += int((final.argmax(-1) == labels).sum())
                counts['gt_score_sum'] += float(final.sigmoid().gather(-1, labels[:, None]).sum())
        first, second = (record['modes'][mode] for mode in MODES)
        first_ids, second_ids = first['selected_ids'], second['selected_ids']
        retained = torch.isin(first_ids, second_ids)
        stable = ~flipped[first['selected_local']]
        if not bool(retained[stable].all()):
            raise RuntimeError('An originally selected class-consistent candidate was lost despite unchanged score')
        changes['original_selected_consistent'] += int(stable.sum())
        changes['original_selected_consistent_retained'] += int((stable & retained).sum())
        changes['retained'] += int(retained.sum())
        changes['original_only'] += int((~retained).sum())
        changes['native_class_only'] += int((~torch.isin(second_ids, first_ids)).sum())
        # Join by encoder candidate identity, not by final query position or a new matcher.
        second_positions = {int(candidate): index for index, candidate in enumerate(second_ids)}
        original_positions = retained.nonzero(as_tuple=True)[0]
        native_positions = torch.tensor([second_positions[int(first_ids[index])] for index in original_positions],
                                        dtype=torch.int64)
        local = first['selected_local'][original_positions]
        if not torch.equal(ids[local], second_ids[native_positions]):
            raise RuntimeError('Common-query candidate identity alignment failed')
        for group, mask in groups.items():
            counts = common[group]
            eligible = mask[local]
            positive = eligible & matched[local]
            counts['retained'] += int(eligible.sum())
            counts['matched'] += int(positive.sum())
            counts['unmatched'] += int((eligible & ~matched[local]).sum())
            labels = record['gt_labels'][mapping[local[positive]]]
            for mode, positions, case in (('original', original_positions, first),
                                          ('native_class', native_positions, second)):
                logits = case['pred_logits'][positions[positive]]
                counts[mode+'_correct'] += int((logits.argmax(-1) == labels).sum())
                counts[mode+'_gt_score_sum'] += float(logits.sigmoid().gather(-1, labels[:, None]).sum())
    for mode in MODES:
        for counts in selected[mode].values():
            count = counts['matched_selected']
            for stage in ('base', 'c', 'final'):
                counts[stage+'_accuracy'] = counts[stage+'_correct']/count if count else None
            score_sum = counts.pop('gt_score_sum')
            counts['final_gt_score_mean'] = score_sum/count if count else None
    for counts in common.values():
        count = counts['matched']
        for mode in MODES:
            counts[mode+'_accuracy'] = counts[mode+'_correct']/count if count else None
            score_sum = counts.pop(mode+'_gt_score_sum')
            counts[mode+'_gt_score_mean'] = score_sum/count if count else None
        counts['accuracy_delta'] = (counts['native_class_accuracy']-counts['original_accuracy']) if count else None
        counts['gt_score_mean_delta'] = (counts['native_class_gt_score_mean']-counts['original_gt_score_mean']) if count else None
    return dict(pool=pool_counts, selected_fixed_matches=selected, common_query_fixed_matches=common,
                ranking_changes=changes, original_selected_consistent_all_retained=True)


def run(args):
    dist_utils.setup_distributed(seed=0)
    if dist_utils.get_world_size() != 8:
        raise ValueError('Expected one complete eight-GPU node')
    rank = dist_utils.get_rank()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    torch.distributed.barrier()
    cfg, model, metadata = build_model(args)
    criterion = cfg.criterion.to(device).eval()
    check_source(model, criterion, metadata)
    frozen = snapshot_frozen_state(model)
    model.to(device).eval()
    loader = dist_utils.warp_loader(cfg.val_dataloader, shuffle=False)
    loader.generator = torch.Generator().manual_seed(100000+rank)
    results, start = {}, time.monotonic()
    with CandidateRecorder(model, criterion) as recorder:
        try:
            for mode in MODES:
                recorder.mode = mode
                model.frontend.rank_by_native_class = mode == 'native_class'
                result = evaluate_model(cfg, model, criterion, RecordingLoader(loader, recorder), device, 85)
                result.update(ranking_mode=mode, scoring_intervention=mode != 'original')
                if mode == 'original' and result['metrics12'] != metadata['expected_metrics']:
                    raise RuntimeError('Original mode must exactly reproduce all twelve reference metrics')
                check_frozen_state(model, frozen)
                results[mode] = result
        finally:
            model.frontend.rank_by_native_class = False
        shards = [None] * dist_utils.get_world_size() if rank == 0 else None
        torch.distributed.gather_object(recorder.records, object_gather_list=shards, dst=0)
    if rank == 0:
        records, total = {}, 0
        for shard in shards:
            total += len(shard)
            for image_id, record in shard.items():
                records.setdefault(image_id, record)
        if len(records) != 548 or total-len(records) != 4:
            raise RuntimeError('Expected 548 unique images after removing four sampler padding records')
        metadata.update(method='native_class_consistent_c_ranking', additional_parameters=0,
            additional_image_sampling=False, training_updates=0, seed=0, dtype='float32',
            frozen_parameters_and_bn_exact=True, reference=str(args.reference.resolve()),
            ranking_formulas=dict(original='max_c C_logits[c]',
                                  native_class='C_logits[argmax_c base_logits[c]]'),
            matcher='original C-pool logits and boxes Hungarian, computed once and reused by candidate ID',
            gt_normalization='validation resized pixel XYXY converted to normalized CXCYWH at 640x640',
            interpretation='Pool matching depends on C scores; only matched selected queries enter class accuracy. '
                           'Unmatched/unselected queries are not counted as errors. These counts do not prove '
                           'the native class is every query semantic identity; COCO AP is the main outcome.')
        summary = aggregate_records(records)
        delta = [100*(a-b) for a, b in zip(results['native_class']['metrics12'], results['original']['metrics12'])]
        report = dict(passed=True, initialization=metadata, cases=results,
            original_vs_native_class=dict(direction='native_class minus original, percentage points', delta_points=delta),
            images=548, sampler_padding_records_removed=total-len(records), original_metrics_exact=True,
            pool_inputs_exact=True, fixed_pool_matching_reused=True, actual_selection_formula_verified=True,
            score_decreases_only_on_class_flip=True, frozen_state_exact=True, **summary,
            elapsed_seconds=time.monotonic()-start)
        torch.save(dict(initialization=metadata, images=records), args.output/'records.pt')
        write_json(args.output/'report.json', report)
        print(json.dumps(dict(passed=True, original_vs_native_class=report['original_vs_native_class'])), flush=True)
    torch.distributed.barrier()
    dist_utils.cleanup()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('config', 'checkpoint', 'reference', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
